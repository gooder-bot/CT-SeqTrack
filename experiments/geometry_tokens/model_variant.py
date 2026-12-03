"""E58 编码端消融。安装在已严格加载权重的单个 tracker 上；不改变公共模块。"""
from contextvars import ContextVar
from types import MethodType

import torch
from torch import nn

from models.ct_v41 import observation as native


def _spread_bits(x):
    # 低十位依次放入 bit 0, 3, ..., 27。
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


@torch.no_grad()
def _slot_order(xyz, valid, spatial):
    if not spatial:
        return torch.argsort((~valid).long(), dim=-1, stable=True)
    xyz = xyz.detach()
    lo = xyz.masked_fill(~valid[..., None], torch.inf).amin(1, keepdim=True)
    hi = xyz.masked_fill(~valid[..., None], -torch.inf).amax(1, keepdim=True)
    present = valid.any(-1)[:, None, None]
    lo = torch.where(present, lo, 0.)
    hi = torch.where(present, hi, 0.)
    # 每帧等边立方体量化；三轴用同一比例，有效点间的米制比例不变。
    side = (hi - lo).amax(-1, keepdim=True).clamp_min(1e-6)
    clean = torch.where(valid[..., None], xyz, lo)
    quantized = ((clean - lo) / side * 1023.).round().clamp_(0, 1023).to(torch.int32)
    x, y, z = _spread_bits(quantized).unbind(-1)
    key = x | (y << 1) | (z << 2)
    return torch.argsort(key.masked_fill(~valid, 1 << 30), dim=-1, stable=True)


@torch.no_grad()
def group_slots(xyz, valid, token_count=128, spatial=False):
    """返回每个原始点槽的 token id；xyz 为 anchor-local [F,N,3]，无效槽取 -1。"""
    if xyz.shape != (*valid.shape, 3) or valid.ndim != 2 or token_count < 1:
        raise ValueError('expected XYZ [F,N,3], mask [F,N] and positive token_count')
    order = _slot_order(xyz, valid, spatial)
    measured = valid.sum(-1, keepdim=True)
    rank = torch.arange(valid.size(1), device=valid.device)
    # 原分桶边界是 floor(k*M/K)，对应逆映射 ceil((r+1)*K/M)-1。
    group = ((rank + 1) * measured.clamp_max(token_count) - 1) // measured.clamp_min(1)
    group = group.masked_fill(rank >= measured, -1)
    return torch.empty_like(group).scatter_(1, order, group)


def _pool_tokens(low, xyz, valid, count, measured, spatial):
    if spatial:
        order = _slot_order(xyz, valid, True)
        low = low.gather(2, order[:, None].expand(-1, low.size(1), -1))
        valid = valid.gather(1, order)
    return native._pooled_tokens(low, valid, count, measured=measured)


# 传递的是 Seg 已返回的低层特征，只在当前 observation 调用内有效。原 B0.forward
# 继续负责坐标、历史、Mini、coarse 以及输出打包，避免另维护一份 B0 主干。
_shared_low = ContextVar('geometry_tokens_seg_low')


def _observation_forward(self, batch):
    scope = _shared_low.set(None)
    try:
        return native.B0Observation.forward(self, batch)
    finally:
        _shared_low.reset(scope)


def _seg_forward(self, *args, **kwargs):
    outputs = native.SegPointNet.forward(self, *args, **kwargs)
    _shared_low.set(outputs[1])
    return outputs


def _feature_forward(self, value, valid, *, valid_count=None, token_valid_count=None,
                     feature_bf16=False, layout=None, packed_input=None, frame_counts=None):
    xyz = value[:, :3].transpose(1, 2)
    low = None
    if self.share_geometry:
        endpoint_low = _shared_low.get()
        low = endpoint_low.transpose(1, 2).reshape(*valid.shape, 64).transpose(1, 2)

    factorized = native.execution_lab_enabled('factorized_projection')
    if factorized and feature_bf16:
        raise ValueError('factorized_projection is FP32 only')
    packed = (not factorized and native._use_packed_points(value, valid, valid_count, feature_bf16)
              and type(token_valid_count) is int and 2 <= token_valid_count <= len(valid)*self.token_count)
    if packed:
        points = native.PointSlotLayout(valid) if layout is None else layout
        if self.share_geometry:
            high, _ = native.point_blocks(self.seq_per_point, points.pack(low))
        else:
            rows = points.pack(value) if packed_input is None else packed_input
            high, low_rows = native.point_blocks(self.seq_per_point, rows, retain_second=True)
            low = points.restore(low_rows).transpose(1, 2)
        pooled = points.max_per_group(high)
        tokens, mask = _pool_tokens(low, xyz, valid, self.token_count, frame_counts, self.spatial_order)
        slots = native.PointSlotLayout(mask, present=points.present)
        fused = torch.cat((slots.pack(tokens), pooled.index_select(0, slots.group_indices)), dim=1)
        output, _ = native.point_blocks(self.seq_per_point2, fused)
        return slots.restore(native.project_rows(self.fc, output)).transpose(1, 2), mask

    if self.share_geometry:
        value = low
    for index, layer in enumerate(self.seq_per_point):
        value, _ = native.masked_sequence(layer, value, valid, valid_count=valid_count,
            feature_bf16=feature_bf16, input_is_masked=self.share_geometry or index > 0)
        if not self.share_geometry and index == 1:
            low = value
    pooled, _ = native.masked_max_pool(value, valid)
    tokens, mask = _pool_tokens(low, xyz, valid, self.token_count, frame_counts, self.spatial_order)
    if valid_count is not None and token_valid_count is None:
        token_valid_count = int(mask.sum().item())
    if factorized:
        value = native.factorized_global_block(self.seq_per_point2[0], tokens, pooled, mask,
                                               valid_count=token_valid_count)
        remaining = list(self.seq_per_point2)[1:]
    else:
        value = torch.cat((tokens, pooled.expand(-1, -1, self.token_count)), dim=1)
        remaining = self.seq_per_point2
    for index, layer in enumerate(remaining):
        value, _ = native.masked_sequence(layer, value, mask, valid_count=token_valid_count,
            feature_bf16=feature_bf16, input_is_masked=index > 0)
    if feature_bf16:
        with native.feature_autocast(value, enabled=True):
            value = self.fc(value)
        return native.mask_values(value.float(), mask), mask
    return native.mask_values(self.fc(value), mask), mask


def install(model, arm):
    """先严格加载基线再调用。恢复消融权重时按同一 arm 构造后 strict=True 加载。"""
    if arm not in {'A0', 'A1', 'A2', 'A3', 'A4'}:
        raise ValueError(f'unknown geometry arm {arm!r}')
    obs = model if isinstance(model, native.B0Observation) else model.observation
    if hasattr(obs, 'geometry_tokens_arm'):
        raise ValueError('geometry arm already installed')
    obs.geometry_tokens_arm = arm
    if arm in {'A0', 'A1'}:
        return model
    feature = obs.feature_pointnet
    feature.share_geometry = arm in {'A2', 'A4'}
    feature.spatial_order = arm in {'A3', 'A4'}
    if feature.share_geometry:
        # 保留原参数名 2、3、4（与 checkpoint 对照）；前两个旧块完全注销。
        feature.seq_per_point = _TailBlocks({str(i): layer for i, layer in
            enumerate(feature.seq_per_point) if i >= 2})
        obs.forward = MethodType(_observation_forward, obs)
        obs.seg_pointnet.forward = MethodType(_seg_forward, obs.seg_pointnet)
    feature.forward = MethodType(_feature_forward, feature)
    return model


class _TailBlocks(nn.ModuleDict):
    """与 ModuleList 一致按模块迭代，同时维持原层号。"""
    def __iter__(self):
        return iter(self.values())
