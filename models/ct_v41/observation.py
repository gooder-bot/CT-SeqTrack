"""v32 B0：anchor 局部测量上的粗定位与 SeqTrack PointNet 特征。

三种 PointNet 保留 SeqTrack 的层宽与布局，
只计算有效测量，不依赖 PointNet++ CUDA 扩展。
原始前景概率在汇聚处 detach；可选残差头只调整当前帧的 Mini 权重。XYZ 从不乘概率。
"""
from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import Tensor, nn

from utils.masked_observation import mask_values, masked_max_pool, masked_sequence
from utils.batch_materialization import materialization_cache
from utils.feature_precision import feature_autocast
from utils.execution_lab import enabled as execution_lab_enabled
from utils.factorized_observation import factorized_global_block
from .contracts import ObservationFeatures
from .geometry import anchor_yaw, rotate_xyz, transform_boxes
from .history_context import history_descriptor
from .input_checks import positive_finite_size
from .packed_points import PointSlotLayout, point_blocks, project_rows


def unique_valid_mask(valid: Tensor, point_ids: Tensor | None = None) -> Tensor:
    """同一帧相同 raw ID 仅首槽有效；不同帧的 ID 互不比较。"""
    valid = valid.bool()
    if point_ids is None:
        return valid
    if point_ids.shape != valid.shape:
        raise ValueError("point_ids and point_valid must have the same shape")
    if point_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("raw point IDs must be integer tensors")
    ids = point_ids.to(device=valid.device, dtype=torch.long)
    valid = valid & (ids >= 0)
    keys = ids.masked_fill(~valid, -1)
    order = torch.argsort(keys, dim=-1, stable=True)
    sorted_ids = keys.gather(-1, order)
    sorted_valid = valid.gather(-1, order)
    first = torch.cat((torch.ones_like(sorted_valid[..., :1]),
                       sorted_ids[..., 1:] != sorted_ids[..., :-1]), dim=-1)
    if execution_lab_enabled('unique_mask'):
        # order 是置换，scatter 的目标索引不重复；直接还原原点槽，省去逆置换排序。
        return torch.empty_like(valid).scatter_(-1, order, sorted_valid & first)
    inverse = torch.argsort(order, dim=-1)
    return (sorted_valid & first).gather(-1, inverse)


def box_corners_xyz(boxes: Tensor, box_size: Tensor) -> Tensor:
    """世界轴平移坐标；size 为物体轴 L/W/H，yaw 为绝对弧度。

    boxes [...,4]、box_size [...,3] 可广播；返回 [...,8,3]。
    只对物体角点偏移应用 yaw，不旋转已经在世界轴中的中心。
    """
    signs = boxes.new_tensor([[-1., -1., -1.], [-1., -1., 1.],
                              [-1., 1., -1.], [-1., 1., 1.],
                              [1., -1., -1.], [1., -1., 1.],
                              [1., 1., -1.], [1., 1., 1.]])
    offsets = box_size.unsqueeze(-2) * signs * .5
    sine, cosine = boxes[..., 3:4].sin(), boxes[..., 3:4].cos()
    ox, oy, oz = offsets.unbind(-1)
    rx, ry = cosine * ox - sine * oy, sine * ox + cosine * oy
    rotated = torch.stack((rx, ry, oz.expand_as(rx)), dim=-1)
    return boxes[..., None, :3] + rotated


@torch.no_grad()
def foreground_containment_offset(observation: ObservationFeatures, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
    """用当前去重点的中间 80% 范围估计 Decoder 种子的平移，返回公开轴 XYZ 和支持点数。"""
    box = observation.coarse_box
    size = batch['box_size']
    xyz = batch['points'][:, -1, :, :3]
    body = rotate_xyz(xyz - box[:, None, :3], box[:, 3])
    valid = batch['point_valid'][:, -1]  # online_batch 已按当前帧 raw ID 去重
    nearby = (body.abs() <= .85 * size[:, None]).all(-1)
    support = valid & nearby & (observation.foreground_probability[:, -1] >= .5)
    count = support.sum(dim=1)
    ordered = body.masked_fill(~support[..., None], torch.inf).sort(dim=1).values
    last = (count - 1).clamp_min(0)
    rows = torch.arange(len(box), device=box.device)
    lower = ordered[rows, (.9 * last).round().long()] - .5 * size
    upper = ordered[rows, (.1 * last).round().long()] + .5 * size
    # 包住两侧分位点的中心位于 [lower, upper]；逐轴选离零最近的可行位置。
    feasible = (count[:, None] >= 6) & (lower <= upper)
    projection = torch.where(feasible, lower.clamp_min(0.) + upper.clamp_max(0.), 0.)
    # 保留已验证的 E58 实验在限幅前的换轴顺序，避免长轨递推放大舍入差异。
    world = rotate_xyz(projection, box[:, 3], to_world=True)
    local = rotate_xyz(world, box[:, 3])
    limit = size * size.new_tensor((.20, .20, .15))
    local = torch.maximum(torch.minimum(local, limit), -limit)
    n = count.to(box.dtype)
    weight = n / (n + 6.)
    delta = rotate_xyz(local, box[:, 3], to_world=True) * weight[:, None]
    return delta, count


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(in_channels, out_channels, 1),
                         nn.BatchNorm1d(out_channels), nn.ReLU())


def _linear_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_channels, out_channels),
                         nn.BatchNorm1d(out_channels), nn.ReLU())


def _use_packed_points(value, valid, valid_count, feature_bf16):
    # 外层从最终去重掩码得到计数；0/1 样本继续使用原 BN running stats 途径。
    return (value.dtype == torch.float32 and not feature_bf16
            and type(valid_count) is int and 2 <= valid_count <= valid.numel())


def _pooled_tokens(value: Tensor, valid: Tensor, count: int, *, measured=None):
    """真实点压紧后做不重叠 ragged max；稀疏帧一真实点对应一 token。

    按原始有效槽顺序分桶，不复制点；floor 边界避免 AdaptiveMaxPool
    在不整除时让同一点进入相邻两桶。固定 gather/max 保持 CUDA 确定性。
    """
    count = int(count)
    if count < 1 or value.ndim != 3 or valid.shape != (value.shape[0], value.shape[-1]):
        raise ValueError('ragged pooling requires [B,C,N], [B,N] and positive token count')
    batch, channels, slots = value.shape
    if slots < 1:
        raise ValueError('ragged pooling requires positive point slots')
    valid = valid.bool()
    order = torch.argsort((~valid).long(), dim=-1, stable=True)
    if measured is None:
        measured = valid.sum(-1)
    token_count = measured.clamp_max(count)
    token = torch.arange(count, device=value.device)[None]
    denominator = token_count.clamp_min(1)[:, None]
    start = torch.div(token * measured[:, None], denominator, rounding_mode='floor')
    stop = torch.div((token + 1) * measured[:, None], denominator, rounding_mode='floor')
    width = (slots + count - 1) // count
    positions = start[..., None] + torch.arange(width, device=value.device)
    token_valid = token < token_count[:, None]
    member_valid = token_valid[..., None] & (positions < stop[..., None])
    indices = order.gather(1, positions.clamp(0, slots - 1).reshape(batch, -1))
    grouped = value.gather(2, indices[:, None].expand(-1, channels, -1)).reshape(batch, channels, count, width)
    pooled = grouped.masked_fill(~member_valid[:, None], -torch.inf).max(-1).values
    return mask_values(pooled, token_valid), token_valid


class SegPointNet(nn.Module):
    """原 SegPointNet：14→64/64/64/128/1024→512/256/128/128→11。"""

    def __init__(self):
        super().__init__()
        widths = (14, 64, 64, 64, 128, 1024)
        self.seq_per_point = nn.ModuleList(
            _conv_block(i, o) for i, o in zip(widths[:-1], widths[1:]))
        widths = (1088, 512, 256, 128, 128)
        self.seq_per_point2 = nn.ModuleList(
            _conv_block(i, o) for i, o in zip(widths[:-1], widths[1:]))
        self.fc = nn.Conv1d(128, 11, 1)

    def forward(self, value: Tensor, valid: Tensor, *, valid_count=None, feature_bf16=False,
                layout=None, packed_input=None, current_slots=0):
        """可选第三个返回值为末帧有效点的分类前特征，顺序与去重掩码相同。"""
        factorized = execution_lab_enabled('factorized_projection')
        if factorized and feature_bf16:
            raise ValueError('factorized_projection is FP32 engineering only; BF16 is not supported')
        if not factorized and _use_packed_points(value, valid, valid_count, feature_bf16):
            if layout is None:
                layout = PointSlotLayout(valid)
            rows = layout.pack(value) if packed_input is None else packed_input
            high, low = point_blocks(self.seq_per_point, rows, retain_second=True)
            pooled = layout.max_per_group(high)
            fused = torch.cat((low, pooled.index_select(0, layout.group_indices)), dim=1)
            output, _ = point_blocks(self.seq_per_point2, fused)
            result = (layout.restore(project_rows(self.fc, output)).transpose(1, 2),
                      layout.restore(low).transpose(1, 2))
            if current_slots:
                # 压紧行按原始槽排序；只取当扫的真实行，不展开四帧的 128 维表征。
                current = layout.slot_indices >= layout.slots - current_slots
                return (*result, output.detach()[current])
            return result
        for index, layer in enumerate(self.seq_per_point):
            value, _ = masked_sequence(layer, value, valid, valid_count=valid_count,
                                       feature_bf16=feature_bf16, input_is_masked=index > 0)
            if index == 1:
                point_features = value
        pooled, _ = masked_max_pool(value, valid)
        if factorized:
            value = factorized_global_block(self.seq_per_point2[0], point_features, pooled, valid,
                                            valid_count=valid_count)
            remaining_layers = tuple(self.seq_per_point2)[1:]
        else:
            value = torch.cat((point_features, pooled.expand(-1, -1, value.shape[-1])), dim=1)
            remaining_layers = self.seq_per_point2
        for index, layer in enumerate(remaining_layers):
            value, _ = masked_sequence(layer, value, valid, valid_count=valid_count,
                                       feature_bf16=feature_bf16, input_is_masked=index > 0)
        if feature_bf16:
            with torch.autocast(device_type=value.device.type, enabled=False):
                result = mask_values(self.fc(value.float()), valid), point_features.float()
        else:
            result = mask_values(self.fc(value), valid), point_features
        if current_slots:
            current = value.detach()[:, :, -current_slots:].transpose(1, 2)
            return (*result, current[valid[:, -current_slots:]])
        return result


class MiniSoftWeightHead(nn.Module):
    """用 Seg 分类前的当前点表征单独调整 Mini 的汇聚权重。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(129, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: Tensor, probability: Tensor) -> Tensor:
        p = probability.detach()
        inputs = torch.cat((features.detach().to(p), p[:, None]), dim=-1)
        residual = self.net(inputs).squeeze(-1).tanh()
        return p + p * (1. - p) * residual


class MiniPointNet(nn.Module):
    """原 MiniPointNet 层宽；概率加权在 per-point latent 后、max前。"""

    def __init__(self):
        super().__init__()
        widths = (13, 64, 128, 256, 512)
        self.per_point = nn.ModuleList(
            _conv_block(i, o) for i, o in zip(widths[:-1], widths[1:]))
        self.hidden = nn.ModuleList((_linear_block(512, 512), _linear_block(512, 256)))

    def forward(self, value: Tensor, valid: Tensor, foreground: Tensor, *, valid_count=None,
                row_count=None, feature_bf16=False, layout=None, current_weights=None):
        weights = foreground.detach()
        if current_weights is not None:
            current_slots = weights.shape[1] // 4
            if weights.shape[1] != 4 * current_slots or current_weights.shape != (weights.shape[0], current_slots):
                raise ValueError('Mini current weights must cover only the last of four equally sized frames')
            # 仅最后一帧的新权重接收定位梯度，前三帧保留原始 Seg 概率。
            weights = torch.cat((weights[:, :3 * current_slots], current_weights), dim=1)
        if _use_packed_points(value, valid, valid_count, feature_bf16):
            if layout is None:
                layout = PointSlotLayout(valid)
            features, _ = point_blocks(self.per_point, layout.pack(value))
            row_weights = weights[layout.group_indices, layout.slot_indices, None]
            value = layout.max_per_group(features * row_weights)
            row_valid = layout.present
        else:
            for index, layer in enumerate(self.per_point):
                value, _ = masked_sequence(layer, value, valid, valid_count=valid_count,
                                           feature_bf16=feature_bf16, input_is_masked=index > 0)
            value = value * weights[:, None]
            value, row_valid = masked_max_pool(value, valid)
            value = value.squeeze(-1)
            row_valid = row_valid.squeeze(-1)
        for index, layer in enumerate(self.hidden):
            value, _ = masked_sequence(layer, value, row_valid, valid_count=row_count,
                                       feature_bf16=feature_bf16, input_is_masked=index > 0)
        return value.float() if feature_bf16 else value


class FeaturePointNet(nn.Module):
    """原 FeaturePointNet 的 128 维 token；池化桶数与通道数分开定义。"""

    def __init__(self, token_count: int = 128):
        super().__init__()
        self.token_count = int(token_count)
        if self.token_count < 1:
            raise ValueError("token_count must be positive")
        widths = (14, 64, 64, 64, 128, 1024)
        self.seq_per_point = nn.ModuleList(
            _conv_block(i, o) for i, o in zip(widths[:-1], widths[1:]))
        widths = (1088, 512, 256, 128, 128)
        self.seq_per_point2 = nn.ModuleList(
            _conv_block(i, o) for i, o in zip(widths[:-1], widths[1:]))
        self.fc = nn.Conv1d(128, 128, 1)

    def forward(self, value: Tensor, valid: Tensor, *, valid_count=None, token_valid_count=None,
                feature_bf16=False, layout=None, packed_input=None, frame_counts=None):
        factorized = execution_lab_enabled('factorized_projection')
        if factorized and feature_bf16:
            raise ValueError('factorized_projection is FP32 engineering only; BF16 is not supported')
        if (not factorized and _use_packed_points(value, valid, valid_count, feature_bf16)
                and type(token_valid_count) is int and 2 <= token_valid_count <= len(valid) * self.token_count):
            points = PointSlotLayout(valid) if layout is None else layout
            rows = points.pack(value) if packed_input is None else packed_input
            high, low = point_blocks(self.seq_per_point, rows, retain_second=True)
            pooled = points.max_per_group(high)
            tokens, token_valid = _pooled_tokens(points.restore(low).transpose(1, 2),
                                                valid, self.token_count, measured=frame_counts)
            token_slots = PointSlotLayout(token_valid, present=points.present)
            fused = torch.cat((token_slots.pack(tokens), pooled.index_select(0, token_slots.group_indices)), dim=1)
            output, _ = point_blocks(self.seq_per_point2, fused)
            return token_slots.restore(project_rows(self.fc, output)).transpose(1, 2), token_valid
        for index, layer in enumerate(self.seq_per_point):
            value, _ = masked_sequence(layer, value, valid, valid_count=valid_count,
                                       feature_bf16=feature_bf16, input_is_masked=index > 0)
            if index == 1:
                point_features = value
        pooled, _ = masked_max_pool(value, valid)
        tokens, token_valid = _pooled_tokens(point_features, valid, self.token_count, measured=frame_counts)
        if valid_count is not None and token_valid_count is None:
            token_valid_count = int(token_valid.sum().item())
        if factorized:
            # 第一维为 B*frames：每帧的 pooled 独立投影，不跨帧共享全局值。
            value = factorized_global_block(self.seq_per_point2[0], tokens, pooled, token_valid,
                                            valid_count=token_valid_count)
            remaining_layers = tuple(self.seq_per_point2)[1:]
        else:
            value = torch.cat((tokens, pooled.expand(-1, -1, self.token_count)), dim=1)
            remaining_layers = self.seq_per_point2
        for index, layer in enumerate(remaining_layers):
            value, _ = masked_sequence(layer, value, token_valid, valid_count=token_valid_count,
                                       feature_bf16=feature_bf16, input_is_masked=index > 0)
        if feature_bf16:
            with feature_autocast(value, enabled=True):
                source = self.fc(value)
            return mask_values(source.float(), token_valid), token_valid
        return mask_values(self.fc(value), token_valid), token_valid


class B0Observation(nn.Module):
    """一次 B0 前向产生粗定位和两条后续分支需要的真实点特征。"""

    def __init__(self, token_count: int = 128, *, query_context: bool = False,
                 coarse_condition: bool = False, time_scale: float = .5,
                 mini_soft_weight: bool = False):
        super().__init__()
        self.execution_profile = 'legacy'
        self.query_context = bool(query_context)
        self.coarse_condition = bool(coarse_condition)
        self.context_time_scale = float(time_scale)
        if self.coarse_condition and (not self.query_context or self.context_time_scale <= 0):
            raise ValueError('v35 coarse conditioning requires query context and positive time_scale')
        self.seg_pointnet = SegPointNet()
        self.mini_pointnet = MiniPointNet()
        self.feature_pointnet = FeaturePointNet(token_count)
        # 与 SeqTrack 相同的 256 维粗定位输入；质量摘要仅保留给后续接口。
        self.coarse_box_head = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 5))
        # XYZ + sin/cos；初始化 yaw=0，消除零向量 atan2 和仅 sin 的角度歧义。
        with torch.no_grad():
            self.coarse_box_head[-1].weight[3:].zero_()
            self.coarse_box_head[-1].bias[3:].copy_(torch.tensor([0., 1.]))
        if self.coarse_condition:
            # 新条件分支不消耗旧公共模块或后续B1/B2的初始化RNG。
            with torch.random.fork_rng(devices=[]):
                self.coarse_history_condition = nn.Sequential(
                    nn.Linear(36, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 256))
                nn.init.xavier_uniform_(self.coarse_history_condition[0].weight)
                nn.init.zeros_(self.coarse_history_condition[0].bias)
                nn.init.zeros_(self.coarse_history_condition[-1].weight)
                nn.init.zeros_(self.coarse_history_condition[-1].bias)
        self.mini_soft_weight_head = None
        if mini_soft_weight:
            with torch.random.fork_rng(devices=[]):
                self.mini_soft_weight_head = MiniSoftWeightHead()

    @staticmethod
    def measurement_mask(batch: Mapping[str, Tensor]) -> Tensor:
        cache = materialization_cache(batch)
        cached = None if cache is None else cache.point_mask(batch)
        if cached is not None:
            return cached
        points, valid = batch['points'], batch['point_valid']
        if points.ndim != 4 or points.shape[1] != 4 or points.shape[-1] != 5:
            raise ValueError("B0 points must be [B,4,N,5]")
        if valid.shape != points.shape[:-1] or points.shape[2] < 1:
            raise ValueError("B0 point_valid must match nonempty point slots")
        history_valid = batch['history_valid'].to(points.device).bool()
        if history_valid.shape != (len(points), 3):
            raise ValueError("history_valid must be [B,3]")
        exists = torch.cat((history_valid, torch.ones_like(history_valid[:, :1])), dim=1)
        result = unique_valid_mask(valid.to(points.device).bool() & exists[..., None],
                                   batch.get('point_ids'))
        if cache is not None:
            cache.remember_point_mask(batch, result)
        return result

    @staticmethod
    @torch.no_grad()
    def observation_support(clean: Tensor, valid: Tensor, foreground: Tensor,
                            history_boxes: Tensor, box_size: Tensor, *, count=None):
        """当前参数重编码的预测支持；历史只计输入框内 FG，当前计全 crop。

        所有输入已换到 anchor-local；valid 是逐帧 raw-ID 去重后的真实测量。
        点量与 FG 量均以点槽容量归一化，无点熵为零，不读取 GT 标签。
        """
        probability = torch.where(valid, foreground.detach(), 0.)
        if count is None:
            count = valid.sum(-1).to(clean.dtype)
        delta = clean[:, :3, :, :3] - history_boxes[:, :, None, :3]
        yaw = history_boxes[..., 3, None]
        sine, cosine = yaw.sin(), yaw.cos()
        x, y = delta[..., 0], delta[..., 1]
        local = torch.stack((cosine * x + sine * y, -sine * x + cosine * y,
                             delta[..., 2]), dim=-1)
        inside = (local.abs() <= box_size[:, None, None] * .5 + 1e-7).all(-1)
        history_mass = (probability[:, :3] * inside).sum(-1)
        current_mass = probability[:, -1].sum(-1, keepdim=True)
        mass = torch.cat((history_mass, current_mass), dim=1)
        bounded = probability.clamp(1e-6, 1. - 1e-6)
        entropy = -(bounded * bounded.log() + (1. - bounded) * (1. - bounded).log())
        entropy = (entropy * valid).sum(-1) / count.clamp_min(1.) / math.log(2.)
        normalizer = math.log1p(clean.shape[2])
        support = torch.stack((torch.log1p(count) / normalizer,
                               torch.log1p(mass) / normalizer, entropy), dim=-1)
        return support[:, :3], support[:, -1]

    def forward(self, batch: Mapping[str, Tensor]) -> ObservationFeatures:
        points = batch['points']
        cache = materialization_cache(batch)
        canonical = None if cache is None else cache.canonical_values(batch)
        if canonical is None:
            valid = self.measurement_mask(batch)
            clean = torch.where(valid[..., None], points, 0.)
            if not bool(torch.isfinite(clean).all()):
                raise ValueError("valid measurements must be finite")
        else:
            valid, clean = canonical['point_valid'], canonical['points']
        batch_size, frames, count, _ = points.shape
        boxes = batch['history_boxes'].to(points)
        size = batch['box_size'].to(points)
        if boxes.shape != (batch_size, 3, 4) or size.shape != (batch_size, 3):
            raise ValueError("history_boxes/box_size must be [B,3,4]/[B,3]")
        if not positive_finite_size(size):
            raise ValueError("box_size must be finite positive L/W/H")
        history_valid = batch['history_valid'].to(points.device).bool()
        boxes = torch.where(history_valid[..., None], boxes, 0.).detach()
        if not bool(torch.isfinite(boxes).all()):
            raise ValueError("valid history boxes must be finite")
        yaw_anchor = anchor_yaw(batch, points)
        boxes = transform_boxes(boxes, yaw_anchor)
        boxes = torch.where(history_valid[..., None], boxes, 0.)
        clean = torch.cat((rotate_xyz(clean[..., :3], yaw_anchor), clean[..., 3:]), dim=-1)
        # BC 的前向先验仅来自输入历史框；当前未知框没有 GT BC 输入。
        corners = box_corners_xyz(boxes, size[:, None])
        landmarks = torch.cat((boxes[..., None, :3], corners), dim=-2)
        history_bc = torch.linalg.vector_norm(
            clean[:, :3, :, None, :3] - landmarks[:, :, None], dim=-1)
        candidate_bc = torch.cat((history_bc, points.new_zeros(batch_size, 1, count, 9)), dim=1)
        candidate_bc = torch.where(valid[..., None], candidate_bc, 0.)
        point_input = torch.cat((clean, candidate_bc), dim=-1)
        flat_valid = valid.reshape(batch_size, frames * count)
        frame_valid = valid.reshape(batch_size * frames, count)
        flat_input = point_input.reshape(batch_size, frames * count, 14).transpose(1, 2)
        frame_counts = valid.sum(-1)
        frame_present = frame_counts > 0
        sequence_valid = frame_present.any(-1)
        point_count = row_count = token_valid_count = None
        feature_bf16 = self.execution_profile == 'optimized_bf16'
        if self.execution_profile != 'legacy':
            token_counts = frame_counts.clamp_max(self.feature_pointnet.token_count)
            point_count, row_count, token_valid_count = torch.stack((
                frame_counts.sum(), sequence_valid.sum(), token_counts.sum())).cpu().tolist()
        endpoint_layout = frame_layout = packed_input = None
        if (_use_packed_points(flat_input, flat_valid, point_count, feature_bf16)
                and not execution_lab_enabled('factorized_projection')):
            # 两种分组只改变行边界；三路共享本次 forward 的有效点次序。
            endpoint_layout = PointSlotLayout(flat_valid, present=sequence_valid)
            if token_valid_count >= 2:
                frame_layout = endpoint_layout.regroup(frame_valid, present=frame_present.flatten())
                # 求输入梯度时保留两个原始 gather 节点及其累加顺序。
                if not flat_input.requires_grad:
                    packed_input = endpoint_layout.pack(flat_input)
        seg_output = self.seg_pointnet(flat_input, flat_valid,
            valid_count=point_count, feature_bf16=feature_bf16, layout=endpoint_layout, packed_input=packed_input,
            current_slots=count if self.mini_soft_weight_head is not None else 0)
        segmentation, features = seg_output[:2]
        logits = segmentation[:, :2].transpose(1, 2).reshape(batch_size, frames, count, 2)
        bc = segmentation[:, 2:].transpose(1, 2).reshape(batch_size, frames, count, 9)
        foreground = logits.softmax(-1)[..., 1] * valid.to(points.dtype)
        current_weights = None
        if self.mini_soft_weight_head is not None:
            current_valid_mask = valid[:, -1]
            p = foreground[:, -1].detach()
            adjusted = self.mini_soft_weight_head(seg_output[2], p[current_valid_mask])
            current_weights = p.masked_scatter(current_valid_mask, adjusted)
        mini_input = torch.cat((clean[..., :4], bc), dim=-1)
        pooled = self.mini_pointnet(
            mini_input.reshape(batch_size, frames * count, 13).transpose(1, 2),
            flat_valid, foreground.reshape(batch_size, frames * count),
            valid_count=point_count, row_count=row_count, feature_bf16=feature_bf16,
            layout=endpoint_layout, current_weights=current_weights)
        per_frame_count = frame_counts.to(points.dtype)
        current_count = per_frame_count[:, -1]
        current_valid = current_count > 0
        history_support, current_support = None, None
        if self.coarse_condition or self.query_context:
            history_support, current_support = self.observation_support(
                clean, valid, foreground, boxes, size, count=per_frame_count)
            current_entropy = current_support[:, 2]
        else:
            probability = foreground[:, -1].detach().clamp(1e-6, 1. - 1e-6)
            entropy = -(probability * probability.log() + (1. - probability) * (1. - probability).log())
            current_entropy = (entropy * valid[:, -1]).sum(-1) / current_count.clamp_min(1.) / math.log(2.)
        quality = torch.stack((
            torch.log1p(current_count) / math.log1p(count),
            torch.log1p(per_frame_count[:, :3].sum(-1)) / math.log1p(3 * count),
            current_entropy, history_valid.to(points.dtype).mean(-1)), dim=-1).detach()
        descriptor = None
        coarse_input = pooled
        if self.coarse_condition:
            descriptor = history_descriptor(batch, boxes, history_valid, size, history_support,
                                            self.context_time_scale, include_initial=True)
            condition = self.coarse_history_condition(torch.cat((descriptor, current_support.detach()), dim=-1))
            coarse_input = pooled + condition
        coarse, _ = masked_sequence(self.coarse_box_head, coarse_input, sequence_valid,
                                    valid_count=row_count)
        nonzero = coarse[:, 3].square() + coarse[:, 4].square() > 1e-12
        yaw = torch.atan2(torch.where(nonzero, coarse[:, 3], 0.),
                          torch.where(nonzero, coarse[:, 4], 1.))
        coarse = torch.cat((coarse[:, :3], yaw[:, None]), dim=-1)
        coarse = transform_boxes(coarse, yaw_anchor, to_world=True)
        coarse = torch.where(sequence_valid[:, None], coarse, 0.)
        source, source_valid = self.feature_pointnet(
            point_input.reshape(batch_size * frames, count, 14).transpose(1, 2),
            frame_valid, valid_count=point_count, token_valid_count=token_valid_count,
            feature_bf16=feature_bf16, layout=frame_layout, packed_input=packed_input,
            frame_counts=frame_counts.flatten())
        return ObservationFeatures(
            coarse_box=coarse,
            point_features=features.transpose(1, 2).reshape(batch_size, frames, count, 64),
            source_tokens=source.transpose(1, 2).reshape(batch_size, frames, -1, 128),
            source_valid=source_valid.reshape(batch_size, frames, -1),
            segmentation_logits=logits, bc_prediction=bc,
            foreground_probability=foreground, quality=quality, current_valid=current_valid,
            sequence_valid=sequence_valid,
            coarse_features=pooled if self.query_context else None,
            history_support=history_support, current_support=current_support, history_descriptor=descriptor)
