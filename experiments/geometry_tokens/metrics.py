"""只在前向完成后读取 Test 标签，按当前帧 raw ID 追踪目标证据。"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from models.ct_v41 import observation as native
from models.ct_v41.cpu_geometry import training_box_metrics
from models.ct_v41.geometry import rotate_xyz
from utils.tracking_metrics import metric_contributions
from .model_variant import _slot_order, group_slots


def arr(x):
    return x.detach().cpu().numpy()


@contextmanager
def trace_reader(tracker):
    captured = {}
    original = native._pooled_tokens

    def capture_pool(value, valid, *args, **kwargs):
        captured['low'] = value.detach()
        return original(value, valid, *args, **kwargs)

    def capture_reader(module, args, kwargs):
        _, batch, seed, query = args
        pool = kwargs['pool']
        captured.update(seed=seed.detach(), query=query.detach(), ordered=pool['ordered'],
                        valid=pool['valid'], xyz=pool['xyz'], size=batch['box_size'])

    with patch.object(native, '_pooled_tokens', capture_pool), \
         tracker.decoder.local_reader.register_forward_pre_hook(capture_reader, with_kwargs=True):
        yield captured


def selected_reader_slots(captured, output):
    """按实际 q0 种子与稳定 ID 次序重建每角 top16，核对模型的读取计数。"""
    order = captured['ordered']['order']
    seed, size = captured['seed'], captured['size']
    xyz = captured['ordered']['xyz']
    centers = native.box_corners_xyz(seed, size[:, None])[:, 0]
    delta = xyz[:, None] - centers[:, :, None]
    distance = (rotate_xyz(delta, seed[:, 0, 3]) / size[:, None, None]).square().sum(-1)
    valid = captured['valid'].gather(1, order)[:, None] & captured['query'][:, :, None]
    eligible = valid & (distance <= 1.)
    indices = distance.masked_fill(~eligible, torch.inf).argsort(dim=-1, stable=True)[..., :16]
    keep = eligible.gather(2, indices)
    if not torch.equal(keep.sum(-1), output.decoder.local_selected_count):
        raise ValueError('local reader top16 reconstruction disagrees with forward')
    slots = order[:, None].expand(-1, 8, -1).gather(2, indices)
    result = torch.zeros_like(order)
    result.scatter_add_(1, slots.flatten(1), keep.long().flatten(1))
    return result > 0


def frame_rows(batch, out, identifying, trace, *, spatial):
    valid = trace['valid']
    xyz = rotate_xyz(trace['xyz'], batch['anchor_box'][:, 3])
    token_valid = arr(out.observation.source_valid[:, -1])
    count = token_valid.shape[-1]
    mapping = arr(group_slots(xyz, valid, count, spatial))
    low = trace['low'].reshape(len(valid), 4, 64, -1)[:, -1].transpose(1, 2)
    if spatial:
        # _pooled_tokens 收到 Morton 顺序。恢复原点槽后再核对标签。
        inverse = _slot_order(xyz, valid, True).argsort(dim=-1)
        low = low.gather(1, inverse[..., None].expand_as(low))
    lows, coordinates = arr(low), arr(xyz)
    reader = arr(selected_reader_slots(trace, out))
    positive = arr(out.observation.foreground_probability[:, -1]) >= .5
    labels = arr(batch['segmentation_labels'][:, -1]) == 1
    boxes = torch.cat((out.observation.coarse_box[:, None], out.decoder.support_center.raw_box[:, None],
                       out.candidates.boxes, out.accepted_box[:, None]), 1)
    geom, _ = training_box_metrics(arr(boxes).astype(float), arr(batch['target_box']).astype(float),
        arr(batch['box_size']).astype(float), arr(batch['target_box_size']).astype(float))
    usable = arr(out.candidates.valid)
    best = np.where(usable, geom[:, 2:6, 0], -1.).argmax(1)
    if not usable.any(1).all():
        raise ValueError('E58 requires at least one valid candidate')
    success, precision = metric_contributions(geom[:, -1, 1], geom[:, -1, 2])
    records = []
    for i, identity in enumerate(identifying):
        valid_i = mapping[i] >= 0
        groups = mapping[i, valid_i]
        features, coords = lows[i, valid_i], coordinates[i, valid_i]
        own = labels[i, valid_i]
        occupancy = np.bincount(groups, minlength=count)
        if not np.array_equal(occupancy > 0, token_valid[i]):
            raise ValueError('point-to-token mapping disagrees with source_valid')
        target_mass = np.bincount(groups[own], minlength=count)
        maxima = np.full((count, 64), -np.inf, dtype=features.dtype)
        np.maximum.at(maxima, groups, features)
        # 严格正激活，取逐通道最大值的点；并列最大允许多个点作为贡献者。
        winners = ((features > 0.) & (features == maxima[groups])).any(axis=-1)
        winner_mass = np.bincount(groups[own & winners], minlength=count)
        sums = np.zeros((count, 3))
        np.add.at(sums, groups, coords)
        centers = sums / np.maximum(1, occupancy)[:, None]
        radii = np.linalg.norm(coords - centers[groups], axis=-1)
        row = dict(identity, current_points=int(valid_i.sum()), target_points=int(own.sum()),
            target_fg=int(np.sum(own & positive[i, valid_i])),
            target_reader=int(np.sum(own & reader[i, valid_i])),
            target_fg_reader=int(np.sum(own & reader[i, valid_i] & positive[i, valid_i])),
            target_pool_winners=int((own & winners).sum()), target_tokens=int(np.count_nonzero(target_mass)),
            target_winner_tokens=int(np.count_nonzero(winner_mass)), empty_tokens=int((occupancy == 0).sum()),
            target_top4_mass=int(np.sort(target_mass)[-4:].sum()), token_capacity=count,
            radius_sum_m=float(radii.sum()), radius_p95_m=float(np.percentile(radii, 95)) if len(radii) else None,
            raw_gt_points=int(batch['diagnostic_target_count'][i]),
            crop_gt_points=int(batch['diagnostic_crop_target_count'][i]),
            best_slot=int(best[i]), selected=int(out.selected_index[i]), success=float(100*success[i]),
            precision=float(100*precision[i]))
        for name, idx in [('coarse', 0), ('raw_q0', 1), ('best', best[i]+2), ('final', 6)]:
            row[name+'_iou'] = float(geom[i, idx, 0])
            row[name+'_error_m'] = float(geom[i, idx, 2])
        row['bad_supply'] = int(row['best_iou'] < .5)
        records.append(row)
    return records
