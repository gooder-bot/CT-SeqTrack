"""v41 被动训练统计：全量轻量摘要、固定 1/16 端点 IoU，无额外 forward。

只消费 detached 的已准备输入与输出。桶按 epoch/branch/零起点 depth/
oldest-first 三槽 provenance 定义；计数不改变采样、损失或 accepted。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .data import stable_seed
from .base_losses import observation_loss_statistics
from .identity import TRAINING_DIAGNOSTICS_SCHEMA
from utils.tracking_metrics import LocalYawBox, box_metrics
from utils.diagnostic_transfer import tensors_to_numpy


LOCAL_FIELDS = ('local_neighbor_count', 'local_selected_count',
                'local_mean_support', 'local_delta_norm')
LATERAL_FIELDS = ('base_box', 'box', 'suggestion', 'gate', 'applied', 'support_count')


class TrainingDiagnostics:
    SCHEMA = TRAINING_DIAGNOSTICS_SCHEMA

    def __init__(self, seed=42, *, optimized=False, q0_center_weighting='uniform'):
        self.seed = int(seed)
        self.optimized = bool(optimized)
        self.q0_center_weighting = q0_center_weighting
        self.reset(0)

    def reset(self, epoch):
        self.epoch = int(epoch)
        self.groups = {}
        self.totals = self._bucket()
        self.batch_losses = {}
        self.batch_loss_valid_counts = {}
        self.batches = 0
        self.sampled_geometry = []
        self.q0_replay_rows = []

    @staticmethod
    def _bucket():
        return dict(endpoints=0, statistics={}, loss_statistics={})

    @staticmethod
    def _accumulate(bucket, name, value):
        value = np.asarray(value, dtype=np.float64)
        if not np.isfinite(value).all():
            raise FloatingPointError('non-finite v41 training diagnostic: ' + name)
        stats = bucket['statistics'].setdefault(name, dict(sum=np.zeros_like(value), count=0))
        stats['sum'] += value
        stats['count'] += 1

    @staticmethod
    def _cpu(value):
        return value.detach().cpu().numpy()

    @torch.no_grad()
    def _add_observation_batch(self, rows, batch, output, losses):
        """必须在本 batch 的已有 forward/loss 之后调用；不持有其计算图。"""
        count = len(rows)
        self.batches += 1
        observation, decoder = output.observation, output.decoder
        target = batch['target_box'].detach()
        boxes = dict(coarse=observation.coarse_box.detach(), fine=decoder.q0_box.detach())
        lateral = getattr(decoder, 'lateral', None)
        if lateral is not None:
            boxes['original_q0'] = lateral.base_box.detach()
        arrays = {key: value for key, value in batch.items()
                  if key.startswith('diagnostic_') and torch.is_tensor(value)}
        if 'diagnostic_target_count' in arrays and 'physical_displacement' in batch:
            arrays['diagnostic_gt_xy_displacement'] = batch['physical_displacement'].detach().norm(dim=-1)
        valid = batch['point_valid'].bool()
        labels = batch['segmentation_labels']
        arrays.update(point_count=valid.sum(-1),
                      sampled_target_count=((labels == 1) & valid).sum(-1),
                      history_exists=batch['history_valid'],
                      history_is_initial=batch['history_is_initial'])
        # 派生 CPU 标志仍在原位置插入，保持后续逐字段累计顺序。
        derived_position = len(arrays)
        for name in ('history_support', 'current_support'):
            value = getattr(observation, name, None)
            if value is not None:
                arrays[name] = value
        for name in LOCAL_FIELDS + ('query_context_norm',):
            value = getattr(decoder, name, None)
            if value is not None:
                arrays[name] = value
        for name, box in boxes.items():
            error = box[:, :3] - target[:, :3]
            arrays[name + '_center_error_xyz_m'] = error
            arrays[name + '_center_error_m'] = error.norm(dim=-1)
            arrays[name + '_center_xy_error_m'] = error[:, :2].norm(dim=-1)
            arrays[name + '_absolute_z_error_m'] = error[:, 2].abs()
            angle = box[:, 3] - target[:, 3]
            arrays[name + '_yaw_error_rad'] = torch.atan2(angle.sin(), angle.cos()).abs()
        detached_losses = observation_loss_statistics(batch, output, q0_center_weighting=self.q0_center_weighting)
        detached_losses.update(getattr(output, 'loss_statistics', {}))
        scalar_losses = {name: value for name, value in losses.items()
                         if name.startswith('loss_') and torch.is_tensor(value) and value.ndim == 0}
        quality_valid = torch.ones(count, dtype=torch.bool, device=target.device)
        valid_counts = dict(main_quality=quality_valid.sum(),
            coarse_and_main_endpoints=observation.sequence_valid.sum())
        if decoder.history_boxes is not None:
            valid_counts['history_box_frames'] = batch['history_valid'].sum()
        valid_counts.update(current_real_points=valid[:, -1].sum(), history_real_points=valid[:, :-1].sum(),
            current_observed_frames=valid[:, -1].any(-1).sum(),
            history_observed_frames=valid[:, :-1].any(-1).sum())
        if 'physical_valid' in batch:
            valid_counts['physical_and_sigma_endpoints'] = (batch['physical_valid'].bool() & output.prior.valid).sum()
        packet = {('array', name): value for name, value in arrays.items()}
        packet.update({('active',): observation.sequence_valid.bool(),
                       ('provenance',): batch['history_box_provenance']})
        packet.update({('endpoint', name, key): value for name, terms in detached_losses.items()
                       for key, value in terms.items()})
        packet.update({('scalar', name): value for name, value in scalar_losses.items()})
        packet.update({('count', name): value for name, value in valid_counts.items()})
        replay_events = [row.get('q0_replay_event') or row.get('joint_replay_event') for row in rows]
        local_vote = getattr(output, 'local_vote', None)
        if lateral is None and local_vote is None and any(row.get('q0_replay_event') for row in rows):
            raise ValueError('q0 replay diagnostics require the lateral estimate')
        replay_indices = [i for i, event in enumerate(replay_events) if event and lateral is not None]
        if replay_indices:
            replay_ids = torch.as_tensor(replay_indices, device=target.device)
            for name in LATERAL_FIELDS:
                packet['q0_replay', name] = getattr(lateral, name).index_select(0, replay_ids)
            positives = labels[:, -1].index_select(0, replay_ids) > .5
            packet['q0_replay', 'target_points'] = (positives & lateral.valid.index_select(0, replay_ids)).sum(-1)
            packet['q0_replay', 'target_votes'] = (positives & lateral.support.index_select(0, replay_ids)).any(-1)
        copied = tensors_to_numpy(packet, optimized=self.optimized)
        if local_vote is not None:
            for row, event in zip(rows, replay_events):
                if event:
                    self.q0_replay_rows.append(dict(tracklet=row['tracklet_key'],
                        frame=int(row['request'].frame), event=event))
        for j, i in enumerate(replay_indices):
            row = rows[i]
            estimates = {name: copied['q0_replay', name][j].tolist() for name in LATERAL_FIELDS}
            gate_supervision = 'none'
            if estimates['support_count'] >= 3:
                gate_supervision = 'fit' if copied['q0_replay', 'target_votes'][j] else 'reject'
            self.q0_replay_rows.append(dict(tracklet=row['tracklet_key'], frame=int(row['request'].frame),
                event=replay_events[i], vote_supervised_points=int(copied['q0_replay', 'target_points'][j]),
                gate_supervision=gate_supervision, **estimates))
        arrays = {name: copied['array', name] for name in arrays}
        active, provenance = copied['active',], copied['provenance',].astype(np.int64)
        endpoint_losses = {name: {key: copied['endpoint', name, key] for key in terms}
                           for name, terms in detached_losses.items()}
        sampled_targets, real_points = arrays['sampled_target_count'], arrays['point_count']
        sequence_empty = real_points.sum(-1) == 0
        derived = dict(sequence_empty=sequence_empty,
            all_sampled_four_frames_background=(~sequence_empty & (sampled_targets.sum(-1) == 0)),
            current_sampled_missing_history_has_target=((sampled_targets[:, -1] == 0)
                & (sampled_targets[:, :-1].sum(-1) > 0)))
        if 'diagnostic_target_count' in arrays and 'diagnostic_crop_target_count' in arrays:
            raw_missing = arrays['diagnostic_target_count'] == 0
            derived.update(current_raw_missing=raw_missing,
                raw_present_but_crop_miss=(~raw_missing & (arrays['diagnostic_crop_target_count'] == 0)))
        items = list(arrays.items())
        arrays = dict(items[:derived_position] + list(derived.items()) + items[derived_position:])
        # 同原实现逐 batch、逐 loss 用 Python float 累加，不在 GPU 跨批归约。
        for name in scalar_losses:
            item = self.batch_losses.setdefault(name, dict(row_weighted_sum=0., rows=0, batch_sum=0.))
            scalar = float(copied['scalar', name])
            item['row_weighted_sum'] += scalar * count
            item['rows'] += count
            item['batch_sum'] += scalar
        valid_counts = {name: int(copied['count', name]) for name in valid_counts}
        for name, value in valid_counts.items():
            self.batch_loss_valid_counts[name] = self.batch_loss_valid_counts.get(name, 0) + value
        sampled = []
        for i, row in enumerate(rows):
            request = row['request']
            if request.epoch != self.epoch:
                raise ValueError('training diagnostic epoch differs from the raw request')
            origin = tuple(int(x) for x in provenance[i])
            depth = int(request.frame - request.window_start)
            key = f'b{request.branch}/d{depth}/p' + ','.join(map(str, origin))
            group = self.groups.setdefault(key, dict(branch=int(request.branch), depth=depth,
                history_provenance=list(origin), **self._bucket()))
            for bucket in (group, self.totals):
                bucket['endpoints'] += 1
                self._accumulate(bucket, 'coarse_valid', active[i])
                for name, value in arrays.items():
                    if name.startswith('coarse_') and not active[i]:
                        continue  # 全序列空点占位框不作为真实 coarse 预测。
                    self._accumulate(bucket, name, value[i])
                for name, terms in endpoint_losses.items():
                    entry = bucket['loss_statistics'].setdefault(name,
                        dict(numerator_sum=0., valid_endpoints=0., actual_batch_contribution_sum=0.))
                    entry['numerator_sum'] += float(terms['numerator'][i])
                    entry['valid_endpoints'] += float(terms['denominator'][i])
                    entry['actual_batch_contribution_sum'] += float(terms['batch_contribution'][i])
            if stable_seed(self.seed, self.epoch, row['tracklet_key'], request.branch,
                           request.window_start, request.frame, 'v35_training_iou') % 16 == 0:
                sampled.append((i, row, key))
        if sampled:
            # 只有固定 1/16 样本传输框并执行 CPU 旋转几何；不另跑网络。
            indices = torch.tensor([i for i, _, _ in sampled], device=target.device)
            sample_values = dict(truth=target.index_select(0, indices),
                sizes=batch['box_size'].index_select(0, indices),
                target_sizes=batch['target_box_size'].index_select(0, indices))
            sample_values.update({name: value.index_select(0, indices) for name, value in boxes.items()})
            if lateral is not None:
                for name in ('suggestion', 'gate', 'applied', 'support_count'):
                    sample_values[name] = getattr(lateral, name).index_select(0, indices)
            copied = tensors_to_numpy(sample_values, optimized=self.optimized)
            truth, sizes, target_sizes = (copied[name] for name in ('truth', 'sizes', 'target_sizes'))
            predicted = {name: copied[name] for name in boxes}
            for j, (i, row, key) in enumerate(sampled):
                request = row['request']
                record = dict(tracklet=row['tracklet_key'], frame=int(request.frame),
                              branch=int(request.branch), depth=int(request.frame - request.window_start), group=key)
                if lateral is not None:
                    record.update(q0_replay_event=replay_events[i],
                                  original_q0=predicted['original_q0'][j].tolist(),
                                  final_q0=predicted['fine'][j].tolist(),
                                  suggestion_m=float(copied['suggestion'][j]), gate=float(copied['gate'][j]),
                                  applied_m=float(copied['applied'][j]), support_count=int(copied['support_count'][j]))
                for name, values in predicted.items():
                    if name == 'coarse' and not active[i]:
                        record[name + '_iou'] = None
                        continue
                    overlap = box_metrics(LocalYawBox(values[j], sizes[j][[1, 0, 2]]),
                        LocalYawBox(truth[j], target_sizes[j][[1, 0, 2]]),
                        up_axis=(0, 0, 1), mode='geometry_exact')[0]
                    record[name + '_iou'] = overlap
                    for bucket in (self.groups[key], self.totals):
                        self._accumulate(bucket, 'sampled_' + name + '_iou', overlap)
                self.sampled_geometry.append(record)

    @staticmethod
    def _serialize_bucket(bucket):
        result = {key: value for key, value in bucket.items() if key != 'statistics'}
        result['statistics'] = {name: dict(sum=entry['sum'].tolist(), count=entry['count'],
            mean=(entry['sum'] / entry['count']).tolist()) for name, entry in sorted(bucket['statistics'].items())}
        return result

    def summary(self, *, completed_epoch=None, complete=True):
        return dict(schema=self.SCHEMA, seed=self.seed, epoch_index=self.epoch,
            completed_epoch=self.epoch + 1 if completed_epoch is None else int(completed_epoch),
            epoch_complete=bool(complete), batches=self.batches,
            grouping='epoch/branch/depth_zero_based/history_provenance_oldest_first',
            provenance={'0': 'missing', '1': 'known_gt_seed', '2': 'perturbed_seed', '3': 'accepted_prediction'},
            sampling_policy='sha256_endpoint_mod16_v1', iou_sample_denominator=16,
            iou_sample_endpoints=len(self.sampled_geometry),
            iou_sample_fraction=(len(self.sampled_geometry) / self.totals['endpoints']
                                 if self.totals['endpoints'] else 0.),
            loss_semantics=dict(grouped='observation endpoint numerator/valid endpoint denominator; seg 0.1 and main_quality 0.5 coefficients included',
                actual_batch_contribution_sum='sum of endpoint contributions using each original batch denominator; divide by batches for batch-mean objective',
                batch='actual scalar losses; row_weighted_sum/rows matches logged epoch weighting; Full auxiliary losses have no endpoint attribution'),
            totals=self._serialize_bucket(self.totals),
            groups={key: self._serialize_bucket(value) for key, value in sorted(self.groups.items())},
            batch_losses=self.batch_losses, batch_loss_valid_counts=self.batch_loss_valid_counts,
            sampled_geometry=self.sampled_geometry,
            **({'q0_replay_rows': self.q0_replay_rows} if self.q0_replay_rows else {}))

    def write_epoch(self, log_dir, *, completed_epoch=None, complete=True):
        if not log_dir:
            return None
        report = self.summary(completed_epoch=completed_epoch, complete=complete)
        directory = Path(log_dir) / 'training_diagnostics'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"epoch{report['completed_epoch']:03d}.json"
        content = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
        if path.exists():
            if path.read_text(encoding='utf-8') != content:
                raise FileExistsError('existing v41 training diagnostic differs: ' + str(path))
        else:
            # 独占创建；相同已完成 epoch 可读取核对，不覆盖历史证据。
            with path.open('x', encoding='utf-8') as handle:
                handle.write(content)
        return path

    @torch.no_grad()
    def add_batch(self, rows, batch, output, losses):
        self._add_observation_batch(rows, batch, output, losses)
        from .verification import current_q0_support
        targets = getattr(output, 'supervision_targets', {})
        # 同批 Full 损失已保留全部候选的原始支持计数；独立 B0/B1 调用仍可重建 q0。
        support_count = (targets['support_count'][:, 0] if 'support_count' in targets
                         else current_q0_support(output.observation, batch, output.candidates.boxes[:, 0])['count'])
        values = dict(v41_selected_index=output.selected_index,
                      v41_q0_real=output.candidates.raw_valid[:, 0],
                      v41_q0_support_count=support_count,
                      v41_selected_commit_support_count=output.commit_decision.support_mask.sum(-1),
                      v41_trusted_eligible=output.commit_decision.eligible,
                      history_box_provenance=batch['history_box_provenance'])
        if output.verification is not None:
            values['v41_utility'] = output.verification.utility
            score_name = 'v41_q0_geometry_score' if getattr(output, 'joint', None) is not None else 'v41_q0_trusted_score'
            values[score_name] = output.verification.logits[:, 0, 2].sigmoid()
        for name, value in targets.items():
            if torch.is_tensor(value) and value.shape[:1] == output.selected_index.shape:
                values['v41_target_' + name] = value
        values = tensors_to_numpy(values, optimized=self.optimized)
        provenance = values.pop('history_box_provenance')
        for i, row in enumerate(rows):
            request = row['request']
            key = f'b{request.branch}/d{request.frame - request.window_start}/p' + ','.join(
                str(int(value)) for value in provenance[i])
            for bucket in (self.groups[key], self.totals):
                for name, value in values.items():
                    self._accumulate(bucket, name, value[i])
