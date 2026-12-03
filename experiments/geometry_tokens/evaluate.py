"""复用 E58 的原生 Test 事务、八轨迹面板，以及同一合法前态的只读配对。"""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.ct_v41.config import recipe_scope
from models.ct_v41.epoch_runtime import isolated_evaluation_rng
from models.ct_v41.runtime import move_tensors
from tools.check_v41_foreground_containment import TEST_OXTS
from utils.batch_materialization import attach_materialization_cache
from .common import load_host, sha, write_json
from .metrics import frame_rows, trace_reader


TRACKS = ('0019/63', '0019/42', '0020/106', '0020/115',
          '0020/63', '0020/78', '0020/123', '0020/126')


def batches(loader, scope):
    if scope == 'full':
        yield from loader
        return
    ds = loader.dataset
    by_name = {f"{int(a[0]['scene']):04d}/{int(a[0]['track_id'])}": i
               for i, a in enumerate(ds.source.tracklet_anno_list)}
    selected = [by_name[t] for t in TRACKS]
    first = {r.tracklet: r for batch in loader.batch_sampler for r in batch if r.starts_window}
    for frame in range(1, max(ds.lengths[i] for i in selected)):
        yield ds.__getitems__([replace(first[i], frame=frame) for i in selected if frame < ds.lengths[i]])


def identify(rows):
    result = []
    for row in rows:
        step = int(row['request'].frame)
        frame = row['frames'][step]
        track = f"{int(frame['scene_id']):04d}/{int(frame['meta']['track_id'])}"
        result.append(dict(track=track, step=step, scan=int(frame['raw_frame_id'])))
    return result


def report(path, name, rows, n_init):
    with (path / (name + '_frames.csv')).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sums = lambda k: sum(row[k] for row in rows)
    ratio = lambda x, y: x / y if y else None
    result = dict(predictions=len(rows), first_frame_initializations=n_init)
    for metric in ('success', 'precision'):
        result[metric] = (100*n_init + sums(metric))/(n_init + len(rows))
    for box in ('coarse', 'raw_q0', 'best', 'final'):
        for metric in ('iou', 'error_m'):
            col = box + '_' + metric
            result[col] = sums(col) / len(rows)
    for evidence in ('raw_gt_points', 'crop_gt_points', 'target_points'):
        eligible = [row for row in rows if row[evidence] > 0]
        failures = sum(row['bad_supply'] for row in eligible)
        result[evidence + '_bad_supply'] = dict(failures=failures, frames=len(eligible),
                                             rate=ratio(failures, len(eligible)))
    for key in ('target_points', 'target_fg', 'target_pool_winners', 'target_reader', 'target_fg_reader',
                'target_tokens', 'target_winner_tokens', 'target_top4_mass'):
        result['sum_' + key] = sums(key)
    result['empty_token_fraction'] = ratio(sums('empty_tokens'), sums('token_capacity'))
    result['target_top4_fraction'] = ratio(sums('target_top4_mass'), sums('target_points'))
    result['target_token_count_per_nonempty_target_frame'] = ratio(
        sums('target_tokens'), sum(r['target_points'] > 0 for r in rows))
    result['mean_point_to_token_centroid_m'] = ratio(sums('radius_sum_m'), sums('current_points'))
    write_json(path / (name + '.json'), result)
    print(name, result, flush=True)
    return result


def closed(host, meta, loader, args):
    cfg = host.config
    capture = args.arm == 'A0' and args.snapshots is not None and args.scope == 'eight'
    if capture:
        args.snapshots.mkdir(parents=True, exist_ok=False)
    records, fixed, files = [], [], []
    with isolated_evaluation_rng(cfg, 'test', loader, host), trace_reader(host.tracker) as trace:
        host._evaluation_start('test')
        builder = host.evaluation_builder
        builder.detailed_diagnostics = True
        for idx, rows in enumerate(batches(loader, args.scope)):
            identity = identify(rows)
            batch, out = host._forward_raw(rows, builder, training=False)
            try:
                result = frame_rows(batch, out, identity, trace, spatial=args.arm in ('A3','A4'))
                records.extend(result)
                if capture and idx % args.stride == 0:
                    # 保留模型实际读取的张量和独立评分标签。绝不保留 learned features 或 Python 缓存。
                    path = args.snapshots / f'{idx:05}.pt'
                    cpu = {k: v.detach().cpu() for k, v in batch.items() if torch.is_tensor(v)}
                    torch.save(dict(raw=cpu, rows=identity), path)
                    files.append(dict(name=path.name, sha256=sha(path)))
                    fixed.extend(result)
                builder.commit(out, batch, diagnostics=False)
            finally:
                host._release_materialization(batch, builder)
                trace.clear()
            if idx % 30 == 0:
                print(args.arm, args.scope, 'batch', idx, 'predictions', len(records), flush=True)
    n_init = len(loader.dataset.lengths) if args.scope == 'full' else len(TRACKS)
    if args.scope == 'eight' and len(records) != 833:
        raise ValueError(f'eight fixed tracks expected 833 predictions, got {len(records)}')
    if args.scope == 'full' and (n_init, len(records)) != (120, 6304):
        raise ValueError('full KITTI Test coverage mismatch')
    summary = report(args.out, 'closed', records, n_init)
    if args.arm == 'A0':
        ref = (41.64982186419962,49.99108190042511) if args.scope == 'eight' else (72.78019934779573,86.21575323572547)
        write_json(args.out/'baseline_check.json', dict(reference=ref, reproduced=bool(np.allclose(
            [summary['success'], summary['precision']], ref, atol=1e-4, rtol=0))))
    if capture:
        report(args.out, 'paired', fixed, 0)
        write_json(args.snapshots / 'manifest.json', dict(arm='A0', scope=args.scope,
            checkpoint_sha256=meta['checkpoint_sha256'], seed=meta['seed'], oxts_sha256=meta['oxts_sha256'],
            input_metadata=meta['input_metadata'], files=files, predictions=len(fixed), stride=args.stride))


def paired(host, meta, args):
    if args.snapshots is None:
        raise ValueError('paired mode requires A0 --snapshots')
    manifest = json.loads((args.snapshots / 'manifest.json').read_text())
    for key in ('checkpoint_sha256','seed','oxts_sha256','input_metadata'):
        if manifest[key] != meta[key]:
            raise ValueError(f'paired input identity mismatch: {key}')
    all_rows = []
    with trace_reader(host.tracker) as trace:
        for entry in manifest['files']:
            path = args.snapshots / entry['name']
            if sha(path) != entry['sha256']:
                raise ValueError(f'paired input changed: {path}')
            sample = torch.load(path, map_location='cpu', weights_only=True)
            batch = move_tensors(sample['raw'], host.device, evaluation=True)
            batch = attach_materialization_cache(batch, enabled=host.config.execution_profile != 'legacy')
            output = host.tracker(batch, include_local_diagnostics=True)
            all_rows.extend(frame_rows(batch, output, sample['rows'], trace, spatial=args.arm in ('A3','A4')))
            trace.clear()
            del batch, output
    if len(all_rows) != manifest['predictions']:
        raise ValueError('paired sample count mismatch')
    report(args.out, 'paired', all_rows, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('A0','A1','A2','A3','A4'), required=True)
    parser.add_argument('--scope', choices=('eight', 'full'), default='eight')
    parser.add_argument('--mode', choices=('closed','paired','both'), default='both')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--snapshots', type=Path)
    parser.add_argument('--stride', type=int, default=8)
    args = parser.parse_args()
    if args.stride < 1 or (args.mode != 'closed' and args.scope != 'eight'):
        parser.error('stride must be positive; use --mode closed with full Test')
    args.out.mkdir(parents=True, exist_ok=True)
    host, meta = load_host(args.arm, weights=args.weights)
    loader = host.test_dataloader()
    if loader.dataset.source.odometry.identity((19,20)) != TEST_OXTS:
        raise ValueError('unexpected K0/OXTS on Test')
    if loader.dataset.source.input_metadata_sha256 != meta['input_metadata']['content_sha256']:
        raise ValueError('Test input metadata mismatch')
    write_json(args.out / 'identity.json', dict(meta, split='Test', scope=args.scope,
        tracks=list(TRACKS) if args.scope == 'eight' else 'all', snapshot_path=str(args.snapshots)))
    with torch.no_grad(), recipe_scope(host.config):
        if args.mode != 'paired':
            closed(host, meta, loader, args)
        if args.mode != 'closed' and not (args.arm == 'A0' and args.mode == 'both'):
            paired(host, meta, args)


if __name__ == '__main__':
    main()
