"""用冻结的 Support-Center 权重复核六点约束和 K0 里程计的原生 KITTI Test 递推。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

RUN = '20261128-v41-support-center-kitti-lr1e-4-step20-gamma01-gpu1-round2'
E58 = '917c36af9a6fe4908e9d50f8bbf73786051738651aae444fac74418fa7e7cf96'
E59 = '655f43b2855db6386db6a7ca03681e0b1cd38ab7956b58acf02dccb3e67f1904'
TEST_OXTS = {'oxts/0019.txt': '0051b2f95ea9ceb14cb6850d2efa2c594f7c41cee10fc0b5347d5a14982f0ec7',
             'oxts/0020.txt': '91e04acb2f62b38cbc7c40d3ea54df0302abe8bdad6942f04e2e2a31948d6460'}
# success, precision, selected boxes with center error > 10 m
REFERENCE = {
    (58, False, False): (70.5884185146, 83.3888541216, 244),
    (58, True, False): (72.4579702033, 85.7043896051, 141),
    (58, True, True): (72.7801993478, 86.2157532357, 25),
    (59, True, False): (70.3300125363, 82.9627177521, 344),
    (59, True, True): (71.5714508980, 84.6186174953, 203),
}


def compare_k0_frame(row, expected):
    audit = row['k0_odometry']
    for value, column in ((row['selected_index'], 'selected'), (audit['native'], 'native'),
                          (audit['opportunity'], 'opportunity'), (audit['switched'], 'switch'),
                          (row['trusted_write'], 'write')):
        if int(value) != int(expected[column]):
            raise ValueError(f"K0 differs at {expected['track']}/{expected['scan']} in {column}")
    if audit['opportunity']:
        for key, column in (('native_distance_m', 'dist_native'), ('alternative_distance_m', 'dist_prior')):
            if not math.isclose(audit[key], float(expected[column]), abs_tol=1e-6, rel_tol=0.):
                raise ValueError(f"K0 differs at {expected['track']}/{expected['scan']} in {column}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--epoch', type=int, choices=(58, 59), default=58)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--path', help='KITTI tracking training root')
    parser.add_argument('--devices', type=int, help='physical GPU ID')
    parser.add_argument('--v41_foreground_containment', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--v41_k0_odometry', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--v41_oxts_path', help='training/oxts directory or official tracking OXTS ZIP')
    parser.add_argument('--reference_frames', type=Path, help='paired ego_e58.csv or ego_e59.csv')
    args = parser.parse_args(argv)
    arm = (args.epoch, args.v41_foreground_containment, args.v41_k0_odometry)
    if arm not in REFERENCE:
        parser.error('no frozen reference for this epoch and policy combination')
    if args.reference_frames and not args.v41_k0_odometry:
        parser.error('--reference_frames requires --v41_k0_odometry')
    checkpoint = args.checkpoint or ROOT/'output'/RUN/'formal_checkpoints'/f'epoch={args.epoch:03d}.ckpt'
    reference_sha = {58: E58, 59: E59}[args.epoch]
    frames = None
    if args.reference_frames:
        with args.reference_frames.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
            frames = {(r['track'], int(r['scan'])): r for r in rows}
        if len(rows) != len(frames) or len(frames) != 6304:
            raise ValueError('expected 6304 distinct Test prediction frames')

    import torch
    from models.ct_v41.attention import validate_fa_runtime
    from models.ct_v41.config import normalize_config, recipe_scope
    from models.ct_v41.entry import apply_device_selection, configure_numerics, source_identity
    from models.ct_v41.epoch_runtime import isolated_evaluation_rng
    from models.ctseqtrackv41 import CTSEQTRACKV41

    with checkpoint.open('rb') as stream:
        if hashlib.sha256(stream.read()).hexdigest() != reference_sha:
            raise ValueError(f'expected the frozen Support-Center round2 E{args.epoch} checkpoint')
        stream.seek(0)
        saved = torch.load(stream, map_location='cpu', weights_only=False)
    source_cfg = saved['hyper_parameters']['config']
    runtime = saved['ct_v41_runtime']
    settings = dict(source_cfg, test=True, checkpoint=str(checkpoint), eval_checkpoint_epoch=args.epoch,
        eval_split='test', log_dir=None, path=args.path or source_cfg['path'], devices=args.devices,
        v41_foreground_containment=args.v41_foreground_containment, v41_k0_odometry=args.v41_k0_odometry,
        v41_oxts_path=args.v41_oxts_path)
    if frames is not None:
        settings['diagnostics_level'] = 'full'
    cfg = normalize_config(settings)
    apply_device_selection(cfg)
    configure_numerics(cfg)
    attention = validate_fa_runtime()
    host = CTSEQTRACKV41(cfg)
    host.load_state_dict(saved['state_dict'], strict=True)
    del saved
    host.eval().cuda()
    loader = host.test_dataloader()
    if loader.dataset.source.input_metadata_sha256 != runtime['dataset_identity']['input_metadata']['content_sha256']:
        raise ValueError('KITTI input metadata differs from the frozen run')
    if cfg.v41_k0_odometry and loader.dataset.source.odometry.identity((19, 20)) != TEST_OXTS:
        raise ValueError('KITTI Test OXTS differs from the frozen replay')
    switches = []

    def check_row(row):
        if row['initialization']:
            return
        track = f"{int(row['scene_id']):04d}/{int(row['track_id'])}"
        key = track, int(row['raw_frame_id'])
        if row['k0_odometry']['switched']:
            switches.append(key)
        if frames is not None:
            compare_k0_frame(row, frames.pop(key))

    with torch.no_grad(), recipe_scope(cfg), isolated_evaluation_rng(cfg, 'test', loader, host):
        host._evaluation_start('test')
        if cfg.v41_k0_odometry:
            host.evaluation._row_sink = check_row
        for rows in loader:
            host._evaluation_step(rows)
        result = host.evaluation.summary()
    over10 = result['diagnostics']['over10m_frames']
    expected_s, expected_p, expected_over10 = REFERENCE[arm]
    print(json.dumps(dict(checkpoint_sha256=reference_sha, training_source=runtime['source']['sha256'],
        evaluation_source=source_identity()['sha256'], gpu=attention['device_name'],
        v41_k0_odometry=cfg.v41_k0_odometry, switches=switches,
        v41_foreground_containment=cfg.v41_foreground_containment, predictions=result['prediction_frames'],
        success=result['success'], precision=result['precision'], over10m=over10), indent=2))
    if (result['prediction_frames'] != 6304 or result['initialization_frames'] != 120 or over10 != expected_over10
            or not math.isclose(result['success'], expected_s, rel_tol=0., abs_tol=1.e-5)
            or not math.isclose(result['precision'], expected_p, rel_tol=0., abs_tol=1.e-5)):
        raise RuntimeError('native Test replay differs from the frozen A40 reference')
    if frames or (cfg.v41_k0_odometry and sorted(switches) != [('0019/63', i) for i in range(554, 558)]):
        raise RuntimeError('K0 Test coverage or switches differ from the frozen A40 reference')


if __name__ == '__main__':
    main()
