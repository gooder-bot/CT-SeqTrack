"""用已核对的 E58 权重检查本版原生推理与冻结 KITTI Test 回放。"""
import argparse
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
# success, precision, selected boxes with center error > 10 m
REFERENCE = {False: (70.5884185146, 83.3888541216, 244), True: (72.4579702033, 85.7043896051, 141)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'output'/RUN/'formal_checkpoints'/'epoch=058.ckpt')
    parser.add_argument('--path', help='KITTI tracking training root')
    parser.add_argument('--devices', type=int, help='physical GPU ID')
    parser.add_argument('--v41_foreground_containment', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    import torch
    from models.ct_v41.attention import validate_fa_runtime
    from models.ct_v41.config import normalize_config, recipe_scope
    from models.ct_v41.entry import apply_device_selection, configure_numerics, source_identity
    from models.ct_v41.epoch_runtime import isolated_evaluation_rng
    from models.ctseqtrackv41 import CTSEQTRACKV41

    with args.checkpoint.open('rb') as stream:
        if hashlib.sha256(stream.read()).hexdigest() != E58:
            raise ValueError('expected the frozen Support-Center round2 E58 checkpoint')
        stream.seek(0)
        saved = torch.load(stream, map_location='cpu', weights_only=False)
    source_cfg = saved['hyper_parameters']['config']
    runtime = saved['ct_v41_runtime']
    cfg = normalize_config(dict(source_cfg, test=True, checkpoint=str(args.checkpoint), eval_checkpoint_epoch=58,
        eval_split='test', log_dir=None, path=args.path or source_cfg['path'], devices=args.devices,
        v41_foreground_containment=args.v41_foreground_containment))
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
    with torch.no_grad(), recipe_scope(cfg), isolated_evaluation_rng(cfg, 'test', loader, host):
        host._evaluation_start('test')
        for rows in loader:
            host._evaluation_step(rows)
        result = host.evaluation.summary()
    over10 = result['diagnostics']['over10m_frames']
    expected_s, expected_p, expected_over10 = REFERENCE[cfg.v41_foreground_containment]
    print(json.dumps(dict(checkpoint_sha256=E58, training_source=runtime['source']['sha256'],
        evaluation_source=source_identity()['sha256'], gpu=attention['device_name'],
        v41_foreground_containment=cfg.v41_foreground_containment, predictions=result['prediction_frames'],
        success=result['success'], precision=result['precision'], over10m=over10), indent=2))
    if (result['prediction_frames'] != 6304 or result['initialization_frames'] != 120 or over10 != expected_over10
            or not math.isclose(result['success'], expected_s, rel_tol=0., abs_tol=1.e-5)
            or not math.isclose(result['precision'], expected_p, rel_tol=0., abs_tol=1.e-5)):
        raise RuntimeError('native Test replay differs from the frozen A40 reference')


if __name__ == '__main__':
    main()
