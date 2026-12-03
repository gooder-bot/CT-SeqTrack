"""独立装入短窗更新后的参数与拟合门，在 KITTI Car Test 上连续递推。"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import pytorch_lightning as pl
import torch

from experiments.v41_lowcost_20261203.b.adam_window import digest
from experiments.v41_multicheck_20261203.fold.evaluate import collect
from models.ct_v41.attention import EfficientAttention, validate_fa_runtime
from models.ct_v41.config import normalize_config, recipe_scope
from models.ct_v41.entry import configure_numerics, source_identity
from models.ct_v41.epoch_runtime import isolated_evaluation_rng
from models.ctseqtrackv41 import CTSEQTRACKV41
from tools.check_v41_foreground_containment import TEST_OXTS


def write(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def hash_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(2**20), b''):
            h.update(buf)
    return h.hexdigest()


def load(weights):
    trained = torch.load(weights, map_location='cpu', weights_only=False)
    assert trained['completed_updates'] == 50 and trained['arm'] in ('original', 'foreach')
    assert int(trained['eval_epoch']) == int(trained['donor_epoch']) + 1
    assert source_identity()['sha256'] == trained['source_sha256']
    donor_path = Path(trained['donor_checkpoint'])
    assert hash_file(donor_path) == trained['donor_checkpoint_sha256']
    donor = torch.load(donor_path, map_location='cpu', weights_only=False)
    cfg = normalize_config(dict(trained['config'], devices=int(os.environ['CUDA_VISIBLE_DEVICES']),
                                checkpoint=str(weights), log_dir=None, test=True, eval_split='test',
                                eval_checkpoint_epoch=trained['eval_epoch']))
    assert cfg.batch_size == 16 and cfg.seed == 42 and cfg.precision == 32
    assert cfg.v41_support_center and cfg.v41_local_vote and cfg.v41_foreground_containment
    assert not cfg.v41_q0_lateral and not cfg.v41_joint_latency
    configure_numerics(cfg)
    pl.seed_everything(cfg.seed, workers=True)
    host = CTSEQTRACKV41(cfg)
    host.load_state_dict(trained['state_dict'], strict=True)
    loaded = host.state_dict()
    assert digest(loaded) == trained['model_state_digest'] == digest(trained['state_dict'])
    donor_digest = digest(donor['state_dict'])
    assert donor_digest != trained['model_state_digest'], 'expected the post-update model'
    gates = {k:v for k,v in loaded.items() if k.startswith(('tracker.support_center.','tracker.local_gate.'))}
    assert {k for k in gates if k.endswith('fitted')} == {
        'tracker.support_center.active.fitted','tracker.support_center.pending.fitted','tracker.local_gate.fitted'}
    bn = {k:v for k,v in loaded.items() if k.endswith(('running_mean','running_var','num_batches_tracked'))}
    receipt = {k:trained[k] for k in ('arm','source_sha256','donor_checkpoint_sha256','donor_epoch',
                                       'eval_epoch','completed_updates','model_state_digest')}
    receipt.update(weights=str(weights), export_file_sha256=hash_file(weights), donor_model_digest=donor_digest,
        config=dict(cfg), physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'], fa=validate_fa_runtime(),
        state_dict_entries=len(loaded), gate_digest=digest(gates), gate_fitted={
            k:bool(v.item()) for k,v in gates.items() if k.endswith('fitted')}, bn_digest=digest(bn))
    host.eval().cuda()
    loader = host.test_dataloader()
    meta = loader.dataset.source.input_metadata_sha256
    assert meta == donor['ct_v41_runtime']['dataset_identity']['input_metadata']['content_sha256']
    receipt['test_input_sha256'] = meta
    if cfg.v41_k0_odometry:
        assert loader.dataset.source.odometry.identity((19,20)) == TEST_OXTS
    return host, loader, receipt


def run(weights, out):
    out.mkdir(parents=True, exist_ok=False)
    host, loader, info = load(weights)
    traces = {}
    stream_digest = hashlib.sha256()
    seen = set()
    with gzip.open(out/'frames.jsonl.gz', 'wb', compresslevel=1) as file:
        def emit(row):
            key = (str(row['scene_id']),int(row['track_id']),int(row['raw_frame_id']))
            assert key not in seen and key[0] in ('0019','0020')
            seen.add(key)
            result = {k:row[k] for k in ('scene_id','track_id','raw_frame_id','frame','initialization',
                                          'success','precision','iou','distance')}
            if not row['initialization']:
                result.update(traces.pop(key))
                assert result['selected'] == row['selected_index']
                result['k0'] = row.get('k0_odometry')
            line = (json.dumps(result, sort_keys=True, allow_nan=False)+'\n').encode()
            file.write(line)
            stream_digest.update(line)
        host._write_evaluation_row = emit
        with torch.no_grad(), recipe_scope(host.config), isolated_evaluation_rng(host.config,'test',loader,host):
            host._evaluation_start('test')
            # 与折叠对照共用写入后探针，并沿用所属轮次的 compact/full 计分模式。
            collect(host.evaluation_builder, traces)
            for batch in loader:
                host._evaluation_step(batch)
            score = host.evaluation.summary()
    assert not traces and (len(seen),score['prediction_frames'],score['initialization_frames']) == (6424,6304,120)
    for key in ('success','precision','frames','prediction_frames','initialization_frames','tracklets'):
        info[key] = score[key]
    info['over10m_frames'] = score['diagnostics']['over10m_frames']
    info['frame_bytes_sha256'] = stream_digest.hexdigest()
    info['fa2_kernel_calls'] = sum(m.kernel_calls for m in host.modules() if isinstance(m,EfficientAttention))
    assert info['fa2_kernel_calls'] > 0
    write(out/'result.json',info)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    run(a.weights.resolve(), a.out.resolve())
