"""核对实验源码、服务器运行环境、冻结 E58 与既有完整 Test 的逐帧分数。"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

from models.ct_v41.provenance import source_identity
from tools.check_v41_foreground_containment import E58, RUN, compare_k0_frame
from utils.tracking_metrics import metric_contributions


def checksum(path):
    digest = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit(repo, archive):
    files = list((archive / 'session/frame_streams/test').glob('*/epoch=058.jsonl'))
    if len(files) != 1:
        raise ValueError(f'expected one Test frame stream in {archive}')
    cfgfile = archive / 'settings.json'
    cfg = json.loads(cfgfile.read_text())
    summary = json.loads((archive / 'results.json').read_text())
    receipt = json.loads((archive / 'receipt.json').read_text())
    head = subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()
    source = source_identity()['sha256']
    if head != '7e4c514e6830d8903d19d262540c3da648d9822e' or source != '263f05e72a39b442aaa3ebd6fee809fc17c8e5b3089b2d665fef6c3e58b5024b':
        raise ValueError('source identity mismatch')
    checkpoint = repo / 'output' / RUN / 'formal_checkpoints/epoch=058.ckpt'
    if checksum(checkpoint) != E58 or receipt['sha256'] != E58 or Path(cfg['checkpoint']) != checkpoint:
        raise ValueError('wrong donor')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    runtime = saved['ct_v41_runtime']
    expected = dict(batch_size=16, workers=4, eval_split='test', eval_checkpoint_epoch=58,
                    v41_foreground_containment=True, v41_k0_odometry=True, v41_local_vote=True,
                    v41_support_center=True, v41_attention_backend='fa2_varlen', precision=32)
    if receipt['query'] != 32 or any(cfg[k] != v for k, v in expected.items()):
        raise ValueError('protocol mismatch')
    banks = {}
    for k, reference in [('v41_history_bank','history_bank_sha256'), ('v41_local_prefix_bank','local_prefix_sha256'),
                         ('v41_q0_replay_manifest','q0_replay_manifest_sha256')]:
        banks[k] = checksum(Path(cfg[k]))
        if banks[k] != runtime[reference]:
            raise ValueError(k + ' differs from training archive')
    k0_reference = Path(cfg['v41_oxts_path']).parent / 'ego_e58.csv'
    with k0_reference.open(newline='') as csv_file:
        ordered = list(csv.DictReader(csv_file))
    counts = Counter()
    ious, distances, scores = [], [], []
    seen = set()
    with files[0].open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['scene_id'], row['track_id'], row['raw_frame_id'])
            if key in seen or key[0] not in ('0019', '0020'):
                raise ValueError(f'duplicate or out-of-split frame {key}')
            seen.add(key)
            counts['initialization' if row['initialization'] else 'predictions'] += 1
            ious.append(row['iou'])
            distances.append(row['distance'])
            scores.append((row['success'], row['precision']))
            if not row['initialization']:
                ref = ordered[counts['predictions'] - 1]
                if ref['track'] != f'{key[0]}/{key[1]}' or int(ref['scan']) != key[2]:
                    raise ValueError(f'schedule mismatch at {key}')
                compare_k0_frame(row, ref)
                counts['over10m'] += row['distance'] > 10
    success, precision = metric_contributions(ious, distances)
    if list(zip(success, precision)) != scores:
        raise ValueError('per-frame AUC differs')
    metrics = dict(success=100 * sum(success)/len(success), precision=100 * sum(precision)/len(precision))
    if (any(metrics[k] != summary[k] for k in metrics) or len(ordered) != 6304 or
            counts != dict(initialization=120, predictions=6304, over10m=25)):
        raise ValueError('archived score or coverage mismatch')
    donor_manifest = json.loads((checkpoint.parents[1] / 'run_manifest.json').read_text())
    return dict(git_head=head, source_sha256=source, checkpoint=str(checkpoint), checkpoint_sha256=E58,
        donor_source_sha256=runtime['source']['sha256'], donor_git=donor_manifest['git_head'],
        actual_archived_eval_config=cfg, eval_config_file=str(cfgfile), eval_config_sha256=checksum(cfgfile),
        oxts_sha256=checksum(Path(cfg['v41_oxts_path'])), input_archive_sha256=banks,
        k0_reference_sha256=checksum(k0_reference), input_metadata=runtime['dataset_identity']['input_metadata']['content_sha256'],
        interpreter=sys.executable, python=platform.python_version(), torch=torch.__version__, torch_cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), packages={k:importlib.metadata.version(k) for k in
            ('flash-attn','triton','pytorch-lightning','numpy')}, 
        gpus=subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version,memory.total',
                                      '--format=csv,noheader'], text=True).splitlines(),
        reused_test_dir=str(archive), frames_sha256=checksum(files[0]), query=receipt['query'],
        archived_numerics=receipt['flags'], archived_attention=receipt['fa2'], **counts, **metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True, help='包含正式权重及原始归档的主仓')
    parser.add_argument('--archive', type=Path, required=True, help='同机 round2_C_p1_q32 的目录')
    args = parser.parse_args()
    print(json.dumps(audit(args.repo.resolve(), args.archive.resolve()), indent=2))
