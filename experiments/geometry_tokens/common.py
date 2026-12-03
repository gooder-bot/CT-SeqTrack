"""E58 编码消融的唯一权重与数据入口。"""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

import numpy as np
import torch

from models.ct_v41.config import normalize_config
from models.ct_v41.entry import configure_numerics, source_identity
from models.ctseqtrackv41 import CTSEQTRACKV41
from tools.check_v41_foreground_containment import E58, RUN


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / 'output' / RUN / 'formal_checkpoints/epoch=058.ckpt'
OXTS = ROOT / 'artifacts/ct_checks/20261130_k_mechanism_F9fu4zas/run2/data_tracking_oxts.zip'
HEAD = '7e4c514e6830d8903d19d262540c3da648d9822e'
SOURCE = '263f05e72a39b442aaa3ebd6fee809fc17c8e5b3089b2d665fef6c3e58b5024b'


class ShortHost(CTSEQTRACKV41):
    """使用既有训练事务的 E59 数据顺序；实验日志由步数账本负责。"""
    @property
    def current_epoch(self):
        return 58

    def log(self, *args, **kwargs):
        pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=str, allow_nan=False)


def gpu_status():
    commands = ['--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total',
                '--query-compute-apps=gpu_uuid,pid,process_name,used_memory']
    return [subprocess.check_output(['nvidia-smi', query, '--format=csv'], text=True).splitlines()
            for query in commands]


def load_host(arm, weights=None, seed=42, batch_size=16, workers=0, training=False, lr=1e-5):
    if arm not in ('A0','A1','A2','A3','A4'):
        raise ValueError('arm must be A0–A4')
    if sha(CHECKPOINT) != E58 or source_identity()['sha256'] != SOURCE:
        raise ValueError('E58 weight/source identity mismatch')
    git = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    if subprocess.run(['git','merge-base','--is-ancestor',HEAD,git], cwd=ROOT).returncode:
        raise ValueError('checkout lacks the E58 diagnostic base commit')
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    cfg = normalize_config(dict(saved['hyper_parameters']['config'], checkpoint=str(CHECKPOINT),
        test=not training, eval_split='test', eval_checkpoint_epoch=None if training else 58,
        log_dir=None, devices=None, v41_foreground_containment=True, v41_k0_odometry=True,
        v41_oxts_path=str(OXTS), seed=seed, batch_size=batch_size, workers=workers, lr=lr,
        diagnostics_level='summary' if training else 'full', full_diagnostic_epochs=[]))
    configure_numerics(cfg)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    host = (ShortHost if training else CTSEQTRACKV41)(cfg)
    host.load_state_dict(saved['state_dict'], strict=True)
    if arm in ('A2','A3','A4'):
        from .model_variant import install
        install(host.tracker, arm)
    step = 0
    if weights is not None:
        previous = torch.load(weights, map_location='cpu', weights_only=False)
        if previous['arm'] != arm or previous['checkpoint_sha256'] != E58:
            raise ValueError('short-training weights belong to another arm or donor')
        host.load_state_dict(previous['state_dict'], strict=True)
        step = previous['step']
    if arm == 'A0':
        host.requires_grad_(False)
    meta = dict(base_git=HEAD, checkout_git=git, source_sha256=SOURCE, donor_training_source=saved['ct_v41_runtime']['source'],
        checkpoint=str(CHECKPOINT), checkpoint_sha256=E58, donor_epoch=58, arm=arm, step=step,
        weights=str(weights) if weights else None, weights_sha256=sha(weights) if weights else None,
        training_seed=(previous['seed'] if weights else seed), seed=seed, config=dict(cfg),
        num_parameters=sum(p.numel() for p in host.parameters()),
        parameter_count=sum(p.numel() for p in host.parameters()),
        gpu=torch.cuda.get_device_name(), physical_gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
        oxts_sha256=sha(OXTS), input_metadata=saved['ct_v41_runtime']['dataset_identity']['input_metadata'],
        scripts={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    return host.cuda().train(training), meta
