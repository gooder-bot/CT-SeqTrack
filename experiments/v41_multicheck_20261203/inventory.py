"""登记预先选定的冻结权重、执行源码、原始训练配置、Test 协议和优化器状态。"""
import argparse
import hashlib
import importlib.metadata as packages
import json
import platform
from pathlib import Path
import subprocess

import torch
from models.ct_v41.provenance import source_identity


RUNS = {
    'round2': '20261128-v41-support-center-kitti-lr1e-4-step20-gamma01-gpu1-round2',
    'k0': '20261130-v41-support-center-6pt-k0-odom-kitti-lr1e-4-step20-gamma01-80ep-gpu1',
    'six': '20261130-v41-support-center-6pt-kitti-lr1e-4-step20-gamma01-80ep-gpu0',
}
# 推理覆盖独立来源和轮次。训练另纳入三个原生学习率阶段。
FOLD = [('round2',58), ('round2',59), ('k0',52), ('k0',58), ('six',63)]
FOREACH = [('round2',58), ('k0',10), ('k0',30), ('k0',52), ('six',63)]
SOURCE = '263f05e72a39b442aaa3ebd6fee809fc17c8e5b3089b2d665fef6c3e58b5024b'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--active', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if source_identity()['sha256'] != SOURCE:
        raise ValueError('wrong execution source')
    checks = args.active / 'artifacts/ct_checks'
    plan = {}
    for run, epoch in sorted(set(FOLD + FOREACH)):
        directory = args.active / 'output' / RUNS[run]
        checkpoint = directory / 'formal_checkpoints' / f'epoch={epoch:03d}.ckpt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        rt = saved['ct_v41_runtime']
        cfg = saved['hyper_parameters']['config']
        group, = saved['optimizer_states'][0]['param_groups']
        historical = json.loads((directory / 'epochs' / f'epoch={epoch:03d}.json').read_text())
        historical = historical['evaluation']['test']
        if not (rt['completed_epoch'] == epoch and rt['epoch_complete'] and rt['auxiliary']['complete']
                and cfg['eval_split'] == 'test' and historical['complete_coverage']
                and historical['prediction_frames'] == 6304 and historical['initialization_frames'] == 120):
            raise ValueError(f'invalid donor {checkpoint}')
        uid = f'{run}_e{epoch:02d}'
        plan[uid] = dict(checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
            epoch=epoch, run=RUNS[run], run_id=rt['run_id'], training_source=rt['source']['sha256'],
            training_cfg=cfg, resolved_yaml_sha256=sha(directory/'resolved_config.yaml'),
            effective_k0=run in ('round2','k0'), effective_containment=True, queries=32,
            fold=(run,epoch) in FOLD, foreach=(run,epoch) in FOREACH,
            donor_state_entries=len(saved['state_dict']), donor_model_params=len(group['params']),
            donor_adam={k:v for k,v in group.items() if k != 'params'},
            donor_scheduler=saved['lr_schedulers'][0], 
            checkpoint_metadata_sha256=rt['dataset_identity']['input_metadata']['content_sha256'])
    package_names = ['pytorch-lightning','flash-attn','triton','numpy']
    info = dict(source=SOURCE, head=subprocess.check_output(['git','-C',str(args.active),'rev-parse','HEAD'],text=True).strip(),
        python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), packages={k:packages.version(k) for k in package_names},
        gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.total',
                                       '--format=csv,noheader'],text=True).splitlines(),
        historical_test_ref=str(checks/'v41_query_profile_20261203_1437'), donors=plan)
    with args.out.open('x') as stream:
        json.dump(info,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
