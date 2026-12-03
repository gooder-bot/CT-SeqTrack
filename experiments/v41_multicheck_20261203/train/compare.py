"""独立比对训练窗的所有步与最终可评估状态。"""
import argparse
import json
from pathlib import Path

import torch

from window import DONORS, digest


def compare_donor(root, donor):
    a,b=(root/donor/arm for arm in ('original','foreach'))
    left,right=[json.loads((p/'measurement.json').read_text()) for p in (a,b)]
    fields=['donor','donor_epoch','donor_checkpoint_sha256','source_sha256','completed_updates','eval_epoch',
            'initial','parameter_group','scheduler','sampler_start','auxiliary_start','input_hash',
            'resume_rng_after_loader_setup','counts','actual_lr','global_step']
    if any(left[k]!=right[k] for k in fields):
        raise ValueError(f'{donor} has unequal initial conditions or workloads')
    changes={}
    n=left['completed_updates']
    rows=[[json.loads(line) for line in (p/'steps.jsonl').read_text().splitlines()] for p in (a,b)]
    if [r['step'] for r in rows[0]]!=list(range(1,n+1)) or [r['step'] for r in rows[1]]!=list(range(1,n+1)):
        raise ValueError('missing training steps')
    seen=set()
    endpoints={'main':0,'aux':0}
    for u,v in zip(*rows):
        if u['endpoints']!=v['endpoints'] or set(u['groups'])!=set(v['groups']):
            raise ValueError(f"{donor} unmatched work at update {u['step']}")
        for role,items in u['endpoints'].items():
            endpoints[role]+=len(items)
        for key in u['groups']:
            seen.add(key)
            if u['groups'][key]!=v['groups'][key]:
                changes.setdefault(key,[]).append(u['step'])
        if u['end_rng']!=v['end_rng']:
            changes.setdefault('end_rng',[]).append(u['step'])
    for k in ('parameters','all_buffers','adam/exp_avg','adam/exp_avg_sq','adam/step','combined_loss','gradients'):
        assert k in seen
    for role in ('main','aux'):
        for field in ('selected','candidates','trusted_write','inputs','support_mask','state_velocity'):
            assert role+'/'+field in seen
    checkpoints=[torch.load(p/'updated.pt',map_location='cpu',weights_only=False) for p in (a,b)]
    sl,sr=(c['state_dict'] for c in checkpoints)
    assert set(sl)==set(sr)
    mismatches={}
    for k in sl:
        x,y=sl[k],sr[k]
        if x.dtype!=y.dtype or x.shape!=y.shape:
            raise ValueError('state layout changed: '+k)
        cnt=(x!=y).sum().item()
        if cnt:
            mismatches[k]={'num_different':int(cnt),'max_abs':float((x.double()-y.double()).abs().max())}
    assert digest(sl)==left['model_state_digest'] and digest(sr)==right['model_state_digest']
    assert left['model_changed_from_donor'] and right['model_changed_from_donor']
    return dict(donor=donor,epoch=left['donor_epoch'],updates=n,global_step=left['global_step'],
        donor_sha256=left['donor_checkpoint_sha256'],source_sha256=left['source_sha256'],
        foreground_containment=left['config']['v41_foreground_containment'],k0=left['config']['v41_k0_odometry'],
        native_loader=left['native'],lr=left['actual_lr'],dispatch=[left['dispatch'],right['dispatch']],
        counts=left['counts'],endpoints=endpoints,model_state_sha256=[left['model_state_digest'],right['model_state_digest']],
        exported_unchanged_from_donor=False,initial_state_sha256=left['initial']['model'],state_keys=len(sl),
        parameter_tensors=left['param_keys'],buffer_tensors=len(sl)-left['param_keys'],mismatched_final_state=mismatches,
        mismatched_step_groups=changes,checked_step_groups=sorted(seen),
        train_losses_original=[r['loss'] for r in rows[0]],train_losses_foreach=[r['loss'] for r in rows[1]],
        exports=[str(p/'updated.pt') for p in (a,b)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--donor',choices=tuple(DONORS))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    selected=[args.donor] if args.donor else DONORS
    result={k:compare_donor(args.root.resolve(),k) for k in selected}
    with args.out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
