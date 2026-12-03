"""固定 E59 首步真实梯度，重放 E58 的一阶/二阶矩及优化器计数器。"""
import argparse
import hashlib
from pathlib import Path
import torch

from adam_window import E58, RUN, flags, select_backend, write
from train_audit import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--source-assets',type=Path,default=Path.home()/'study/lcyu/CT-SeqTrack')
    args = parser.parse_args()
    ck = args.source_assets/'output'/RUN/'formal_checkpoints/epoch=058.ckpt'
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == E58
    saved = torch.load(ck,map_location='cpu',weights_only=False)
    ref = torch.load(args.results/'audit-original/step-01.pt',map_location='cpu',weights_only=False)['fields']
    original = saved['optimizer_states'][0]
    group, = original['param_groups']
    names = list(ref['parameters'])
    assert len(names) == len(group['params']) and names == list(ref['gradients'])
    report = {}
    for mode in ('original','foreach','fused'):
        params = {k:torch.nn.Parameter(saved['state_dict'][k].cuda().clone()) for k in names}
        opt = torch.optim.Adam(params.values(), **{k:v for k,v in group.items()
            if k not in ('params','initial_lr','foreach','fused')}, **flags(mode))
        opt.load_state_dict(original)
        select_backend(opt,mode)
        for k,p in params.items():
            g = ref['gradients'][k]
            p.grad = g.cuda() if g is not None else None
        opt.step()
        groups = {'parameters':params}
        for key in ('exp_avg','exp_avg_sq','step'):
            groups['adam/'+key] = {k:opt.state[p][key] for k,p in params.items() if p in opt.state}
        summaries = {}
        for label, values in groups.items():
            assert values.keys() == ref[label].keys()
            stats = dict(leaves=len(values),different_leaves=0,elements=0,outside=0,max_abs=0.,first=None)
            for k,v in values.items():
                delta = compare(v.detach().cpu(),ref[label][k])
                if delta is not None:
                    stats['different_leaves'] += 1
                    stats['elements'] += delta['n']
                    stats['outside'] += delta['outside']
                    stats['max_abs'] = max(stats['max_abs'],delta.get('max_abs',0.))
                    if stats['first'] is None:
                        stats['first'] = dict(field=k,**delta)
            summaries[label] = stats
        if mode == 'original':
            assert all(not v['different_leaves'] for v in summaries.values())
        report[mode] = summaries
    write(args.results/'fixed_update.json',dict(reference='E59 original, first real step',
          gradient_parameters=sum(g is not None for g in ref['gradients'].values()),results=report))


if __name__ == '__main__':
    main()
