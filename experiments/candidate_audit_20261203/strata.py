"""按同权重原生帧固定分组，避免用策略改变后的点数重新划分难度。"""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def read(folder):
    setup=json.loads((folder/'setup.json').read_text())
    with gzip.open(folder/'frames.jsonl.gz','rt') as f:
        rows=[]
        for line in f:
            r=json.loads(line)
            if r['initialization']:
                continue
            count=r['diagnostic_sampled_target_count']
            competitor=any(v[1][2]>0 for v in r['audit']['shadow'].values())
            groups=['all']
            if count<=5:
                groups.append('sparse_0_5')
            if competitor:
                groups.append('neighbor_in_measurement_support')
            if r['diagnostic_previous_measurement_eligible']==0:
                groups.append('after_untrusted')
            if r['trusted_write'] and not r['trusted_velocity_updated'] and r['diagnostic_previous_measurement_eligible']==0:
                groups.append('reanchoring')
            if count>=6 and not competitor and r['diagnostic_previous_measurement_eligible']==1:
                groups.append('normal_supported_history')
            rows.append(((r['scene_id'],r['track_id'],r['raw_frame_id']),groups,r['success'],r['precision'],
                       r['diagnostic_candidates']['selected_geometry']['exact_iou']>=.5))
    return setup,rows


def groups(root):
    for path in sorted(root.glob('*_native')):
        if path.name.startswith('p'):
            continue
        donor=path.name.split('_')[0]
        cfg,baseline=read(path)
        for arm in ('n2','t60','fg70'):
            alt=root/f'{donor}_{arm}'
            if not (alt/'score.json').exists():
                continue
            policy,rows=read(alt)
            assert cfg['hash']==policy['hash'] and len(baseline)==len(rows)==6304
            totals=defaultdict(Counter)
            for (a,labels,s,p,g),(b,_,u,v,h) in zip(baseline,rows):
                assert a==b
                for label in labels:
                    z=totals[label]
                    z.update(n=1,ds=u-s,dp=v-p, rescue=int(h and not g),hurt=int(g and not h))
            for label,z in totals.items():
                yield dict(run=alt.name,stratum=label,n=z['n'],DeltaS=100*z['ds']/z['n'],
                           DeltaP=100*z['dp']/z['n'],rescue=z['rescue'],hurt=z['hurt'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    with args.out.open('x',newline='') as f:
        records=iter(groups(args.root))
        first=next(records)
        w=csv.DictWriter(f,fieldnames=list(first))
        w.writeheader()
        w.writerow(first)
        w.writerows(records)

