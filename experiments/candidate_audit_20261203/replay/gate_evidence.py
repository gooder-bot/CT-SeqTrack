"""第四槽误杀与误放的事后描述，只使用已有冻结模型产生的特征。"""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from replay import EPS, HERE, sign_class, write_csv


def summarize(path, tag):
    groups=defaultdict(list)
    with gzip.open(path,'rt') as f:
        for line in f:
            row=json.loads(line)
            if row['initialization']:
                continue
            c=row['diagnostic_candidates']
            if not c['valid'][3]:
                continue
            q=c['rival_index']
            g=c['geometry']
            ds=g[3]['success']-g[q]['success']
            dp=g[3]['precision']-g[q]['precision']
            u=(ds+dp)/2
            s=next(x['support'] for x in c['measurement_trust_records'] if x['index']==3)
            delta=np.subtract(c['boxes_anchor_relative'][3][:3],c['boxes_anchor_relative'][q][:3])
            vals=dict(gain=c['local_predicted_gain'],u=u,delta_s=ds,delta_p=dp,displacement=float(np.linalg.norm(delta)),
                      local_support=s['count'],local_own_fraction=s['target_purity'])
            if 'audit' in row:
                v=row['audit']['features']
                vals.update(local_fg_peak=v[9],cluster_count=round(np.expm1(v[10])),
                            cluster_foreground_share=round(np.expm1(v[11]))/max(round(np.expm1(v[10])),1),
                            shape_difference=v[14]-v[15],template_ready=v[16],scatter=v[17])
            groups[sign_class(u,c['local_predicted_gain']>0)].append(vals)
    out=[]
    for group,rows in sorted(groups.items()):
        entry=dict(checkpoint=tag,group=group,frames=len(rows),
                   near_0p1m=sum(x['displacement']<=.1 for x in rows),
                   absolute_utility_ge_0p1=sum(abs(x['u'])>=.1-EPS for x in rows),
                   own_majority_low_with_support=sum(x['local_support'] and x['local_own_fraction']<.5 for x in rows),
                   no_support=sum(x['local_support']==0 for x in rows))
        for k in rows[0]:
            a=np.array([x[k] for x in rows])
            for p in (10,50,90):
                entry[f'{k}_p{p}']=float(np.percentile(a,p))
        if 'template_ready' in rows[0]:
            ready=[x for x in rows if x['template_ready']]
            entry['template_ready_frames']=len(ready)
            entry['local_shape_ahead_when_ready']=sum(x['shape_difference']>0 for x in ready)
        out.append(entry)
    return out


if __name__=='__main__':
    weights=[(f'e{i}', HERE.parent/'results'/f'e{i}_native/frames.jsonl.gz') for i in (58,59,60)]
    weights.append(('k0training_e58', HERE/'k0training_e58.frames.jsonl.gz'))
    write_csv(HERE/'out'/'gate_evidence.csv', [r for tag,f in weights for r in summarize(f,tag)])
