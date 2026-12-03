"""在各权重自身的原生前态重放提交门和第四槽竞争。所有 GT 读取均用于事后归因。"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NS = (1, 2, 3, 4, 6)
TS = (.3, .4, .5, .6, .7)
EPS = 1e-6  # 实际 S/P 网格步长为 .025，合并浮点求和的同分
CANDIDATE_ARMS = ('native', 'rival', 'b3', 'gain_m025', 'gain_p025')


def write_csv(path, rows, zipped=False):
    open_file = gzip.open if zipped else open
    with open_file(path, 'wt', newline='', encoding='utf8') as handle:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        out = csv.DictWriter(handle, keys)
        out.writeheader()
        out.writerows(rows)


def stats(rows):
    n = len(rows)
    if not n:
        return dict(frames=0)
    scores=np.asarray([x['score'] for x in rows])
    return dict(frames=n, median_T=float(np.median(scores)), p10_T=float(np.quantile(scores,.1)),
                p90_T=float(np.quantile(scores,.9)), geo_good=sum(x['good'] for x in rows), geo_bad=sum(not x['good'] for x in rows),
                id_majority_other=sum(x['count']>0 and x['own']*2<x['count'] for x in rows),
                id_empty=sum(x['count']==0 for x in rows),
                any_neighbour=sum((x['neighbor'] or 0)>0 for x in rows) if rows[0]['neighbor'] is not None else None,
                annotated_neighbor_points=sum(x['neighbor'] for x in rows) if rows[0]['neighbor'] is not None else None,
                own_points=sum(x['own'] for x in rows), all_points=sum(x['count'] for x in rows),
                other_background_points=sum(x['count']-x['own']-x['neighbor'] for x in rows) if rows[0]['neighbor'] is not None else None,
                compat_wrong=sum(not x['good'] or x['count']<3 or x['own']*2<x['count'] for x in rows),
                mean_iou=sum(x['exact'] for x in rows)/n, mean_distance=sum(x['dist'] for x in rows)/n,
                distinct_tracks=len({x['track'] for x in rows}))


def quality_at(g):
    return (g['success']+g['precision'])/2


def support_bin(n):
    if n<5:
        return str(n)
    return '5-9' if n<10 else '10+'


def sign_class(true_gain, choose):
    if abs(true_gain)<EPS:
        return 'taken_tie' if choose else 'blocked_tie'
    if true_gain>0:
        return 'taken_better' if choose else 'missed_better'
    return 'taken_worse' if choose else 'blocked_worse'


def describe_select(row, c, i, real):
    g = c['geometry'][i]
    rec = next((v for v in c['measurement_trust_records'] if v['index']==i), None)
    support = rec['support'] if real else {}
    aug = row.get('audit', {})
    neighbor = (aug['shadow'][str(i)][1][2] if real else 0) if aug else None
    return dict(count=support.get('count',0), own=support.get('target_count',0), neighbor=neighbor,
                score=rec['trusted_score'] if real else 0., exact=g['exact_iou'], good=g['exact_iou']>=.5,
                dist=row['distance'])


def metric_delta(geometry, idx, base):
    return tuple(geometry[idx][name]-geometry[base][name] for name in ['success','precision'])


def candidate_counter(counter, delta, switch):
    s,p=delta
    counter['frames']+=1
    counter['selected_differs']+=switch
    counter['true_u_better']+=(s+p)/2>EPS
    counter['true_u_harmed']+=(s+p)/2<-EPS
    counter['true_u_tie']+=abs(s+p)/2<=EPS
    counter['sum_S']+=s
    counter['sum_P']+=p


def k0_for(slot, c, cold, xy):
    prop=1 if c['valid'][1] else 2
    if not cold or slot not in (0,3) or not c['measurement_candidate'][slot] or not c['valid'][prop]:
        return slot,False
    count=next(t['support']['count'] for t in c['measurement_trust_records'] if t['index']==slot)
    if count!=0:
        return slot,False
    boxes=np.asarray(c['boxes_anchor_relative'])
    switch=np.linalg.norm(boxes[prop,:2]-xy)<np.linalg.norm(boxes[slot,:2]-xy)
    return (prop if switch else slot), True


def analyze(label, origin, k0, out, archived_neighbors=None):
    selected_rows=[]
    csvrows=[]
    stage=Counter()
    choices={arm:Counter() for arm in CANDIDATE_ARMS}
    pre_choices={arm:Counter() for arm in CANDIDATE_ARMS}
    gate=defaultdict(Counter)
    bins=defaultdict(Counter)
    history={}
    last_target={}
    velocity={}
    keys=set()
    with gzip.open(origin,'rt',encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line)
            tr=f"{int(row['scene_id']):04d}/{int(row['track_id'])}"
            scan=row['raw_frame_id']
            if row['initialization']:
                assert tr not in history
                history[tr]=(scan, False)
                velocity[tr]=np.zeros(3)
                stage['initialization']+=1
                continue
            key=(tr,scan)
            assert key not in keys
            keys.add(key)
            c=row['diagnostic_candidates']
            assert c['names']==['q0','prior','trusted_propagation','local_vote']
            g=c['geometry']
            rawgood=any(c['raw_valid'][i] and g[i]['exact_iou']>=.5 for i in range(4))
            validgood=any(c['valid'][i] and g[i]['exact_iou']>=.5 for i in range(4))
            k=row['selected_index']
            write=row['trusted_write']
            measured=c['selected_is_measurement']
            r=describe_select(row,c,k,measured)
            if archived_neighbors is not None:
                r['neighbor']=archived_neighbors[f'{tr}/{scan}'][int(k==3)] if measured else 0
            assert write==(measured and r['count']>=3 and r['score']>=.5)==c['trusted_eligible']
            assert r['own']<=r['count']
            if r['neighbor'] is not None:
                assert r['neighbor']+r['own']<=r['count']
            riv=c['rival_index']
            valid=c['valid']
            gain=c['local_predicted_gain']
            slots=dict(native=3 if valid[3] and gain>0. else riv, rival=riv,
                       b3=max((i for i in range(4) if valid[i]), key=lambda i:c['utility'][i]),
                       gain_m025=3 if valid[3] and gain>-.025 else riv,
                       gain_p025=3 if valid[3] and gain>.025 else riv)
            assert slots['native']==row['k0_odometry']['native']
            prevscan, written=history[tr]
            cold=k0['first_counts'][tr]<3 and not written
            xy=None
            if cold:
                scene=tr.split('/')[0]
                prev=np.asarray(k0['poses'][f'{scene}/{prevscan}'])
                pose=np.asarray(k0['poses'][f'{scene}/{scan}'])
                anchor=np.asarray(row['diagnostic_anchor_box_world'][:3])
                xy=np.linalg.solve(pose,prev@np.r_[anchor,1.])[:2]-anchor[:2]
            post={m:k0_for(v,c,cold,xy) for m,v in slots.items()}
            assert post['native']==(k,row['k0_odometry']['opportunity']), (label,key,post['native'],row['k0_odometry'])
            history[tr]=(scan,written or write)
            for m,(idx,opp) in post.items():
                candidate_counter(choices[m],metric_delta(g,idx,k),idx!=k)
                candidate_counter(pre_choices[m],metric_delta(g,slots[m],slots['native']),slots[m]!=slots['native'])
                choices[m]['k0_opportunities']+=opp
                choices[m]['k0_switches']+=slots[m]!=idx
                choices[m]['good_promotions']+=not r['good'] and g[idx]['exact_iou']>=.5
                choices[m]['good_demotions']+=r['good'] and g[idx]['exact_iou']<.5
            stage['predictions']+=1
            stage['no_raw_good']+=not rawgood
            stage['raw_good_all_invalid']+=rawgood and not validgood
            stage['valid_good_lost']+=validgood and not r['good']
            stage['bad_output_unwritten']+=not r['good'] and not write
            stage['bad_output_written']+=not r['good'] and write
            stage['writes_bad_id']+=write and r['own']*2<r['count']
            stage['writes_bad_geo_or_bad_id']+=write and (not r['good'] or r['own']*2<r['count'])
            stage['writes']+=write
            stage['measurements']+=measured
            stage['bad_unwritten_propagation']+=not r['good'] and not measured
            stage['good_hidden_by_relative_gate']+=valid[3] and g[3]['exact_iou']>=.5 and g[riv]['exact_iou']<.5 and slots['native']!=3
            stage['bad_admitted_over_good_rival']+=valid[3] and g[3]['exact_iou']<.5 and g[riv]['exact_iou']>=.5 and slots['native']==3
            kind='no_vote'
            if valid[3]:
                ds,dp=metric_delta(g,3,riv)
                u=(ds+dp)/2
                assert abs(u-c['local_true_gain'])<1e-10
                kind=sign_class(u,slots['native']==3)
                sub=gate[kind]
                candidate_counter(sub,(ds,dp),slots['native']==3)
                local=next(x for x in c['measurement_trust_records'] if x['index']==3)['support']
                sub['sparse_0to2']+=local['count']<=2
                sub['empty']+=local['count']==0
                sub['own_majority_low_nonempty']+=0<local['count'] and 2*local['target_count']<local['count']
                sub['relative_gain_abs_le_025']+=abs(gain)<=.025
                sub['rival_not_q0']+=riv!=0
                sub['local_good_rival_bad']+=g[3]['exact_iou']>=.5 and g[riv]['exact_iou']<.5
                sub['local_bad_rival_good']+=g[3]['exact_iou']<.5 and g[riv]['exact_iou']>=.5
                gb='lt-.05' if gain<-.05 else '[-.05,-.025)' if gain<-.025 else '[-.025,0]' if gain<=0 else '(0,.025]' if gain<=.025 else '(.025,.05]' if gain<=.05 else 'gt.05'
                candidate_counter(bins[gb],(ds,dp),slots['native']==3)
            else:
                stage['invalid_vote']+=1
            rawcount=row['diagnostic_search_raw_target_count']
            aug=row.get('audit')
            gap=(scan-prevscan)*.1
            if row['trusted_velocity_updated']:
                velocity[tr]=np.asarray(c['boxes_anchor_relative'][k][:3])/gap
            elif write:
                velocity[tr]=np.zeros(3)
            target=np.asarray(row['diagnostic_target_box_world'][:3])
            previous_target=last_target.get(tr,np.asarray(row['diagnostic_anchor_box_world'][:3]))
            target_velocity=(target-previous_target)/gap
            last_target[tr]=target
            if aug:
                assert np.allclose(velocity[tr],aug['velocity'],atol=1.e-7,rtol=0.)
                assert np.allclose(target_velocity,aug['target_velocity_sensor'],atol=.0005,rtol=0.)
                target_velocity=np.asarray(aug['target_velocity_sensor'])
            v_err=float(np.linalg.norm(velocity[tr]-target_velocity))
            follow=dict(center_error=row['distance'], velocity_error=v_err, velocity_valid=row['trusted_velocity_valid'],
                        backup=row['diagnostic_search_backup_active'], over10=row['distance']>10,
                        raw_target=rawcount, main_target=row['diagnostic_search_main_target_count'],
                        sampled_target=row['diagnostic_sampled_target_count'])
            rec=dict(track=tr,scan=scan,frame=row['frame'],real=measured,write=write,**r,**follow)
            selected_rows.append(rec)
            mask=sum(1<<(i*5+j) for i,n in enumerate(NS) for j,t in enumerate(TS)
                     if measured and r['count']>=n and r['score']>=t)
            csvrows.append(dict(track=tr,scan=scan,frame=row['frame'],good_generated=rawgood,
                good_selectable=validgood,rival=riv,gain=gain,native_preK0=slots['native'],
                native_selected=k,k0_switched=k!=slots['native'],k0_cold=cold,local_gain_class=kind,
                selected_exact_iou=r['exact'],support_count=r['count'],own=r['own'],neighbour=r['neighbor'],
                T=r['score'],native_write=write,n_by_T_commit_mask=mask,
                **{m+'_pre':v for m,v in slots.items() if m!='native'},
                **{m+'_post':v[0] for m,v in post.items() if m!='native'}))
    assert stage['initialization']==120 and len(keys)==6304
    future={(x['track'],x['frame']):x for x in selected_rows}
    horizon=[]
    grid=[]
    support=[]
    for n in NS:
        for t in TS:
            changes=defaultdict(list)
            for x in selected_rows:
                writable=x['real'] and x['count']>=n and x['score']>=t
                if writable:
                    changes['all_writes'].append(x)
                if writable and not x['write']:
                    changes['added'].append(x)
                if x['write'] and not writable:
                    changes['removed'].append(x)
            for name in ('all_writes','added','removed'):
                records=changes[name]
                grid.append(dict(checkpoint=label,n=n,t=t,group=name,**stats(records)))
                if name=='all_writes':
                    continue
                for h in (1,3,5):
                    nxt=[future[x['track'],x['frame']+h] for x in records
                         if (x['track'],x['frame']+h) in future and future[x['track'],x['frame']+h]['scan']==x['scan']+h]
                    if not nxt:
                        continue
                    def avg(field):
                        return sum(q[field] for q in nxt)/len(nxt) if nxt[0][field] is not None else None
                    denominator=sum(q['raw_target'] for q in nxt)
                    horizon.append(dict(checkpoint=label,n=n,t=t,group=name,horizon=h,available=len(nxt),
                        mean_native_center_error=avg('center_error'),native_over10=sum(x['over10'] for x in nxt),
                        native_valid_velocity=sum(x['velocity_valid'] for x in nxt),
                        native_mean_velocity_error=avg('velocity_error'),native_backup=sum(x['backup'] for x in nxt),
                        native_main_target_recall=sum(q['main_target'] for q in nxt)/denominator if denominator else None,
                        native_sampled_target_recall=sum(q['sampled_target'] for q in nxt)/denominator if denominator else None))
    strata=defaultdict(list)
    for x in selected_rows:
        if x['real']:
            strata[support_bin(x['count']),x['write']].append(x)
    for (b,wr),xs in sorted(strata.items()):
        support.append(dict(checkpoint=label,unique_n=b,written=wr,**stats(xs)))
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/f'{label}.decisions.csv.gz',csvrows,True)
    for name,rows in [('grid',grid),('native_future',horizon),('support',support)]:
        write_csv(out/f'{label}.{name}.csv',rows)
    total=stage['predictions']+stage['initialization']
    for groups in (choices,pre_choices):
        for v in groups.values():
            v['delta_S_pp']=100*v['sum_S']/total
            v['delta_P_pp']=100*v['sum_P']/total
    obj=dict(checkpoint=label,source_file=origin.name,frame_sha256=hashlib.sha256(origin.read_bytes()).hexdigest(),
             stages=stage,rank_post_k0=choices,rank_pre_k0=pre_choices,gate=gate,gain_bins=bins)
    (out/f'{label}.summary.json').write_text(json.dumps(obj,indent=2),encoding='utf8')
    return obj


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE.parent/'results')
    p.add_argument('--output',type=Path,default=HERE/'out')
    p.add_argument('--k0',type=Path,default=HERE/'k0_inputs.json.gz')
    p.add_argument('--extra',type=Path,default=HERE/'k0training_e58.frames.jsonl.gz')
    args=p.parse_args()
    with gzip.open(args.k0,'rt') as f: k0=json.load(f)
    weights=[(f'e{i}',args.data/f'e{i}_native/frames.jsonl.gz') for i in (58,59,60)]
    if args.extra.is_file():
        weights.append(('k0training_e58',args.extra))
    for label,path in weights:
        neighbors=None
        if label=='k0training_e58':
            with gzip.open(HERE/'k0training_e58.other.json.gz','rt') as f:
                neighbors=json.load(f)
        result=analyze(label,path,k0,args.output,neighbors)
        print(label,result['stages'],result['rank_post_k0']['b3'],flush=True)
