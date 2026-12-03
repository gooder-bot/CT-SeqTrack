"""从两臂完整记录按物理帧配对。每个权重只比自己的原生调度。"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


def average(values):
    values = [x for x in values if x is not None]
    return fmean(values) if values else None


def compact(source, fg):
    key = f"{source['scene_id']}/{source['track_id']}"
    rec = dict(track=key, scan=source['raw_frame_id'], frame=source['frame'],
               init=source['initialization'], s=source['success'], p=source['precision'])
    if rec['init']:
        return rec
    cand, audit = source['diagnostic_candidates'], source['audit']
    winner = source['selected_index']
    use = audit['shadow'].get(str(winner))
    n, own, other = use[fg] if use else (0, 0, 0)
    if n != source['geometric_fg_count']:
        raise ValueError((key,rec['scan'],n,source['geometric_fg_count']))
    exact_iou = cand['selected_geometry']['exact_iou']
    good = exact_iou >= .5
    gen = any(valid and g['exact_iou'] >= .5 for g, valid in zip(cand['geometry'],cand['raw_valid']))
    allowed = any(valid and g['exact_iou'] >= .5 for g, valid in zip(cand['geometry'],cand['valid']))
    write = source['trusted_write']
    identity_bad = n == 0 or 2*own < n
    vel_valid = source['trusted_velocity_valid']
    vel = math.dist(audit['velocity'],audit['target_velocity_sensor']) if vel_valid else None
    raw = source['diagnostic_search_raw_target_count']
    rec.update(good=good, gen=gen, allowed=allowed, write=write, strong=source['strong'],
               slot=winner, trust=source['trusted_score'], n=n, own=own, other=other,
               geom_bad_write=write and not good, identity_bad_write=write and identity_bad,
               wrong=write and (not good or n<3 or identity_bad),
               mixed_neighbor=write and other>0, pure_non_target=write and own==0,
               majority_neighbor=write and other>n/2, sparse_write=write and n<3,
               pos=source['distance'], drift=source['distance']>2, severe=source['distance']>10,
               velocity_valid=vel_valid, vel_err=vel, velocity_update=source['trusted_velocity_updated'],
               prev_write=source['diagnostic_previous_measurement_eligible'],
               main_cov=source['diagnostic_search_main_target_count']/raw if raw else None,
               union_cov=source['diagnostic_search_union_target_count']/raw if raw else None,
               raw_target=raw, sampled=source['diagnostic_sampled_target_count'],
               backup=source['diagnostic_search_backup_active'],
               sample_backup=source['diagnostic_search_sampled_backup'], switched=source['k0_odometry']['switched'],
               rival=cand['rival_index'],gain=cand['local_predicted_gain'],pre_k0=source['k0_odometry']['native'],
               published=tuple(source['diagnostic_accepted_box_world']),
               trusted_pos=tuple(audit['trusted_box']),velocity=tuple(audit['velocity']),
               ready=bool(audit['features'][16]) if cand['valid'][3] else None,
               roi_reason=source['search_reason'],
               pool=audit['point_ids_sha256'],
               geom_hash=hashlib.sha256(str(cand['boxes_anchor_relative']).encode()).hexdigest(),
               spt_hash=hashlib.sha256(str(audit['spt']).encode()).hexdigest(),
               support_hash=hashlib.sha256(str([v['support']['raw_ids'] for v in cand['measurement_trust_records']]).encode()).hexdigest(),
               route=source['support_center']['route'], iou=exact_iou,
               nearby_neighbor=any(slot[1][2]>0 for slot in audit['shadow'].values()),
               previous_untrusted=source['consecutive_untrusted_outputs'])
    return rec


def load(run):
    setup=json.loads((run/'setup.json').read_text())
    fg=[.3,.5,.7].index(setup['args']['fg'])
    with gzip.open(run/'frames.jsonl.gz','rt') as f:
        rows=[compact(json.loads(line),fg) for line in f]
    score=json.loads((run/'score.json').read_text())
    for metric,short in [('success','s'),('precision','p')]:
        if abs(100*average(r[short] for r in rows)-score[metric])>1e-5:
            raise ValueError((run,metric,score))
    return rows, score, setup


def episodes(rows, severe_loss=False):
    # severe_loss 由一次 IoU<.1 起算；另一口径由连续三次 IoU<.5 起算。
    # 恢复等待计到首个连续三好扫描中的第一扫；轨尾未恢复右删失。
    result=[]
    bad=good=0
    start=None
    for i,r in enumerate(rows):
        if i and r['scan']!=rows[i-1]['scan']+1:
            bad=good=0
        if severe_loss and start is None and r['iou']<.1:
            start=i
        if not r['good']:
            bad+=1
            good=0
            if not severe_loss and bad==3 and start is None:
                start=i-2
        else:
            good+=1
            bad=0
            if good==3 and start is not None:
                result.append((start,i-2))
                start=None
    if start is not None:
        result.append((start,None))
    return result


def drift_runs(rows):
    lengths=[]
    n=0
    for r in rows:
        if r['drift']:
            n+=1
        else:
            if n>=3:
                lengths.append(n)
            n=0
    if n>=3:
        lengths.append(n)
    return lengths


def track_rows(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['track']].append(r)
    for values in groups.values():
        values.sort(key=lambda x:x['frame'])
        assert [r['frame'] for r in values]==list(range(len(values)))
    return groups


def native_metrics(rows,groups):
    pred=[r for r in rows if not r['init']]
    d={k:sum(r[k] for r in pred) for k in ('write','geom_bad_write','identity_bad_write','wrong',
          'mixed_neighbor','pure_non_target','majority_neighbor','sparse_write','severe','switched','backup')}
    d.update(no_good_generated=sum(not r['gen'] for r in pred),
             good_generated_blocked=sum(r['gen'] and not r['allowed'] for r in pred),
             good_available_bad_selected=sum(r['allowed'] and not r['good'] for r in pred),
             bad_output_no_write=sum(not r['write'] and not r['good'] for r in pred),
             recovery_position_without_velocity=sum(r['write'] and not r['velocity_update'] and r['prev_write']==0 for r in pred),
             write_support=sum(r['n'] for r in pred if r['write']),
             write_own=sum(r['own'] for r in pred if r['write']),
             write_other=sum(r['other'] for r in pred if r['write']),
             write_unattributed=sum(r['n']-r['own']-r['other'] for r in pred if r['write']))
    eps=[]
    severe_eps=[]
    runs=[]
    unresolved=[]
    exit_after_reanchor=Counter()
    for k,track in groups.items():
        series=[r for r in track if not r['init']]
        eps.extend(episodes(series))
        severe_eps.extend(episodes(series,severe_loss=True))
        runs.extend(drift_runs(series))
        for i,r in enumerate(series):
            if r['write'] and not r['velocity_valid'] and r['prev_write']==0:
                exit_after_reanchor['reanchored_without_velocity']+=1
                if i+1==len(series):
                    exit_after_reanchor['tail_censored']+=1
                else:
                    nxt=series[i+1]
                    exit_after_reanchor['next_backup_active' if nxt['backup'] else 'next_main_only']+=1
                    if nxt['raw_target']>0 and nxt['main_cov']==0:
                        exit_after_reanchor['next_main_missed_available_target']+=1
        # template_ready 来自实际有效局部票，缺失表示本扫无可用票。
        seen_first_bridge=False
        for i,r in enumerate(series):
            if r['velocity_update'] and r['prev_write']==1 and not seen_first_bridge:
                seen_first_bridge=True
                if r['n']<3 and r['ready'] is False:
                    future=[x['ready'] for x in series[i+1:] if x['ready'] is not None]
                    unresolved.append(dict(track=k,scan=r['scan'],support=r['n'],future_testable=len(future),
                                           ever_ready=any(future)))
    d.update(drift_episodes=len(runs),drift_episode_frames=sum(runs),longest_drift=max(runs,default=0),
             lost_episodes=len(eps), recovered=sum(stop is not None for _,stop in eps),
             recovery_censored=sum(stop is None for _,stop in eps),
             recovered_mean_frames=average(stop-start for start,stop in eps if stop is not None),
             severe_lost_episodes=len(severe_eps),severe_recovered=sum(end is not None for _,end in severe_eps),
             severe_recovery_censored=sum(end is None for _,end in severe_eps),
             severe_recovered_mean_frames=average(end-start for start,end in severe_eps if end is not None),
             cold_two_point_first_bridge=unresolved,reanchor_exit=exit_after_reanchor)
    return d


def csv_out(path,values):
    if not values:
        return
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def compare(base, alt, name, out):
    a,sa,cfa=base
    b,sb,cfb=alt
    assert cfa['hash']==cfb['hash'] and cfa['config']==cfb['config']
    assert len(a)==len(b)
    ga,gb=track_rows(a),track_rows(b)
    ma,mb=native_metrics(a,ga),native_metrics(b,gb)
    changed=Counter()
    first={}
    tracks=[]
    horizon=[]
    changed_scans=[]
    stage_changes=[]
    timeline=[]
    strata=defaultdict(list)
    for x,y in zip(a,b):
        assert (x['track'],x['scan'],x['init'])==(y['track'],y['scan'],y['init'])
        if x['init']:
            continue
        flags={}
        for field in ('pool','geom_hash','spt_hash','support_hash','rival','gain','pre_k0','switched','slot','published',
                      'strong','write','trusted_pos','velocity','velocity_update','backup','good'):
            flags[field]=x[field]!=y[field]
            if x[field]!=y[field]:
                changed[field]+=1
                if field not in first:
                    first[field]=dict(track=x['track'],scan=x['scan'],frame=x['frame'],same_pool=x['pool']==y['pool'],
                                      same_boxes=x['geom_hash']==y['geom_hash'],native_n=x['n'],arm_n=y['n'],
                                      native_T=x['trust'],arm_T=y['trust'],native_write=x['write'],arm_write=y['write'])
        if any(flags.values()):
            stage_changes.append(dict(track=x['track'],scan=x['scan'],frame=x['frame'],**flags))
    for key in sorted(ga):
        aa,bb=ga[key],gb[key]
        rescue=sum((not x['good']) and y['good'] for x,y in zip(aa[1:],bb[1:]))
        hurt=sum(x['good'] and not y['good'] for x,y in zip(aa[1:],bb[1:]))
        tracks.append(dict(track=key,frames=len(aa),dS=100*average(y['s']-x['s'] for x,y in zip(aa,bb)),
                           dP=100*average(y['p']-x['p'] for x,y in zip(aa,bb)),
                           rescue=rescue,hurt=hurt,baseline_wrong=sum(x['wrong'] for x in aa[1:]),
                           arm_wrong=sum(y['wrong'] for y in bb[1:]),
                           baseline_severe=sum(x['severe'] for x in aa[1:]),arm_severe=sum(y['severe'] for y in bb[1:])))
        for i,(x,y) in enumerate(zip(aa[1:],bb[1:]),1):
            flags={'all':True,'native_good':x['good'],'sampled_target_0':x['sampled']==0,
                   'sampled_target_1_5':1<=x['sampled']<=5,'sampled_target_gt5':x['sampled']>5,
                   'neighbor_in_either_measurement_support_at_05':x['nearby_neighbor'],
                   'native_backup_active':x['backup'],'native_first_write_after_rejection':x['write'] and x['prev_write']==0}
            for category,match in flags.items():
                if match:
                    strata[category].append((x,y))
            if x['write']==y['write']:
                continue
            direction='add' if y['write'] else 'remove'
            rec=dict(track=key,scan=x['scan'],frame=x['frame'],direction=direction,same_pool=x['pool']==y['pool'],
                     same_candidate_boxes=x['geom_hash']==y['geom_hash'])
            for label,r in [('base',x),('arm',y)]:
                rec.update({label+'_'+k:r[k] for k in ('slot','n','own','other','trust','iou','wrong','identity_bad_write')})
            changed_scans.append(rec)
            for h in (1,3,5):
                z=dict(track=key,scan=x['scan'],direction=direction,h=h,censored=i+h>=len(aa))
                for label,rs in [('base',aa),('arm',bb)]:
                    for field in ('pos','vel_err','velocity_valid','main_cov','union_cov','sampled','backup','sample_backup','drift','severe','iou'):
                        z[label+'_'+field]=None if z['censored'] else rs[i+h][field]
                horizon.append(z)
        preds_a,preds_b=aa[1:],bb[1:]
        for rule in ('severe_to_three','three_to_three'):
            for start,stop in episodes(preds_a,severe_loss=rule=='severe_to_three'):
                alt_stop=None
                for j in range(start,len(preds_b)-2):
                    if preds_b[j+2]['scan']==preds_b[j]['scan']+2 and all(r['good'] for r in preds_b[j:j+3]):
                        alt_stop=j
                        break
                timeline.append(dict(rule=rule,track=key,start_scan=preds_a[start]['scan'],native_frames=None if stop is None else stop-start,
                                     arm_frames=None if alt_stop is None else alt_stop-start,tail_available=len(preds_a)-start))
    total=len(a)
    biggest=max(tracks,key=lambda x:abs(x['frames']*(x['dS']+x['dP'])))
    rem={metric:sum(r['frames']*r[metric] for r in tracks if r is not biggest)/(total-biggest['frames']) for metric in ('dS','dP')}
    summary=dict(run=name,base_s=sa['success'],base_p=sa['precision'],arm_s=sb['success'],arm_p=sb['precision'],
                 dS=sb['success']-sa['success'],dP=sb['precision']-sa['precision'],
                 rescue=sum(t['rescue'] for t in tracks),hurt=sum(t['hurt'] for t in tracks),
                 add_write=sum(r['direction']=='add' for r in changed_scans),remove_write=sum(r['direction']=='remove' for r in changed_scans),
                 largest_abs_track=biggest['track'],leave_largest=rem,
                 base=ma,arm=mb,changed=changed,first=first,
                 time={key:[sa[key],sb[key]] for key in ('loop_wall_s','fetch_forward_commit_s')})
    for rule in ('severe_to_three','three_to_three'):
        timeline_rule=[r for r in timeline if r['rule']==rule]
        recovered_pairs=[(r['native_frames'],r['arm_frames']) for r in timeline_rule if r['native_frames'] is not None and r['arm_frames'] is not None]
        summary['paired_recovery_'+rule]=dict(native_episodes=len(timeline_rule),
                 both_recovered=len(recovered_pairs),mean_wait_delta_frames=average(y-x for x,y in recovered_pairs),
                 only_native=sum(r['native_frames'] is not None and r['arm_frames'] is None for r in timeline_rule),
                 only_arm=sum(r['native_frames'] is None and r['arm_frames'] is not None for r in timeline_rule))
    stratified=[]
    for group,pairs in strata.items():
        stratified.append(dict(group=group,n=len(pairs),dS=100*average(y['s']-x['s'] for x,y in pairs),
                          dP=100*average(y['p']-x['p'] for x,y in pairs),
                          rescue=sum(not x['good'] and y['good'] for x,y in pairs),
                          hurt=sum(x['good'] and not y['good'] for x,y in pairs),
                          geometry_write_change=sum(y['geom_bad_write']-x['geom_bad_write'] for x,y in pairs),
                          identity_write_change=sum(y['identity_bad_write']-x['identity_bad_write'] for x,y in pairs)))
    h_summary=[]
    for direct in ('add','remove'):
        for h in (1,3,5):
            subset=[r for r in horizon if r['direction']==direct and r['h']==h]
            z=dict(run=name,direction=direct,h=h,events=len(subset),censored=sum(r['censored'] for r in subset))
            for f in ('pos','vel_err','velocity_valid','main_cov','union_cov','sampled','backup','sample_backup','drift','severe','iou'):
                pairs=[(r['base_'+f],r['arm_'+f]) for r in subset if r['base_'+f] is not None and r['arm_'+f] is not None]
                z[f+'_pairs']=len(pairs)
                z[f+'_base']=average(x for x,y in pairs)
                z[f+'_arm']=average(y for x,y in pairs)
                z[f+'_delta']=average(y-x for x,y in pairs)
            h_summary.append(z)
    csv_out(out/(name+'_tracks.csv'),tracks)
    csv_out(out/(name+'_stage_changes.csv'),stage_changes)
    csv_out(out/(name+'_strata.csv'),stratified)
    csv_out(out/(name+'_recovery.csv'),timeline)
    csv_out(out/(name+'_write_events.csv'),changed_scans)
    csv_out(out/(name+'_horizons.csv'),horizon)
    csv_out(out/(name+'_horizon_summary.csv'),h_summary)
    (out/(name+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('results',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--prefix',choices=['p','e','k'],default='e')
    p.add_argument('--epoch',nargs='+',type=int,default=[58,59,60])
    p.add_argument('--arm',nargs='+',default=['n2','t60','fg70'])
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    for e in opt.epoch:
        base=load(opt.results/f'{opt.prefix}{e}_native')
        for arm in opt.arm:
            name=f'{opt.prefix}{e}_{arm}'
            summary=compare(base,load(opt.results/name),name,opt.out)
            print(name,summary['dS'],summary['dP'],summary['rescue'],summary['hurt'],flush=True)
