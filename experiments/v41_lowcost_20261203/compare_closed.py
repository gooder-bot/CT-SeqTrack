"""离线闭环追踪比对，以 (scene/track, raw_frame_id) 对齐，输出未舍入分数。"""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path


# tools/v41_equivalence_probe.py 的容差，离线分析不依赖 torch。
RTOL, ATOL = 1e-4, 1e-5
FLOATS = {'accepted','trusted','velocity','success','precision','distance','iou',
          'diagnostic_accepted_box_world','diagnostic_search_main_box_world',
          'diagnostic_search_backup_box_world','diagnostic_current_support'}
RECURSIVE = ('selected','local_wins','template','k0_switch','support_ids','supported','eligible',
             'accepted','trusted','velocity','velocity_valid','velocity_updated','search_reason','propagations',
             'untrusted_count','crop_ids','diagnostic_search_main_box_world','diagnostic_search_backup_active')
IDENTITY = {'scan','track','step'}
# 既有 pulse_receipt.json 中事先登记的正常对照与困难病例窗口，含两端。
WINDOWS = {'cold':{'0019/63':(1,7),'0019/42':(1,7)},
           'sparse':{'0020/106':(1,7),'0020/115':(1,7)},
           'fast':{'0020/63':(1,7),'0020/78':(1,7)},
           'long_miss':{'0020/123':(50,59),'0020/126':(60,69)}}


def read(arm):
    index = {}
    with gzip.open(arm/'traces.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            key = row['track'], row['scan']
            if key in index:
                raise ValueError(f'duplicate physical frame {key} in {arm}')
            index[key] = row
    score = json.loads((arm/'score.json').read_text())
    if len(index) != score['prediction_frames']:
        raise ValueError(f'prediction count mismatch in {arm}')
    return index,score


def marker(row):
    return {k:row[k] for k in ('track','step','scan')}


def compare_fields(keys, left, right):
    summary = {}
    for key in keys:
        a,b = left[key],right[key]
        if a['step'] != b['step'] or a.keys() != b.keys():
            raise ValueError(f'incompatible steps or fields for {key}')
        for f in a.keys()-IDENTITY:
            stat = summary.setdefault(f,dict(changed_frames=0,outside_frames=0,first_exact=None,
                                           first_outside=None,max_abs=0 if f in FLOATS else None))
            av,bv = a[f],b[f]
            changed = av != bv
            outside = changed
            if f in FLOATS:
                lhs = av if isinstance(av,list) else [av]
                rhs = bv if isinstance(bv,list) else [bv]
                if len(lhs) != len(rhs) or not all(math.isfinite(x) for x in lhs+rhs):
                    raise ValueError((key,f,'shape or finiteness'))
                errors = [abs(x-y) for x,y in zip(lhs,rhs)]
                stat['max_abs'] = max(stat['max_abs'], max(errors, default=0))
                outside = any(d > ATOL + RTOL*abs(x) for d,x in zip(errors,lhs))
            if changed:
                stat['changed_frames'] += 1
                if stat['first_exact'] is None:
                    stat['first_exact'] = marker(a)
            if outside:
                stat['outside_frames'] += 1
                if stat['first_outside'] is None:
                    stat['first_outside'] = marker(a)
    return summary


def scores(keys, left, right, init):
    result = {}
    for field in ('success','precision'):
        a,b = [(init + math.fsum(rows[k][field] for k in keys)) * 100 / (init+len(keys))
               for rows in (left,right)]
        result[field] = dict(original=a,candidate=b,delta=b-a)
    return result


def context(keys, left, right, at):
    if at is None:
        return None
    i = keys.index((at['track'],at['scan']))
    frames = []
    for k in keys[max(0,i-1):i+2]:
        a,b = left[k],right[k]
        fields = [f for f in RECURSIVE if a[f] != b[f]]
        frames.append(dict(**marker(a), different=fields, selected=[a['selected'],b['selected']],
            trusted_write=[a['supported'],b['supported']], support_n=[len(a['support_ids']),len(b['support_ids'])],
            velocity_updated=[a['velocity_updated'],b['velocity_updated']], search=[a['search_reason'],b['search_reason']],
            crop_ids_changed=a['crop_ids']!=b['crop_ids'],
            accepted_center_delta_m=math.dist(a['diagnostic_accepted_box_world'][:3],b['diagnostic_accepted_box_world'][:3]),
            trusted_center_delta_m=math.dist(a['trusted'][:3],b['trusted'][:3]),
            velocity_delta_m_s=math.dist(a['velocity'],b['velocity']),
            search_main_center_delta_m=math.dist(a['diagnostic_search_main_box_world'][:3],
                                                b['diagnostic_search_main_box_world'][:3])))
    return frames


def track_initializations(left,total,ledger):
    tracks = {t for t,_ in left}
    if len(tracks) == total:
        return tracks
    if ledger is None:
        folder = Path('/home/lishengjie/study/lcyu/CT-SeqTrack/artifacts/ct_checks/'
                      'v41_query_profile_20261203_1437/infer/round2_C_p1_q32/session/frame_streams/test')
        files = list(folder.glob('*/epoch=058.jsonl'))
        if len(files) != 1:
            raise ValueError('use --initialization-ledger to identify tracks without predicted frames')
        ledger = files[0]
    init,frames = set(), set()
    with ledger.open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            t = f"{int(row['scene_id']):04d}/{int(row['track_id'])}"
            if row['initialization']:
                if t in init or (row['success'],row['precision']) != (1.,1.):
                    raise ValueError('invalid ledger initialization')
                init.add(t)
            else:
                frames.add((t,row['raw_frame_id']))
    if frames != left.keys() or len(init) != total or not tracks <= init:
        raise ValueError('ledger and comparison physical frame coverage differ')
    return init


def audit_dirs(original,candidate,ledger=None):
    left,ls = read(original)
    right,rs = read(candidate)
    if left.keys() != right.keys() or ls['initialization_frames'] != rs['initialization_frames']:
        raise ValueError('coverage differs across arms')
    by_track = defaultdict(list)
    for key in left:
        by_track[key[0]].append(key)
    init = ls['initialization_frames']
    init_tracks = track_initializations(left,init,ledger)
    tracks = {t:dict(predictions=0,scores=scores([],left,right,1),fields={},events={})
              for t in init_tracks - by_track.keys()}
    for t,keys in by_track.items():
        keys.sort(key=lambda k:left[k]['step'])
        if [left[k]['step'] for k in keys] != list(range(1,1+len(keys))):
            raise ValueError(f'discontinuous track {t}')
        fields = compare_fields(keys,left,right)
        events = {f:context(keys,left,right,fields[f]['first_exact'])
                  for f in ('selected','support_ids','supported','crop_ids','search_reason')}
        tracks[t] = dict(predictions=len(keys),scores=scores(keys,left,right,1),fields=fields,events=events)
    keys = list(left)
    reconstructed = scores(keys,left,right,init)
    for name in ('success','precision'):
        for arm,val in (('original',ls[name]),('candidate',rs[name])):
            if abs(val-reconstructed[name][arm]) > 2e-10:
                raise ValueError('recomputed S/P disagree with native scores')
    def group(ts, window=None):
        select = [k for k in keys if k[0] in ts and (not window or
                  window[k[0]][0]<=left[k]['step']<=window[k[0]][1])]
        n_init = 0 if window else len(init_tracks & ts)
        return dict(predictions=len(select),initializations=n_init,scores=scores(select,left,right,n_init),
            changed={f:sum(left[k][f]!=right[k][f] for k in select)
                     for f in ('selected','supported','support_ids','search_reason','crop_ids')})
    panel = set().union(*WINDOWS.values())
    groups = {'panel_eight':group(panel & init_tracks)} if panel & init_tracks else {}
    if init_tracks-panel:
        groups['outside_panel'] = group(init_tracks-panel)
    for scene in {t.split('/')[0] for t in init_tracks}:
        groups['scene_'+scene] = group({t for t in init_tracks if t.startswith(scene+'/')})
    for label,windows in WINDOWS.items():
        members = set(windows)&init_tracks
        if members:
            groups[label+'_tracks'] = group(members)
            groups[label+'_registered_window_only'] = group(members,windows)
    return dict(reference=str(original),candidate=str(candidate),metric='percent including initialization at 100',
                original_score=ls,candidate_score=rs,native_delta={f:rs[f]-ls[f] for f in ('success','precision')},
                reconstructed_scores=reconstructed,initializations_without_prediction=sorted(init_tracks-by_track.keys()),
                first_event_order='reference native batch/row order; per track ascending step',
                atol=ATOL,rtol=RTOL,fields=compare_fields(keys,left,right),tracks=tracks,groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--initialization-ledger',type=Path,help='native Test jsonl, including singleton tracks')
    args = parser.parse_args()
    data = audit_dirs(args.original,args.candidate,args.initialization_ledger)
    with args.out.open('x',encoding='utf8') as file:
        json.dump(data,file,ensure_ascii=False,indent=2,allow_nan=False,sort_keys=True)
    print(json.dumps({k:data[k] for k in ('original_score','candidate_score','native_delta')}))


if __name__ == '__main__':
    main()
