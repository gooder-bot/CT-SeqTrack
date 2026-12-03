"""从三个原生 Test 流复现最终支持来源和第四槽收益门的同前态归因。"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parent
TAUS = (0.3, 0.5, 0.7)
# S/P 是离散曲线积分；相消的单精度积分末位不用于判定效用正负。
EPS = 1e-6


def foreground(counter, n, own, neighbour):
    assert 0 <= own + neighbour <= n
    counter.update(frames=1, points=n, own=own, neighbour=neighbour, other=n-own-neighbour,
                   has_support=int(n > 0), n1_2=int(1 <= n <= 2), n3up=int(n >= 3),
                   has_neighbour=int(neighbour > 0), no_own_nonempty=int(n > 0 and own == 0),
                   impure_nonempty=int(n > 0 and 2*own < n))


def score_sign(value):
    if abs(value) <= EPS:
        return 'tie'
    return 'benefit' if value > 0 else 'harm'


def roc_auc(labels, values):
    positive = labels == 1
    n, m = positive.sum(), (~positive).sum()
    if n == 0 or m == 0:
        return None
    return (rankdata(values)[positive].sum() - n*(n+1)/2)/(n*m)


def write_csv(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def process(directory):
    with (directory/'setup.json').open(encoding='utf-8') as f:
        setup = json.load(f)
    assert setup['args']['n'] == 3 and setup['args']['fg'] == setup['args']['t'] == .5
    epoch = setup['args']['epoch']
    counts, threshold_changes, support_bands = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    events = []
    tracks = Counter()
    with gzip.open(directory/'frames.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            name = f"{row['scene_id']}/{row['track_id']}"
            tracks[name] += 1
            if row['initialization']:
                continue
            d, a = row['diagnostic_candidates'], row['audit']
            k = d['selected_index']
            for measurement in d['measurement_trust_records']:
                if not measurement['valid']:
                    continue
                j = measurement['index']
                g = d['geometry'][j]
                geometry = 'good' if g['exact_iou'] >= .5 else 'bad'
                shadow = a['shadow'][str(j)]
                assert shadow[1][:2] == [measurement['support']['count'],measurement['support']['target_count']]
                groups = [d['names'][j]]
                if j == k:
                    groups += ['selected', 'written' if row['trusted_write'] else 'unwritten']
                    n, own, near = shadow[1]
                    band = str(n) if n <= 4 else ('5-9' if n < 10 else '10+')
                    s = support_bands[band, measurement['trusted_score'] >= .5]
                    s.update(frames=1, good=int(geometry == 'good'), pure_majority=int(n>0 and 2*own>=n),
                             no_own_nonempty=int(n>0 and own==0), has_neighbour=int(near>0), points=n,
                             own=own, neighbour=near, other=n-own-near, t_sum=measurement['trusted_score'])
                    native = shadow[1][0] >= 3 and measurement['trusted_score'] >= .5
                    assert native == row['trusted_write']
                    for ii in (0,2):
                        alternate = shadow[ii][0] >= 3 and measurement['trusted_score'] >= .5
                        if native == alternate:
                            continue
                        c = threshold_changes[TAUS[ii], geometry]
                        c.update(frames=1, native_n=shadow[1][0], shadow_n=shadow[ii][0])
                        # 评价被保留/新增的那些测量，统一在足以触发写回的一侧统计身份。
                        n, own, near = shadow[ii] if alternate else shadow[1]
                        c.update(own_majority=int(own*2>=n), neighbour=int(near>0),
                                 zero_own=int(own==0), own=own, points=n,
                                 t=measurement['trusted_score'])
                for group in groups:
                    for tau, (n, own, near) in zip(TAUS, shadow):
                        foreground(counts[group, geometry, tau], n, own, near)
            if not d['valid'][3]:
                continue
            rival = d['rival_index']
            g, h = d['geometry'][3], d['geometry'][rival]
            ds, dp = g['success']-h['success'], g['precision']-h['precision']
            gain = (ds+dp)/2
            assert abs(gain-d['local_true_gain']) < 1e-9
            pred = d['local_predicted_gain']
            use = pred > 0
            assert row['k0_odometry']['native'] == (3 if use else rival)
            ft = dict(zip(setup['features'], a['features'], strict=True))
            n, own, near = a['shadow']['3'][1]
            events.append(dict(epoch=epoch, track=name, frame=row['frame'], raw_frame=row['raw_frame_id'],
                               use=use, result=score_sign(gain), rival=rival, final=k,
                               k0_switch=row['k0_odometry']['switched'], write=row['trusted_write'],
                               rival_iou=h['exact_iou'], vote_iou=g['exact_iou'], ds=ds, dp=dp, gain=gain, pred=pred,
                               b3_diff=(ft['local_s']+ft['local_p']-ft['rival_s']-ft['rival_p'])/2,
                               shape_diff=ft['shape_local']-ft['shape_rival'], local_n=n, own=own,
                               neighbour=near, **ft))
    assert sum(tracks.values()) == 6424 and len(tracks) == 120
    shadow_rows = [dict(epoch=epoch, cohort=grp, geom=geom, tau=tau, **v)
                   for (grp,geom,tau),v in sorted(counts.items())]
    moves = [dict(epoch=epoch, tau=tau, geom=geom, **v) for (tau,geom),v in sorted(threshold_changes.items())]
    bands = [dict(epoch=epoch, n=band, t_pass=tpass, **v) for (band,tpass),v in sorted(support_bands.items())]
    return epoch, events, shadow_rows, moves, tracks, bands


def gate_profiles(epoch, events, tracks):
    profiles, discrimination, examples = [], [], []
    features = ['pred','b3_diff','shape_diff','local_fg_peak','vote_fg_cluster_log',
                'local_t','local_n','separation_m','local_cluster_scatter']
    for cohort in ['all','vs_q0','vs_propagation']:
        rows = [r for r in events if cohort=='all' or ((r['rival']==0) == (cohort=='vs_q0'))]
        for use in (False,True):
            subset = [r for r in rows if r['use']==use]
            for outcome in ('benefit','harm','tie'):
                group = [r for r in subset if r['result']==outcome]
                if not group:
                    continue
                profile = dict(epoch=epoch, cohort=cohort, gate='pass' if use else 'block', result=outcome,
                               frames=len(group), tracklets=len({r['track'] for r in group}),
                               ds_pp=100*sum(r['ds'] for r in group)/6424,
                               dp_pp=100*sum(r['dp'] for r in group)/6424,
                               k0_overrides=sum(r['k0_switch'] for r in group))
                for key in features:
                    profile['median_'+key] = float(np.median([r[key] for r in group]))
                profile['local_nonempty_impure'] = sum(0 < r['local_n'] and r['own']*2 < r['local_n'] for r in group)
                profile['local_has_neighbour'] = sum(r['neighbour']>0 for r in group)
                profile['both_iou_good'] = sum(r['vote_iou']>=.5 and r['rival_iou']>=.5 for r in group)
                profile['both_iou_bad'] = sum(r['vote_iou']<.5 and r['rival_iou']<.5 for r in group)
                profile['vote_only_iou_good'] = sum(r['vote_iou']>=.5 and r['rival_iou']<.5 for r in group)
                profile['rival_only_iou_good'] = sum(r['vote_iou']<.5 and r['rival_iou']>=.5 for r in group)
                profile['abs_gain_005_or_less'] = sum(abs(r['gain'])<=.05+EPS for r in group)
                profiles.append(profile)
                if cohort=='all' and ((use and outcome=='harm') or (not use and outcome=='benefit')):
                    seen = set()
                    for r in sorted(group,key=lambda r:-abs(r['gain'])):
                        if r['track'] in seen:
                            continue
                        examples.append(r)
                        seen.add(r['track'])
                        if len(seen) == 3:
                            break
            decisive = [r for r in subset if r['result']!='tie']
            y = np.asarray([r['result']=='benefit' for r in decisive])
            for key in features:
                value = roc_auc(y, [r[key] for r in decisive])
                discrimination.append(dict(epoch=epoch, cohort=cohort, gate='pass' if use else 'block', feature=key,
                                           benefit=int(y.sum()), harm=len(y)-int(y.sum()), auc=value))
    # 以实际轨迹为重采样单元，保留帧长加权规则。仅衡量原生前态上按门切换与总取 rival 的单帧差。
    track_names = sorted(tracks)
    by_track = defaultdict(lambda: np.zeros(2))
    for r in events:
        if r['use']:
            by_track[r['track']] += (r['ds'],r['dp'])
    sums = np.array([by_track[k] for k in track_names])
    lengths = np.array([tracks[k] for k in track_names])
    idx = np.random.default_rng(20261203).integers(0,len(sums),(5000,len(sums)))
    bs = sums[idx].sum(1)/lengths[idx].sum(1)[:,None]*100
    bounds = np.quantile(bs,[.025,.975],axis=0)
    boot = dict(epoch=epoch, ds=100*sums[:,0].sum()/lengths.sum(), ds_lo=bounds[0,0], ds_hi=bounds[1,0],
                dp=100*sums[:,1].sum()/lengths.sum(), dp_lo=bounds[0,1], dp_hi=bounds[1,1])
    return profiles, discrimination, examples, boot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'evidence')
    p.add_argument('--native',nargs='+',default=['e58_native','e59_native','e60_native'],
                   help='独立的原生流子目录名，每行输出记录运行目录')
    opts = p.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    for name in opts.native:
        epoch, events, fg, crossings, tracks, bands = process(opts.results/name)
        profiles, auc, examples, intervals = gate_profiles(epoch,events,tracks)
        for table, rows in [('shadow',fg),('shadow_crossings',crossings),('selected_support_bands',bands),('gain_profile',profiles),
                           ('gain_auc',auc),('gain_examples',examples),('gain_bootstrap',[intervals])]:
            tables[table].extend(dict(native=name, **r) for r in rows)
    for name, rows in tables.items():
        write_csv(opts.out/f'{name}.csv',rows)


if __name__ == '__main__':
    main()
