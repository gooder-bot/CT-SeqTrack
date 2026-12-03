"""汇总 A 的配对原始计时；差值为同轨同重复的 folded 减 original。"""
import argparse
import json
from pathlib import Path
from statistics import median


def summary(rows, scope, metric):
    pairs = {}
    for row in rows:
        if row['scope'] == scope:
            pairs.setdefault((row['track'], row['rep']), {})[row['arm']] = row
    a = [metric(p['original']) for p in pairs.values()]
    b = [metric(p['folded']) for p in pairs.values()]
    deltas = [y-x for x,y in zip(a,b)]
    by_order = {i: median(d for d,p in zip(deltas,pairs.values()) if p['folded']['order'] == i)
                for i in (0,1)}
    by_track = {t: median(d for d,(track,_) in zip(deltas,pairs) if t == track)
                for t in sorted({k[0] for k in pairs})}
    return dict(n_pairs=len(pairs), original_p50=median(a), folded_p50=median(b),
                original_max=max(a), folded_max=max(b), median_paired_delta=median(deltas),
                folded_lower=sum(x < 0 for x in deltas), median_delta_by_folded_order=by_order,
                median_delta_by_track=by_track)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen',type=Path)
    args = parser.parse_args()
    rows = json.loads((args.screen/'timings.json').read_text())['records']
    result = {'online_ms': summary(rows,'online',lambda r:r['ms']),
              'incremental_peak_mib': summary(rows,'online',lambda r:r['incremental_peak_mib']),
              'pointnets_sum_ms': summary(rows,'modules',lambda r:sum(r['modules_ms'].values()))}
    for name in ('seg_pointnet','mini_pointnet','feature_pointnet'):
        result[name+'_ms'] = summary(rows,'modules',lambda r:r['modules_ms'][name])
    print(json.dumps(result,indent=2))
