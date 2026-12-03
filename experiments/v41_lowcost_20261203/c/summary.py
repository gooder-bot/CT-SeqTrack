"""Summarize matched four-track timings without pooling wall time across devices."""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def summarize(root):
    rows = json.loads((root/'timing.json').read_text())['rows']
    fixed = json.loads((root/'fixed.json').read_text())
    arms = ['original','A','C','AC']
    maps = {arm:{(r['rep'],r['track']):r for r in rows if r['arm']==arm} for arm in arms}
    assert all(m.keys()==maps['original'].keys() and len(m)==64 for m in maps.values())
    def arm_stats(values):
        rows = list(values.values())
        return dict(mean_ms=mean(r['ms'] for r in rows), median_ms=median(r['ms'] for r in rows),
                    max_peak_mib=max(r['peak'] for r in rows)/2**20,
                    max_increment_mib=max(r['peak']-r['base_bytes'] for r in rows)/2**20,
                    calls=sum(r['calls'] for r in rows), failed=sum(r['failures'] for r in rows))
    report = {arm:arm_stats(values) for arm,values in maps.items()}
    for arm in arms[1:]:
        for order, relation in [('baseline_before',lambda x,y:x<y),('baseline_after',lambda x,y:x>y)]:
            pairs = [(row,maps[arm][key]) for key,row in maps['original'].items()
                     if relation(row['slot'], maps[arm][key]['slot'])]
            report[arm][order] = dict(n=len(pairs), base_mean_ms=mean(x['ms'] for x,y in pairs),
                                      variant_mean_ms=mean(y['ms'] for x,y in pairs),
                                      delta_median_ms=median(y['ms']-x['ms'] for x,y in pairs),
                                      faster=sum(y['ms']<x['ms'] for x,y in pairs))
        report[arm]['mean_speedup_pct'] = 100*(1-report[arm]['mean_ms']/report['original']['mean_ms'])
    return dict(arms=report,module=fixed['module'], first_calls=fixed['first_calls'],
                fixed={k:dict(calls=v['calls'], changed=sum(t['n_changed'] for t in v['differences'].values()))
                       for k,v in fixed['cases'].items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.root), indent=2))
