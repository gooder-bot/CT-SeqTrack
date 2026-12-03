"""逐行独立核验物理支持、门限、收益、K0、写回与原始 S/P。"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def validate(path):
    cfg = json.loads((path/'setup.json').read_text())
    args = cfg['args']
    n,t,fg = args['n'],args['t'],args['fg']
    shadow_index = (.3,.5,.7).index(fg)
    score = json.loads((path/'score.json').read_text())
    seen, upper, lower = set(),1.,0.
    count = pred = 0
    s = p = 0.
    with gzip.open(path/'frames.jsonl.gz','rt') as f:
        for line in f:
            row = json.loads(line)
            key = (row['scene_id'],row['track_id'],row['raw_frame_id'])
            assert key not in seen and key[0] in ('0019','0020')
            seen.add(key)
            count += 1
            s += row['success']
            p += row['precision']
            if row['initialization']:
                continue
            pred += 1
            d = row['diagnostic_candidates']
            a = row['audit']
            k = row['selected_index']
            r = d['rival_index']
            assert k == d['selected_index'] and d['valid'][k]
            assert r == max((v for v in range(3) if d['valid'][v]),key=d['utility'].__getitem__)
            native = 3 if d['valid'][3] and d['local_predicted_gain'] > args['gain'] else r
            # 全部正式对照均保留训练的第四槽收益门。
            assert args['rank'] == 'ridge'
            k0 = row['k0_odometry']
            assert k0['native'] == native
            assert k == (k0['alternative'] if k0['switched'] else native)
            measurements = {v['index']:v for v in d['measurement_trust_records']}
            for j,v in measurements.items():
                ids = v['support']['raw_ids']
                total, own, other = a['shadow'][str(j)][shadow_index]
                assert len(set(ids)) == len(ids) == total == v['support']['count']
                assert own == v['support']['target_count'] and 0 <= own + other <= total
            strong = k in measurements and measurements[k]['valid'] and measurements[k]['support']['count'] >= n
            assert row['strong'] == strong
            trust = row['trusted_score']
            assert row['trusted_write'] == row['trusted_position_updated'] == (strong and trust >= t)
            if strong:
                if row['trusted_write']:
                    upper = min(upper,trust)
                else:
                    lower = max(lower,trust)
    assert pred == score['prediction_frames'] and count - pred == score['initialization_frames']
    assert abs(100*s/count-score['success']) < 1e-10 and abs(100*p/count-score['precision']) < 1e-10
    return dict(rows=count, predictions=pred, sha256=hashlib.sha256((path/'frames.jsonl.gz').read_bytes()).hexdigest(),
        lower_rejected=lower, upper_admitted=upper, **score)


if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('root',type=Path)
    q.add_argument('--out',type=Path,required=True)
    args=q.parse_args()
    report={p.parent.name:validate(p.parent) for p in sorted(args.root.glob('*/score.json'))}
    with args.out.open('x') as f:
        json.dump(report,f,indent=2)

