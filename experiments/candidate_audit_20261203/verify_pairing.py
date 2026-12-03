"""同排程归档逐帧核对，保留每一处原字段的精确差异。"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ARCHIVE = Path('/home/lishengjie/study/lcyu/CT-SeqTrack/artifacts/ct_checks/v41_query_profile_20261203_1437/infer')


def read(p):
    op = gzip.open if p.suffix == '.gz' else open
    with op(p,'rt') as f:
        return [json.loads(line) for line in f]


def compare(run, reference):
    left, right = read(reference),read(run/'frames.jsonl.gz')
    key = ('scene_id','track_id','raw_frame_id','initialization')
    identity = lambda rows:[tuple(r[k] for k in key) for r in rows]
    if identity(left) != identity(right) or len(left) != 6424 or len(set(identity(left))) != 6424:
        raise ValueError('different scheduling or incomplete coverage')
    diffs = Counter()
    first = {}
    checked = Counter()
    for a,b in zip(left,right):
        for k,value in a.items():
            checked[k] += 1
            if k not in b or b[k] != value:
                diffs[k] += 1
                first.setdefault(k, tuple(a[j] for j in key))
    return dict(reference=str(reference),reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                checked=dict(checked),differences=dict(diffs),first_difference=first,
                score=json.loads((run/'score.json').read_text()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('results',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args = p.parse_args()
    pairs = {58:'round2_C_p1_q32',59:'round2_e59_full_q32'}
    report = {e:compare(args.results/f'e{e}_native',next((ARCHIVE/name/'session/frame_streams/test').glob('*/*.jsonl')))
              for e,name in pairs.items() if (args.results/f'e{e}_native/score.json').exists()}
    with args.out.open('x') as f:
        json.dump(report,f,indent=2)
    print({e:r['differences'] for e,r in report.items()})

