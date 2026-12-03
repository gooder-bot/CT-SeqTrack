"""独立进程复跑事先登记顺序中的首个降分反例，核对全部预测记录。"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    h=hashlib.sha256()
    with gzip.open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args=p.parse_args()
    cases=('round2_e59','k0_e52','k0_e58','six_e63')
    failed=[]
    for name in cases:
        result=json.loads((args.root/f'{name}_comparison.json').read_text())
        if min(result['delta'].values())<0:
            failed.append(name)
    receipt=dict(selection_rule='first registered donor with any unrounded full-Test decrease',order=cases,
                 declines=failed,repeat=None)
    if failed:
        case=failed[0]
        src=args.root/f'{case}_folded'
        dst=args.root/f'{case}_folded_confirmation'
        subprocess.run([sys.executable,'-Bu',str(Path(__file__).with_name('evaluate.py')),
                        '--case',case,'--arm','folded','--out',str(dst)],check=True)
        hashes=[digest(path/'frames.jsonl.gz') for path in (src,dst)]
        scores=[json.loads((path/'score.json').read_text()) for path in (src,dst)]
        assert hashes[0]==hashes[1] and scores[0]==scores[1]
        receipt.update(repeat=case, first=scores[0],second=scores[1], first_frames_sha256=hashes[0],
                       repeated_frames_sha256=hashes[1],all_recorded_fields_and_scores_exact=True)
    with (args.root/'confirmation.json').open('x') as f:
        json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))


if __name__=='__main__':
    main()
