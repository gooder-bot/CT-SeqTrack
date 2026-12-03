"""汇总五个预定 donor 的独立双跑完整回执。"""
import argparse
import json
from pathlib import Path

from .compare import pair


DONORS = ('round2_e58','k0_e10','k0_e30','k0_e52','six_e63')


def summarize(root):
    summary = []
    for donor in DONORS:
        folder = root/donor
        record = json.loads((folder/'pair.json').read_text())
        if record != pair(folder/'original',folder/'foreach'):
            raise ValueError(f'{donor}: frame files and paired receipt differ')
        summary.append(dict(donor=donor, updates=record['completed_updates'],
            original=record['score_original'], foreach=record['score_foreach'],
            delta_pp=record['delta_pp'], initializations=record['initialization_frames'],
            predictions=record['prediction_frames'], independent_runs=len(record['independently_scored']),
            identical_model=record['all_updated_state_equal'], identical_bn=record['bn_state_equal'],
            identical_gates=record['gate_state_equal'], identical_frame_bytes=(
                record['frame_bytes_sha256'][0]==record['frame_bytes_sha256'][1]),
            changed_fields=record['changed_fields'],first_difference=record['first_difference']))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scores', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    with args.out.open('x') as stream:
        json.dump(summarize(args.scores), stream, allow_nan=False, ensure_ascii=False, indent=2)
