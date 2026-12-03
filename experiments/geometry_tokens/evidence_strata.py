"""固定 A0 点池的目标覆盖与密度分层。每个分母和标签来自逐帧 CSV。"""
import argparse
import csv
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    annotate = {(r['track'], r['step']): r for r in read(args.root/'audit/coverage/frames.csv')}
    lines = []
    for arm in ('A0','A1','A2','A3','A4'):
        folder = args.root/'audit/denseA0' if arm == 'A0' else args.root/'eval/800'/arm
        rows = read(folder/'paired_frames.csv')
        assert len(rows) == 833
        sets = {
            'all':rows,
            '1_to_3_own':[r for r in rows if 1 <= int(r['target_points']) <= 3],
            '4_to_31_own':[r for r in rows if 4 <= int(r['target_points']) <= 31],
            '32_or_more_own':[r for r in rows if int(r['target_points']) >= 32],
            'over_128_valid_points':[r for r in rows if int(r['current_points']) > 128],
            'own_and_neighbor':[r for r in rows if int(r['target_points']) and
                int(annotate[r['track'],r['step']]['other_car_points']) > 0]
        }
        for stratum, items in sets.items():
            visible = [r for r in items if int(r['target_points'])]
            n = sum(int(r['target_points']) for r in visible)
            top4 = [int(r['target_top4_mass'])/int(r['target_points']) for r in visible]
            if not visible:
                continue
            row = dict(arm=arm, stratum=stratum, frames=len(items), visible=len(visible), target_points=n,
                bad_supply=sum(int(r['bad_supply']) for r in visible),
                median_target_tokens=median(int(r['target_tokens']) for r in visible),
                median_top4_fraction=median(top4), top4_at_least_half_frames=sum(v>=.5 for v in top4))
            for field in ('target_fg','target_pool_winners','target_reader','target_fg_reader'):
                row[field+'_fraction'] = sum(int(r[field]) for r in visible)/n
            for name in ('coarse','raw_q0','best','final'):
                for metric in ('error_m','iou'):
                    row[f'visible_mean_{name}_{metric}'] = mean(float(r[f'{name}_{metric}']) for r in visible)
            lines.append(row)
    with args.out.open('x', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=lines[0])
        writer.writeheader()
        writer.writerows(lines)


if __name__ == '__main__':
    main()
