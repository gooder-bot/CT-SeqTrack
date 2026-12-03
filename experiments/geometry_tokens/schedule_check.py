"""从完整 Test 取出相同八轨，与单独排程对齐，测量长轨分叉。"""
import argparse
import csv
from pathlib import Path


def records(path):
    with path.open(newline='') as f:
        return {(r['track'], int(r['step']), int(r['scan'])): r for r in csv.DictReader(f)}


def scores(rows, initials):
    return {key: (sum(float(r[key]) for r in rows)+100*initials)/(len(rows)+initials)
            for key in ('success','precision')}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    results=[]
    for full_path in sorted((args.root/'eval/full').glob('*/closed_frames.csv')):
        arm=full_path.parent.name
        panel_path=args.root/'eval'/('800' if arm!='A0' else '')/arm/'closed_frames.csv'
        if not panel_path.is_file():
            continue
        panel, full = records(panel_path), records(full_path)
        if len(panel)!=833 or len(full)!=6304 or not panel.keys() <= full.keys():
            raise ValueError('unaligned Test keys')
        tracks = {k[0] for k in panel}
        for track in sorted(tracks) + ['all_eight']:
            keys=[k for k in panel if k[0]==track or track=='all_eight']
            firsts=len(tracks) if track=='all_eight' else 1
            row=dict(arm=arm,track=track,predictions=len(keys))
            for name,source in [('eight',panel),('official',full)]:
                sample=[source[k] for k in keys]
                row.update({name+'_'+k:v for k,v in scores(sample,firsts).items()})
                row[name+'_mean_center_m']=sum(float(r['final_error_m']) for r in sample)/len(sample)
            results.append(row)
    with args.out.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__=='__main__':
    main()
