"""将逐帧分析产物汇成按 checkpoint 配对的闭环表和原生机制表。"""
import csv
from collections import Counter
import gzip
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent
RUNS=('e58','e59','e60','k58')
ARMS=('n2','t60','fg70')


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def csv_rows(p):
    with p.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))


def save_table(name, rows):
    with (ROOT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    native=[]
    closed=[]
    for donor in RUNS:
        results=ROOT/'results'
        base=results/(donor+'_native')
        cfg=load(base/'setup.json')
        checks=load(ROOT/'validated.json')[base.name]
        aggregate=Counter()
        with gzip.open(base/'frames.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line)
                if r['initialization']:
                    continue
                if r['support_center']['route']=='sparse_consensus':
                    aggregate['sparse_route']+=1
                    if r['selected_index']!=3:
                        aggregate['vote_lost_but_q0_blended']+=1
                    if r['selected_index']==0:
                        aggregate['blended_q0_selected']+=1
                if r['strong'] and not r['trusted_write']:
                    aggregate['strong_no_trust']+=1
        native.append(dict(donor=donor,hash=cfg['hash'],donor_git=cfg['donor_run_git'],
            S=checks['success'],P=checks['precision'],upper=checks['upper_admitted'],lower=checks['lower_rejected'],
            gate_intercept=cfg['gate']['mean_y'],**aggregate))
        for arm in ARMS:
            label=donor+'_'+arm
            q=load(ROOT/'closed'/(label+'.json'))
            tracks=csv_rows(ROOT/'closed'/(label+'_tracks.csv'))
            largest=max(tracks,key=lambda tr:(float(tr['dS'])+float(tr['dP']))*int(tr['frames']))
            num=sum(int(tr['frames']) for tr in tracks)
            assert num==6424
            def leave(metric):
                return sum(int(tr['frames'])*float(tr[metric]) for tr in tracks if tr is not largest)/(num-int(largest['frames']))
            a,b=q['arm'],q['base']
            sa=load(results/label/'score.json')
            sb=load(base/'score.json')
            closed.append(dict(donor=donor,policy=arm,S=q['arm_s'],P=q['arm_p'],dS=q['dS'],dP=q['dP'],
                rescued=q['rescue'],hurt=q['hurt'],geom_bad_write=a['geom_bad_write'],id_bad_write=a['identity_bad_write'],
                compat_wrong=a['wrong'],d_wrong=a['wrong']-b['wrong'],d_wrong_geom=a['geom_bad_write']-b['geom_bad_write'],
                d_wrong_id=a['identity_bad_write']-b['identity_bad_write'],d_over10=a['severe']-b['severe'],
                d_drift_frames=a['drift_episode_frames']-b['drift_episode_frames'],
                base_recovered=b['severe_recovered'],base_lost=b['severe_lost_episodes'],
                recovered=a['severe_recovered'],lost=a['severe_lost_episodes'],
                largest_abs=q['largest_abs_track'],leave_abs_dS=q['leave_largest']['dS'],leave_abs_dP=q['leave_largest']['dP'],
                largest_positive=largest['track'],leave_positive_dS=leave('dS'),leave_positive_dP=leave('dP'),
                native_wall_s=sb['loop_wall_s'],wall_s=sa['loop_wall_s'],
                native_fetch_forward_commit_s=sb['fetch_forward_commit_s'],fetch_forward_commit_s=sa['fetch_forward_commit_s']))
    save_table('native_summary.csv',native)
    save_table('closed_summary.csv',closed)


if __name__=='__main__':
    main()

