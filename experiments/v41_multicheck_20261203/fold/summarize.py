"""复核全部原生 Test 记录并按物理轨迹及预定分组比较折叠结果。"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

from experiments.v41_lowcost_20261203.compare_closed import WINDOWS, compare_fields


def read(path):
    rows = {}
    with gzip.open(path/'frames.jsonl.gz', 'rt') as f:
        for line in f:
            r=json.loads(line)
            k=(r['track'],r['scan'])
            if k in rows:
                raise ValueError(f'duplicate physical frame {k}')
            rows[k]=r
    assert len(rows)==6424 and sum(r['init'] for r in rows.values())==120
    return rows


def metric(rows):
    return {k:100*sum(r[k] for r in rows)/len(rows) for k in ('success','precision')}


def check_archive(arc, left):
    f, = (arc/'session/frame_streams/test').glob('*/epoch=*.jsonl')
    keys=[]
    with f.open() as stream:
        for line in stream:
            r=json.loads(line)
            k=(f"{int(r['scene_id']):04d}/{int(r['track_id'])}",r['raw_frame_id'])
            keys.append(k)
            cur=left[k]
            assert cur['init']==r['initialization']
            for name in ('success','precision','iou','distance'):
                assert cur[name]==r[name],(k,name,cur[name],r[name])
            if not cur['init']:
                assert cur['selected']==r['selected_index'],(k,'selected')
    assert keys==list(left),'archive and replay frame schedules differ'
    return dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),verified_frames=len(keys))


def group(keys,left,right):
    ls=metric([left[k] for k in keys])
    rs=metric([right[k] for k in keys])
    return dict(frames=len(keys),original=ls,folded=rs,delta={k:rs[k]-ls[k] for k in ls})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path)
    p.add_argument('folded',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    left,right=read(args.original),read(args.folded)
    assert list(left)==list(right)
    scores={}
    for name,rows in [('original',left),('folded',right)]:
        stored=json.loads((getattr(args,name)/'score.json').read_text())
        scores[name]={k:stored[k] for k in ('success','precision')}
        assert scores[name]==metric(list(rows.values()))
    meta=json.loads((args.original/'setup.json').read_text())
    fmeta=json.loads((args.folded/'setup.json').read_text())
    for key in ('source_sha256','checkpoint_sha256','archived_config_sha256','config'):
        assert meta[key]==fmeta[key]
    audit=check_archive(Path(meta['archived']),left)
    pred=[k for k,v in left.items() if not v['init']]
    fields=compare_fields(pred,left,right)
    tracks=defaultdict(list)
    for key in left:
        tracks[key[0]].append(key)
    assert len(tracks)==120
    groups={l:group([k for k in left if k[0] in spec],left,right) for l,spec in WINDOWS.items()}
    for scene in ('0019','0020'):
        groups[scene]=group([k for k in left if k[0].startswith(scene+'/')],left,right)
    track_scores={t:group(keys,left,right) for t,keys in tracks.items()}
    event_context={}
    for col in ('selected','support','written','velocity_updated','search','sampled'):
        first=fields[col]['first_exact']
        if first is None:
            continue
        seq=sorted(tracks[first['track']], key=lambda k:left[k]['step'])
        i=seq.index((first['track'],first['scan']))
        neighbors=[]
        for k in seq[max(0,i-1):i+2]:
            a,b=left[k],right[k]
            v={f:[a[f],b[f]] for f in ('selected','written','velocity_updated','search') if f in a}
            if not a['init']:
                v.update(center_diff_m=math.dist(a['accepted'][:3],b['accepted'][:3]),
                         sampled_changed=a['sampled']!=b['sampled'],
                         support_counts=[len(a['support']),len(b['support'])])
            neighbors.append(dict(track=k[0],scan=k[1],step=a['step'],**v))
        event_context[col]=neighbors
    result=dict(case=meta['case'],checkpoint_sha256=meta['checkpoint_sha256'],archived_config_sha256=meta['archived_config_sha256'],
          train_source_sha256=meta['train_source_sha256'],source_sha256=meta['source_sha256'],
          archive_replay=audit,original=scores['original'],folded=scores['folded'],
          delta={k:scores['folded'][k]-scores['original'][k] for k in ('success','precision')},
          initializations=120,predictions=6304,field_comparison=fields,first_neighborhood=event_context,groups=groups,tracks=track_scores)
    with args.out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ('case','original','folded','delta')}))


if __name__=='__main__':
    main()
