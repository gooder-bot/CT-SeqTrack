"""首次间断后重新写位置但速度仍无效：下一扫描保留旧备用锚的一次采样对照。"""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from models.ct_v41.config import normalize_config, recipe_scope
from models.ct_v41.data import build_loaders, box_array, box_size, metadata, point_arrays, stable_seed
from models.ct_v41.search import inside_box, make_search_plan, sample_search_points


def task(src, writer):
    cfg = normalize_config(json.loads((src/'setup.json').read_text())['config'])
    stats = Counter()
    with recipe_scope(cfg):
        loader = build_loaders(cfg,roles=('test',))['test']
        ds = loader.dataset
        names = {ds.source.get_tracklet_key(i):i for i in range(len(ds.lengths))}
        schedule = {(r.tracklet,r.frame):r for rows in loader.batch_sampler for r in rows}
        history = defaultdict(list)
        with gzip.open(src/'frames.jsonl.gz','rt') as f:
            for line in f:
                cur=json.loads(line)
                if cur['initialization']:
                    continue
                key=cur['tracklet']
                tail=history[key]
                if len(tail)==2:
                    old,anchor=tail
                    if (not old['trusted_write'] and anchor['trusted_write'] and
                            not anchor['trusted_velocity_valid']):
                        assert not cur['diagnostic_search_backup_active']
                        req=schedule[names[key],cur['frame']]
                        raw=ds[req]
                        frame=raw['frames'][req.frame]
                        xyz,ids=point_arrays(frame)
                        first=metadata(ds.source,req.tracklet,0)
                        size=box_size(first['3d_bbox'],first)
                        kwargs=dict(anchor=np.array(anchor['audit']['trusted_box']),
                            timestamp=cur['timestamp'],policy=cfg.v41_search_policy)
                        old_state=dict(trusted_box=np.array(old['audit']['trusted_box']),
                            trusted_time=old['audit']['trusted_time'],velocity=np.array(old['audit']['velocity']),
                            velocity_valid=old['trusted_velocity_valid'])
                        seed=stable_seed(cfg.seed,req.epoch,key,req.branch,req.frame,3)
                        def sample(hold):
                            plan=make_search_plan(**kwargs,**old_state,previous_measurement_eligible=not hold)
                            return sample_search_points(xyz,ids,plan,size,seed=seed,known_unique_ids=True)
                        native,held=sample(False),sample(True)
                        if hashlib.sha256(ids[native.indices].astype(np.int64).tobytes()).hexdigest()!=cur['audit']['point_ids_sha256']:
                            raise ValueError(('main crop replay mismatch',key,req.frame))
                        gt=box_array(frame['3d_bbox'])
                        gt_size=box_size(frame['3d_bbox'],frame)
                        def ownership(sampled):
                            pool=xyz[sampled]
                            own=inside_box(pool,gt,gt_size)
                            other=np.zeros(len(pool),dtype=bool)
                            for car in ds.other_cars_for(raw):
                                other |= inside_box(pool,car[:4],car[4:])
                            return int(own.sum()),int((other & ~own).sum())
                        a,na=ownership(native.indices)
                        b,nb=ownership(held.indices)
                        assert a == cur['diagnostic_sampled_target_count']
                        unique_old=np.setdiff1d(held.union_indices,native.union_indices,assume_unique=True)
                        add=int(inside_box(xyz[unique_old],gt,gt_size).sum())
                        disp=native.sampled_main-held.sampled_main
                        writer.writerow([src.name,cur['scene_id'],cur['track_id'],cur['raw_frame_id'],old['audit']['trusted_time'],
                            anchor['timestamp'],a,b,na,nb,add,held.sampled_backup,disp])
                        stats['events']+=1
                        stats['olds_only_own_any']+=int(add>0)
                        stats['olds_only_sampled_any']+=int(held.sampled_backup>0)
                        stats['main_budget_reduced']+=int(disp>0)
                        stats['own_increases']+=int(b>a)
                        stats['own_decreases']+=int(b<a)
                        stats['neighbor_increases']+=int(nb>na)
                        stats['zero_to_some_own']+=int(a==0 and b>0)
                        stats['some_to_zero_own']+=int(a>0 and b==0)
                tail.append(cur)
                del tail[:-2]
    return dict(stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--runs',nargs='+',default=['e58_native','e59_native','e60_native'])
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'recovery_crops.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('run scene track scan old_trusted_time reacquire_time native_own held_own native_neighbor held_neighbor extra_own_raw backup_sampled main_displaced'.split())
        summary={name:task(args.root/name,w) for name in args.runs}
    with (args.out/'recovery_crops.json').open('x') as f:
        json.dump(summary,f,indent=2)

