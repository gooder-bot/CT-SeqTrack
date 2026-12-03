"""事后标注八轨迹 A0 固定点池的邻车干扰和世界坐标运动速度。"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.ct_v41.config import normalize_config
from models.ct_v41.data import build_loaders, metadata, box_array, inside_box
from .common import sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--snapshots', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    meta = json.loads((args.baseline/'identity.json').read_text())
    index = json.loads((args.snapshots/'manifest.json').read_text())
    if not (meta['arm'] == index['arm'] == 'A0' and meta['split'] == 'Test' and index['stride'] == 1):
        raise ValueError('requires the complete A0 Test fixed-panel snapshots')
    loader = build_loaders(normalize_config(meta['config']), roles=('test',))['test']
    ds = loader.dataset
    lookup = {f"{int(a[0]['scene']):04d}/{int(a[0]['track_id'])}": i
              for i,a in enumerate(ds.source.tracklet_anno_list)}
    rows = []
    for entry in index['files']:
        path = args.snapshots/entry['name']
        if sha(path) != entry['sha256']:
            raise ValueError('snapshot checksum mismatch')
        sample = torch.load(path, map_location='cpu', weights_only=True)
        batch = sample['raw']
        for i, row in enumerate(sample['rows']):
            step, track = row['step'], lookup[row['track']]
            prev, cur = (metadata(ds.source, track, t) for t in (step-1,step))
            if int(cur['raw_frame_id']) != row['scan']:
                raise ValueError('label scan mismatch')
            current = batch['point_valid'][i,-1].numpy()
            xyz = (batch['points'][i,-1,current,:3].double() + batch['anchor_box'][i,:3].double()).numpy()
            cars = ds.other_cars_for(dict(request=SimpleNamespace(frame=step,tracklet=track),frames={step:cur}))
            other = np.zeros(len(xyz),dtype=bool)
            for car in cars:
                other |= inside_box(xyz,car[:4],car[4:])
            positions = [f['k0_world_from_velodyne'] @ np.r_[box_array(f['3d_bbox'])[:3],1.] for f in (prev,cur)]
            speed = np.linalg.norm(positions[1][:2]-positions[0][:2]) / (cur['timestamp']-prev['timestamp'])
            rows.append(dict(**row, target_points=int((batch['segmentation_labels'][i,-1,current]==1).sum()),
                             other_car_points=int(other.sum()), world_speed_xy_m_s=float(speed)))
    if len(rows) != 833:
        raise ValueError('expected all 833 predicted frames')
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'frames.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result={}
    for track in sorted({r['track'] for r in rows}):
        group=[r for r in rows if r['track']==track]
        result[track]=dict(predictions=len(group), sparse_le3=sum(r['target_points']<=3 for r in group),
            frames_with_other_car=sum(r['other_car_points']>0 for r in group),
            max_other_car_points=max(r['other_car_points'] for r in group),
            world_speed_xy_m_s_median=float(np.median([r['world_speed_xy_m_s'] for r in group])))
    write_json(args.out/'coverage.json',dict(snapshot_manifest_sha256=sha(args.snapshots/'manifest.json'),tracks=result))


if __name__=='__main__':
    main()
