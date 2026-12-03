"""补全第四份原生归档的邻车点计数与 checkpoint 自身门参数。"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from datasets.kitti_v41 import KITTIV41Dataset
from models.ct_v41.data import box_array, box_size
from models.ct_v41.search import inside_box


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--origin',required=True,type=Path)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--model',required=True,type=Path)
    args=p.parse_args()
    meta=json.loads(args.origin.read_text())
    ds=KITTIV41Dataset(args.data, 'test')
    boxes=defaultdict(dict)
    for tr,ann in enumerate(ds.tracklet_anno_list):
        for step in range(len(ann)):
            info=ds.endpoint_metadata(tr,step)
            boxes[info['scene_id'],info['raw_frame_id']][int(info['meta']['track_id'])]=(box_array(info['3d_bbox']),box_size(info['3d_bbox']))
    support={}
    with open(meta['frame_file']) as f:
        for line in f:
            row=json.loads(line)
            if row['initialization']:
                continue
            scene,scan,track=row['scene_id'],row['raw_frame_id'],int(row['track_id'])
            raw=np.memmap(ds.KITTI_velo/scene/f'{scan:06d}.bin',dtype=np.float32,mode='r').reshape(-1,4)
            counts=[]
            for rec in row['diagnostic_candidates']['measurement_trust_records']:
                idx=np.asarray(rec['support']['raw_ids'],dtype=np.int64)
                assert len(idx)==len(np.unique(idx))
                pts=raw[idx,:3]
                own=inside_box(pts,*boxes[scene,scan][track])
                assert int(own.sum())==rec['support']['target_count']
                other=np.zeros(len(pts),dtype=bool)
                for tid,(box,size) in boxes[scene,scan].items():
                    if tid!=track:
                        other |= inside_box(pts,box,size)
                counts.append(int((other & ~own).sum()))
            support[f'{scene}/{track}/{scan}']=counts
    with gzip.open(args.out,'xt') as dst:
        json.dump(support,dst)
    path=Path(meta['weight'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['weight_sha256']
    saved=torch.load(path,weights_only=False,map_location='cpu')
    params=saved['state_dict']
    model={'sha256':meta['weight_sha256'], 'source':saved['ct_v41_runtime']['source'],
           'gate':{k:v.tolist() for k,v in params.items() if k.startswith('tracker.local_gate.')},
           'epoch_zero_based':saved['epoch'], 'metadata':saved['ct_v41_runtime']['dataset_identity']['input_metadata']['content_sha256']}
    args.model.write_text(json.dumps(model,indent=2))


if __name__=='__main__':
    main()
