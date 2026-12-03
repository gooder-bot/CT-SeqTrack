"""从已授权的 KITTI 标定、里程计和每轨首框提取 K0 同前态重放输入。"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from datasets.kitti_v41 import KITTIV41Dataset
from models.ct_v41.data import box_array, box_size, point_arrays
from models.ct_v41.search import inside_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    ds = KITTIV41Dataset(cfg["path"], "test", k0_odometry=True, oxts_path=cfg["v41_oxts_path"])
    first_counts, poses = {}, {}
    for tr, ann in enumerate(ds.tracklet_anno_list):
        scene = str(ann[0]["scene"])
        tid = int(ann[0]["track_id"])
        start = ds.get_frames(tr, [0])[0]
        points, _ = point_arrays(start)
        first_counts[f"{scene}/{tid}"] = int(inside_box(points, box_array(start["3d_bbox"]), box_size(start["3d_bbox"])).sum())
        for step in range(len(ann)):
            info = ds.endpoint_metadata(tr, step)
            scan = info["raw_frame_id"]
            poses.setdefault(f"{scene}/{scan}", info["k0_world_from_velodyne"].tolist())
    assert len(first_counts) == 120
    with gzip.open(args.out, "xt") as f:
        json.dump(dict(first_counts=first_counts, poses=poses, oxts=ds.odometry.identity((19,20))), f)


if __name__ == "__main__":
    main()
