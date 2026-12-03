"""用同一已载入的 E58 在八轨或全 Test 上独立递推，记录状态与原始评分。"""
import argparse
from pathlib import Path

import torch

from models.ct_v41.config import recipe_scope
from models.ct_v41.epoch_runtime import isolated_evaluation_rng
from .a.fold import folded_observation
from .a.run import SETTINGS, load, run_closed, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('original','folded','scatter','both'), required=True)
    parser.add_argument('--scope', choices=('panel','stream','full'), required=True)
    parser.add_argument('--settings', type=Path, default=SETTINGS)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    host, loader = load(args.settings, args.out)
    counts = None
    with torch.no_grad(), recipe_scope(host.config), isolated_evaluation_rng(host.config,'test',loader,host):
        if args.arm in ('folded','both'):
            host.tracker.observation = folded_observation(host.tracker.observation)
        if args.arm in ('scatter','both'):
            from .c.scatter import enable
            counts = enable(host)
        run_closed(host,loader,args.arm,args.scope,args.out)
    if counts is not None:
        save(args.out / 'path_counts.json', counts)
        if not counts['calls'] or counts.get('failed',0):
            raise RuntimeError('requested FA2 output path did not pass the runtime check')


if __name__ == '__main__':
    main()
