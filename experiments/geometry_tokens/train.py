"""E58 同预算连续短训，使用项目原生 replay、窗口、辅助轨迹和状态提交。"""
import argparse
import copy
import hashlib
from itertools import islice
import json
from pathlib import Path
import time

import torch

from models.ct_v41.config import recipe_scope
from .common import E58, gpu_status, load_host, write_json


def train(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    host, meta = load_host(args.arm, seed=args.seed, batch_size=args.batch_size,
                           workers=args.workers, training=True, lr=args.lr)
    cfg = host.config
    loader = host.train_dataloader()
    # 半轮短训沿用 E58 已部署的中心校准。常规 E59 初始化会提升 pending。
    active = copy.deepcopy(host.tracker.support_center.active.state_dict())
    with recipe_scope(cfg):
        host.on_train_epoch_start()
    host.tracker.support_center.active.load_state_dict(active)
    scenes = sorted({int(a[0]['scene']) for a in loader.dataset.source.tracklet_anno_list})
    aux = host._loaders['auxiliary'].dataset
    assert set(scenes) <= set(range(17)) and aux.source_sha256 == loader.dataset.source_sha256
    meta.update(train_scenes=scenes, train_source=loader.dataset.source_sha256,
                replay_sha256=host.q0_replay_manifest_sha256, prefix_sha256=host.local_prefix_sha256,
                history_sha256=host.history_bank_sha256, trainable=[n for n,p in host.named_parameters() if p.requires_grad],
                gpu_start=gpu_status(), full_train_batches=len(loader), auxiliary_insertions=host._auxiliary_insertions)
    write_json(out/'config.json', meta)
    optimizer = host.configure_optimizers()['optimizer']
    workload = hashlib.sha256()
    # 记录 replay 替换之后真正前向的窗口请求与辅助轨迹请求。
    native = host._forward_raw
    aux_native = host._forward_auxiliary_raw
    def record(rows, role):
        keys = [(r['tracklet_key'],r['request'].frame,r['request'].branch,
                 r['request'].window_start,r['request'].window_end) for r in rows]
        workload.update(json.dumps([role,keys],separators=(',',':')).encode()+b'\n')
    def main_forward(rows, builder, *, training):
        record(rows,'main')
        return native(rows,builder,training=training)
    def aux_forward(rows):
        record(rows,'aux')
        return aux_native(rows)
    host._forward_raw, host._forward_auxiliary_raw = main_forward, aux_forward
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    saved_seconds = 0.
    with (out/'steps.jsonl').open('x', buffering=1) as ledger, recipe_scope(cfg):
        for i,rows in enumerate(islice(loader,max(args.save_steps)),1):
            optimizer.zero_grad(set_to_none=True)
            loss = host.training_step(rows,i-1)
            loss.backward()
            if i == 1 or i in args.save_steps:
                gr = [p.grad.norm() for p in host.parameters() if p.grad is not None]
                if not gr or not torch.isfinite(torch.stack(gr)).all():
                    raise RuntimeError('nonfinite gradient')
            optimizer.step()
            host.on_train_batch_end(None,rows,i-1)
            elapsed = time.perf_counter()-start-saved_seconds
            ledger.write(json.dumps(dict(step=i,loss=float(loss.detach()),seconds=elapsed,
                                          rows=len(rows),aux_rows=host._auxiliary_rows))+'\n')
            if i%50 == 0 or i == 1:
                print(i,elapsed,float(loss.detach()),flush=True)
            if i in args.save_steps:
                torch.cuda.synchronize()
                save_start = time.perf_counter()
                elapsed = save_start-start-saved_seconds
                torch.save(dict(arm=args.arm,step=i,seed=args.seed,checkpoint_sha256=E58,
                                state_dict=host.state_dict()),out/f'step{i}.pt')
                write_json(out/f'step{i}.json',dict(step=i,main_rows=host._epoch_rows,
                    aux_rows=host._auxiliary_rows,aux_batches=host._auxiliary_batches,
                    workload_sha256=workload.hexdigest(),seconds=elapsed,
                    main_endpoints_s=host._epoch_rows/elapsed,updates_s=i/elapsed,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,gpu=gpu_status()))
                saved_seconds += time.perf_counter()-save_start
        if host._epoch_steps != max(args.save_steps):
            raise RuntimeError('truncated budget')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=['A1','A2','A3','A4'],required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--save-steps',nargs='+',type=int,default=[200,800])
    args=p.parse_args()
    if min(args.save_steps)<1 or max(args.save_steps)>2000:
        p.error('short-run budget must be 1..2000 updates')
    train(args)
