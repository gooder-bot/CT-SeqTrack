"""KITTI Test E58 合法前态，B=1，全前向及热缓存在线单帧计时。"""
import argparse
import copy
import csv
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiments.geometry_tokens.common import load_host
from models.ct_v41.config import recipe_scope
from models.ct_v41.data import BatchBuilder
from models.ct_v41.epoch_runtime import isolated_evaluation_rng
from utils.batch_materialization import attach_materialization_cache, clear_materialization_cache


BASE_PANEL = Path("artifacts/ct_checks/20261202_network_batch4/pulse_receipt.json")


def hardware():
    def query(spec):
        return subprocess.check_output(["nvidia-smi", spec, "--format=csv"], text=True)
    return dict(time=time.time(), pid=os.getpid(),
                devices=query("--query-gpu=index,uuid,name,utilization.gpu,memory.used,clocks.sm"),
                processes=query("--query-compute-apps=gpu_uuid,pid,used_memory"))


def timed(call):
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    output = call()
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - start) / 1e6
    return output, dict(ms=ms, incremental_peak_mib=(torch.cuda.max_memory_allocated()-initial) / 2**20)


def point_digest(batch):
    h = hashlib.sha256()
    for key in ("points", "point_ids"):
        h.update(batch[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def measure(host, ds, request, state, raw_history, base_batch):
    # 分支从深拷贝的 E58 前态开始。复制审计快照的时间不计入部署耗时。
    fresh = BatchBuilder(host.config)
    fresh.detailed_diagnostics = False
    if state is not None:
        fresh.states[request.state_key] = copy.deepcopy(state)
    if raw_history:
        # 原生跨步缓存只含世界坐标点与 ID，命中仍须通过 crop/前态签名验证。
        fresh._history_pools[request.state_key] = dict(raw_history)

    def online():
        row = ds[request]
        batch, out = host._forward_raw([row], fresh, training=False)
        fresh.commit(out, batch, diagnostics=False)
        host._release_materialization(batch, fresh)
        return batch

    online_batch, full = timed(online)
    signature = point_digest(online_batch)
    del online_batch
    inputs = {k: v for k, v in base_batch.items() if k != "_ct_materialization_cache"}
    inputs = attach_materialization_cache(inputs, enabled=True)
    out, forward = timed(lambda: host.tracker(inputs, include_local_diagnostics=False))
    del out
    clear_materialization_cache(inputs)
    return signature, full, forward


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", nargs="+", required=True, metavar="ARM=PATH",
                   help="Provide A1 through A4 as appropriate. A0 loads donor automatically.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    weights = {"A0": None}
    for pair in args.weights:
        arm, path = pair.split("=", 1)
        if arm not in {"A1","A2","A3","A4"} or arm in weights:
            p.error("unexpected or repeated arm: " + arm)
        weights[arm] = Path(path).resolve(strict=True)
    if args.repeats < 1:
        p.error("--repeats must be positive")
    return args, weights


def paired_deltas(rows):
    """同一轨迹、同一步、同一次重复配对；按整条轨迹重采样反映相关性。"""
    paired = {}
    for r in rows:
        key = (r["scope"], r["track"], r["step"], r["repeat"])
        paired.setdefault(key, {})[r["arm"]] = r["ms"]
    pairs = [("A1","A0"), ("A2","A1"), ("A3","A1"), ("A4","A1"),
             ("A4","A2"), ("A4","A3")]
    rows_arms = {r["arm"] for r in rows}
    result = {}
    for a, ref in pairs:
        if a not in rows_arms or ref not in rows_arms:
            continue
        result[a + "_minus_" + ref] = by_scope = {}
        for scope in ("forward", "online"):
            by_track = {}
            for (s, t, _, _), costs in paired.items():
                if scope == s:
                    by_track.setdefault(t, []).append(costs[a] - costs[ref])
            # 面板每轨固定三个时刻，各臂每时刻相同重复数。
            diff = np.asarray([by_track[t] for t in sorted(by_track)])
            draws = np.random.default_rng(2187).integers(len(diff), size=(5000, len(diff)))
            ci = np.percentile(np.median(diff[draws], axis=(1, 2)), [2.5,97.5])
            by_scope[scope] = dict(median_paired_ms=float(np.median(diff)),
                                   track_bootstrap_95_ms=ci.tolist(),
                                   fraction_faster=float((diff < 0.).mean()))
    return result


def main():
    opt, weights = arguments()
    opt.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    rng = random.Random(618952)
    hosts, provenance = {}, {}
    for arm, path in weights.items():
        host, meta = load_host(arm, weights=path)
        hosts[arm] = host.eval().requires_grad_(False)
        provenance[arm] = dict(weights=str(path) if path else None,
                               weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path else None,
                               setup=meta)
    budgets = {(r["setup"]["step"], r["setup"]["training_seed"])
               for arm, r in provenance.items() if arm != "A0"}
    if len(budgets) != 1:
        raise ValueError("Treated arms must share an optimization budget and training seed")
    donor = hosts["A0"]
    cfg = donor.config
    loader = donor.test_dataloader()
    ds = loader.dataset
    windows = json.loads(BASE_PANEL.read_text())["windows"]
    names = {i: f"{int(t[0]['scene']):04d}/{int(t[0]['track_id'])}"
             for i, t in enumerate(ds.source.tracklet_anno_list)}
    requests = [r for group in loader.batch_sampler for r in group if names[r.tracklet] in windows
                and r.frame <= windows[names[r.tracklet]][0] + 5]
    builder = BatchBuilder(cfg)
    builder.detailed_diagnostics = False
    rows, devices = [], []
    nstates = 0
    with torch.no_grad(), recipe_scope(cfg), isolated_evaluation_rng(cfg,"test",loader,donor):
        for r in sorted(requests, key=lambda x: (x.tracklet, x.frame)):
            track = names[r.tracklet]
            selected = r.frame - windows[track][0] in (0, 3, 5)
            prestate = copy.deepcopy(builder.states.get(r.state_key)) if selected else None
            raw_history = dict(builder._history_pools.get(r.state_key, {})) if selected else None
            row = ds[r]
            base, output = donor._forward_raw([row], builder, training=False)
            builder.commit(output, base, diagnostics=False)
            donor._release_materialization(base, builder)
            del output
            if not selected:
                continue
            tag = dict(track=track, step=r.frame, scan=int(row["frames"][r.frame]["raw_frame_id"]))
            expected = point_digest(base)
            # 冷启动先预热四轮，随后每个新前态每臂各预热一轮。计时顺序交错。
            warm = 4 if nstates == 0 else 1
            for rep in range(-warm, opt.repeats):
                order = list(hosts)
                rng.shuffle(order)
                for i, arm in enumerate(order):
                    observed, full, forward = measure(hosts[arm], ds, r, prestate, raw_history, base)
                    if observed != expected:
                        raise RuntimeError(f"point pool changed at {tag}, {arm}")
                    if rep >= 0:
                        for scope, cost in (("online", full), ("forward", forward)):
                            rows.append(dict(**tag, arm=arm, repeat=rep, order=i, scope=scope,
                                             input_sha256=observed, **cost))
            devices.append(dict(**tag, **hardware()))
            nstates += 1
            print(nstates, tag, flush=True)
    assert nstates == 3 * len(windows)
    with (opt.out/"raw.csv").open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for arm in hosts:
        summary[arm] = {}
        for scope in ("forward", "online"):
            sample = [r for r in rows if (r["arm"],r["scope"]) == (arm,scope)]
            assert len(sample) == opt.repeats * nstates
            summary[arm][scope] = dict(n=len(sample),
                p50_ms=float(np.percentile([r["ms"] for r in sample], 50)),
                p95_ms=float(np.percentile([r["ms"] for r in sample], 95)),
                max_incremental_mib=max(r["incremental_peak_mib"] for r in sample))
    report = dict(identity=provenance, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  hardware=devices, states=nstates, repeats=opt.repeats, batch_size=1,
                  precision=cfg.precision, attention_precision=cfg.v41_attention_precision,
                  forward="prepared device batch, fresh materialization cache, tracker through selection",
                  online="single request, dataset retrieval (warm scan caches), CPU crop, H2D, tracker, commit, release; no dataloader queue",
                  timing="synchronized wall clock, all arms resident; incremental allocation above resident state",
                  windows=windows, results=summary, paired_deltas=paired_deltas(rows))
    (opt.out/"summary.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
