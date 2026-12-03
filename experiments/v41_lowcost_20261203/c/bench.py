"""Real single-track Test latency, strict scatter equivalence and AB/BA timing."""
import argparse
from contextlib import contextmanager
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import time
from unittest.mock import patch

import torch
from hotspot import environment, attention, isolated_evaluation_rng, recipe_scope
from models.ct_v41.packed_points import _point_backend
import scatter


@contextmanager
def enabled(host):
    cores = [m for m in host.modules() if isinstance(m, attention.EfficientAttention)]
    old = [m.forward for m in cores]
    decoder = host.tracker.decoder
    mask = decoder._attention_mask
    try:
        yield scatter.enable(host)
    finally:
        for m, fn in zip(cores, old):
            m.forward = fn
            m.eval_restore_counts = None
        decoder._attention_mask = mask
        decoder.eval_fa2_restore = False


@contextmanager
def baseline():
    yield dict(calls=0, failed=0)


def native(result, validity, q):
    result = result.float()
    dense = result.new_zeros((q.shape[0]*q.shape[2], 4, 64))
    return dense.index_copy(0, validity.query_indices, result).reshape(len(q), q.shape[2], 4, 64).transpose(1, 2)


def micro(packets):
    counts = dict(calls=0, failed=0)
    a = lambda args: native(*args)
    b = lambda args: scatter.implementations()[0]._experimental_restore(*args, counts)
    for p in packets:
        x, y = a(p), b(p)
        assert torch.equal(x.view(torch.int32), y.view(torch.int32))
    times = []
    for label, fn in [('base', a), ('scatter', b), ('scatter', b), ('base', a)]:
        for _ in range(12):
            for p in packets:
                fn(p)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter_ns()
        for _ in range(70):
            for p in packets:
                fn(p)
        torch.cuda.synchronize()
        times.append(dict(arm=label, ms_per_set=(time.perf_counter_ns()-begin)/70e6,
                          peak=torch.cuda.max_memory_allocated()))
    return dict(shapes=[tuple(p[0].shape) for p in packets], bitwise_equal=True, blocks=times)


def main(args):
    cfg, host, loader = environment(args.active_repo, not args.batch)
    builder = host.evaluation_builder
    builder.detailed_diagnostics = False
    def step(rows):
        batch, o = host._forward_raw(rows, builder, training=False)
        builder.commit(o, batch, diagnostics=False)
        host._release_materialization(batch, builder)
        return o

    def write():
        args.output.write_text(json.dumps(report, indent=2))

    report = dict(batch_one=not args.batch, warmup=args.warmup, steps=args.steps, blocks=[])
    with torch.no_grad(), recipe_scope(cfg):
        # Record an actual FA2 output from all nine cores, including its original mask and query layout.
        packets, calls = [], []
        attn, _ = scatter.implementations()
        impl = attn._experimental_restore
        def capture(result, validity, q, counts):
            torch.cuda.synchronize()
            begin = time.perf_counter_ns()
            backend = _point_backend(result.device)
            cache = backend._restore_unique.cache[torch.cuda.current_device()]
            before = len(cache)
            out = impl(result, validity, q, counts)
            torch.cuda.synchronize()
            cost = (time.perf_counter_ns()-begin)/1e6
            calls.append(dict(ms=cost, new_process_cache_keys=len(cache)-before))
            packets.append((result, validity, q))
            return out
        with isolated_evaluation_rng(cfg, 'test', loader, host), patch.object(attn, '_experimental_restore', capture), enabled(host):
            step(next(iter(loader)))
        assert len(packets) == 9
        report['first_calls'] = calls
        report['module'] = micro(packets)
        del packets
        write()
        for label in ['base', 'scatter', 'scatter', 'base']:
            builder.reset()
            scope = enabled(host) if label == 'scatter' else baseline()
            with isolated_evaluation_rng(cfg, 'test', loader, host), scope as counts:
                iterator = iter(loader)
                for rows in itertools.islice(iterator, args.warmup):
                    step(rows)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                allocated_start = torch.cuda.memory_allocated()
                before_calls = counts['calls']
                wall = []
                inventory = []
                clock_start = time.time()
                for _ in range(args.steps):
                    start = time.perf_counter_ns()
                    rows = next(iterator)
                    step(rows)
                    torch.cuda.synchronize()
                    wall.append((time.perf_counter_ns()-start)/1e6)
                    inventory.append([(str(r['tracklet_key']),r['request'].frame) for r in rows])
                report['blocks'].append(dict(arm=label, wall_ms=wall, median_ms=statistics.median(wall),
                            mean_ms=statistics.mean(wall), peak_allocated=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved(), allocated_start=allocated_start,
                            calls=counts['calls']-before_calls, failed=counts['failed'], inventory=inventory,
                            start_epoch_s=clock_start, end_epoch_s=time.time(),
                            gpu_end=subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                                    '--format=csv,noheader'], text=True).splitlines()))
            write()
    assert all(block['inventory'] == report['blocks'][0]['inventory'] for block in report['blocks'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--active-repo', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--batch', action='store_true')
    p.add_argument('--warmup', default=12, type=int)
    p.add_argument('--steps', default=64, type=int)
    main(p.parse_args())
