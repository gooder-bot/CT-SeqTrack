"""Fine-grained AB/BA at four identical B=1 pre-states, including raw-row retrieval."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import time
from unittest.mock import patch

import torch
from bench import baseline, enabled, micro
import scatter
from experiments.v41_lowcost_20261203.a import run as a
from models.ct_v41.packed_points import _point_backend


def main(dest):
    dest.mkdir(parents=True, exist_ok=False)
    host, loader = a.load(a.SETTINGS, dest)
    ds = loader.dataset
    with torch.no_grad(), a.recipe_scope(host.config), a.isolated_evaluation_rng(host.config, 'test', loader, host):
        examples = a.b1_examples(host, loader)
        def step(example):
            builder = a.make_builder(host, example)
            batch, output = host._forward_raw([ds[example[1]]], builder, training=False)
            builder.commit(output, batch, diagnostics=False)
            host._release_materialization(batch, builder)
            return batch, output

        batch, _ = step(examples[0])
        comparisons = {}
        packets, first = [], []
        attn, _ = scatter.implementations()
        impl = attn._experimental_restore
        def capture(result, validity, q, count):
            torch.cuda.synchronize()
            cache = _point_backend(result.device)._restore_unique.cache[torch.cuda.current_device()]
            before = len(cache)
            t = time.perf_counter_ns()
            output = impl(result, validity, q, count)
            torch.cuda.synchronize()
            first.append(dict(ms=(time.perf_counter_ns()-t)/1e6, process_cache_key_delta=len(cache)-before))
            packets.append((result, validity, q))
            return output
        for case, limit in [('normal',None), ('sparse',7), ('one',1), ('empty',0)]:
            inp = {k:v for k,v in batch.items() if k in a.ONLINE_FIELDS and torch.is_tensor(v)}
            if limit is not None:
                mask = torch.zeros_like(inp['point_valid'])
                ids = inp['point_valid'][0, -1].nonzero().flatten()[:limit]
                assert len(ids) == limit
                mask[0,-1,ids] = True
                inp['point_valid'] = mask
            records = []
            for variant in [False,True]:
                profile = patch.object(attn,'_experimental_restore',capture) if variant and case=='normal' else nullcontext()
                with enabled(host) if variant else baseline() as counts, profile:
                    data = a.attach_materialization_cache(dict(inp), enabled=True)
                    output = host.tracker(data, include_local_diagnostics=True)
                    records.append(a.selected_outputs(output))
            differences = a.differences(*records)
            comparisons[case] = dict(differences=differences, calls=counts)
            assert all(x['n_changed'] == 0 for x in differences.values()), differences
        assert len(packets)==9
        a.save(dest/'fixed.json',dict(cases=comparisons, module=micro(packets), first_calls=first))
        del packets, records, output, batch, data

        rows = []
        original = host.tracker.observation
        folded = a.folded_observation(original)
        # Balanced four-treatment crossover. Each arm occurs once at every ordinal
        # position, and every ordered adjacent pair occurs once over four rows.
        orders = [('original','A','AC','C'), ('A','C','original','AC'),
                  ('C','AC','A','original'), ('AC','original','C','A')]
        for rep in range(-4,16):
            for i, ex in enumerate(examples):
                for k, arm in enumerate(orders[(rep+i)%4]):
                    host.tracker.observation = folded if 'A' in arm else original
                    variant = 'C' in arm
                    with enabled(host) if variant else baseline() as counts:
                        # Match A: rebuilding the pre-state is outside the timed boundary.
                        builder = a.make_builder(host, ex)
                        torch.cuda.synchronize()
                        start_bytes = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        t = time.perf_counter_ns()
                        batch, output = host._forward_raw([ds[ex[1]]], builder, training=False)
                        builder.commit(output, batch, diagnostics=False)
                        host._release_materialization(batch, builder)
                        torch.cuda.synchronize()
                        dt = (time.perf_counter_ns()-t)/1e6
                        if rep >= 0:
                            rows.append(dict(rep=rep, track=ex[0], slot=k, arm=arm, ms=dt,
                                             peak=torch.cuda.max_memory_allocated(), base_bytes=start_bytes,
                                             reserved=torch.cuda.max_memory_reserved(), calls=counts['calls'],
                                             failures=counts['failed']))
                        del builder,batch,output
        a.save(dest/'timing.json', dict(rows=rows, resources_end=a.resources()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.out)
