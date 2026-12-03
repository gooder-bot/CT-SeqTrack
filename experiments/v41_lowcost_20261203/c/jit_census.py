"""Diagnostic only: count process-local Triton cache misses on the C callsite."""
import argparse
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import torch
from bench import enabled
from hotspot import environment, isolated_evaluation_rng, recipe_scope
from models.ct_v41.packed_points import _point_backend
from scatter import implementations


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--active-repo', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    cfg, host, loader = environment(args.active_repo, False)
    attn, _ = implementations()
    impl = attn._experimental_restore
    records = []
    def observe(result, validity, q, count):
        cache = _point_backend(result.device)._restore_unique.cache[torch.cuda.current_device()]
        keys = set(cache)
        output = impl(result, validity, q, count)
        records.append(dict(rows=len(result), new_keys=len(set(cache)-keys)))
        return output

    with torch.no_grad(), recipe_scope(cfg), isolated_evaluation_rng(cfg,'test',loader,host), \
            enabled(host) as counts, patch.object(attn, '_experimental_restore', observe):
        builder = host.evaluation_builder
        builder.detailed_diagnostics = False
        for rows in itertools.islice(loader,16):
            batch, output = host._forward_raw(rows, builder, training=False)
            builder.commit(output,batch,diagnostics=False)
            host._release_materialization(batch,builder)
    args.out.write_text(json.dumps(dict(calls=counts, records=records), indent=2))
