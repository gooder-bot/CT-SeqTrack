"""Profile small fusion candidates in E58 Test rollouts; no model source writes."""
import argparse
import ast
from collections import Counter
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import sys
import textwrap
import time

import torch

sys.path.insert(0, str(Path.cwd()))
from models.ct_v41 import attention, joint_observation, observation, packed_points
from models.ct_v41.config import normalize_config, recipe_scope
from models.ct_v41.entry import apply_device_selection, configure_numerics
from models.ct_v41.epoch_runtime import isolated_evaluation_rng
from models.ctseqtrackv41 import CTSEQTRACKV41
from tools.check_v41_foreground_containment import E58, RUN, TEST_OXTS


def mark_statements(cls, name, scopes):
    """Only insert profiling scopes around the original statements in memory."""
    original = getattr(cls, name)
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    found = Counter()

    class Mark(ast.NodeTransformer):
        def visit_Assign(self, node):
            left = ast.unparse(node.targets[0])
            right = ast.unparse(node.value)
            for label, pred in scopes.items():
                if pred(left, right):
                    found[label] += 1
                    block = ast.parse(f'with _scope("C.{label}"): pass').body[0]
                    block.body = [node]
                    return ast.copy_location(block, node)
            return node

    tree = Mark().visit(tree)
    assert set(found) == set(scopes), (found, scopes.keys())
    ns = dict(original.__globals__, _scope=torch.profiler.record_function)
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(original), 'exec'), ns)
    setattr(cls, name, ns[name])


def attach_profile():
    mark_statements(observation.MiniPointNet, 'forward', {
        'mini.weights': lambda l,r: l == 'weights',
        'mini.mul_and_groupmax': lambda l,r: 'max_per_group(features * weights)' in r})
    mark_statements(joint_observation.PointVoteGeometry, '_point_votes', {
        'vote.softmax1': lambda l,r: l == 'cluster_weight',
        'vote.reduce1': lambda l,r: l == 'center' and 'sum(' in r,
        'vote.softmax2': lambda l,r: l == 'weight',
        'vote.reduce2': lambda l,r: l in {'summary', 'mean_position'}})
    mark_statements(attention.EfficientAttention, 'forward', {
        'fa.input_pack': lambda l,r: l in {'packed_q', 'packed_k', 'packed_v'},
        'fa.core': lambda l,r: r.startswith('flash('),
        'fa.output_unpack': lambda l,r: l == 'output' and ('new_zeros' in r or 'index_copy' in r)
                                   or l == 'result' and r == 'result.float()'})


def environment(repo, serial):
    checkpoint = repo / 'output' / RUN / 'formal_checkpoints/epoch=058.ckpt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == E58
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    settings = dict(saved['hyper_parameters']['config'], test=True, checkpoint=str(checkpoint),
                    eval_checkpoint_epoch=58, eval_split='test', log_dir=None,
                    devices=int(os.environ.get('CUDA_VISIBLE_DEVICES','0')),
                    v41_k0_odometry=True, v41_foreground_containment=True,
                    v41_oxts_path=str(repo/'artifacts/ct_checks/20261130_k_mechanism_F9fu4zas/run2/data_tracking_oxts.zip'))
    if serial:
        settings['v41_joint_latency'] = True
    cfg = normalize_config(settings)
    apply_device_selection(cfg)
    configure_numerics(cfg)
    attention.validate_fa_runtime()
    host = CTSEQTRACKV41(cfg)
    host.load_state_dict(saved['state_dict'], strict=True)
    host.eval().cuda()
    loader = host.test_dataloader()
    assert loader.dataset.source.odometry.identity((19, 20)) == TEST_OXTS
    assert loader.dataset.source.input_metadata_sha256 == saved['ct_v41_runtime']['dataset_identity']['input_metadata']['content_sha256']
    return cfg, host, loader


def run(args):
    cfg, host, loader = environment(args.active_repo, args.batch_one)
    with torch.no_grad(), recipe_scope(cfg), isolated_evaluation_rng(cfg, 'test', loader, host):
        builder = host.evaluation_builder
        builder.detailed_diagnostics = False
        def step(rows):
            batch, output = host._forward_raw(rows, builder, training=False)
            builder.commit(output, batch, diagnostics=False)
            host._release_materialization(batch, builder)

        batches = iter(loader)
        for rows in itertools.islice(batches, 12):
            step(rows)
        torch.cuda.synchronize()
        wall = []
        endpoint_counts = []
        for rows in itertools.islice(batches, 16):
            start = time.perf_counter_ns()
            step(rows)
            torch.cuda.synchronize()
            wall.append((time.perf_counter_ns() - start) / 1e6)
            endpoint_counts.append(len(rows))
        peak_start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        attach_profile()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as p:
            for rows in itertools.islice(batches, 4):
                with torch.profiler.record_function('C.prepare_to_commit'):
                    step(rows)
        stages = {e.key: dict(calls=e.count, kernel_sum_us=e.cuda_time_total, host_us=e.cpu_time_total)
                  for e in p.key_averages() if e.key.startswith('C.')}
        ops = Counter(e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA)
        kernel_counts = {k:v for k,v in ops.items() if any(s in k for s in
                         ('restore_unique','_partial_max','_finish_max','flash_fwd'))}
        fa_calls = sum(m.kernel_calls for m in host.modules() if isinstance(m, attention.EfficientAttention))
        return dict(stages=stages, observed_gpu_kernels=kernel_counts, fa_calls=fa_calls,
                    wall_ms=wall, timing_batch_sizes=endpoint_counts, allocator_base=peak_start,
                    peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                    serial=args.batch_one, checkpoint_sha256=E58)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--active-repo', required=True, type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-one', action='store_true')
    args = parser.parse_args()
    result = run(args)
    args.output.write_text(json.dumps(result, indent=2))
