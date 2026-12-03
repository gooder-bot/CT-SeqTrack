"""A 的 E58 固定输入、B=1 单帧配对计时与独立 Test 闭环。"""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np
import pytorch_lightning as pl
import torch

from models.ct_v41 import observation, _point_kernels
from models.ct_v41.attention import EfficientAttention, validate_fa_runtime
from models.ct_v41.config import normalize_config, recipe_scope
from models.ct_v41.data import BatchBuilder
from models.ct_v41.entry import configure_numerics, source_identity
from models.ct_v41.epoch_runtime import isolated_evaluation_rng
from models.ct_v41.input import ONLINE_FIELDS
from models.ct_v41.runtime import make_evaluation
from models.ctseqtrackv41 import CTSEQTRACKV41
from tools.check_v41_foreground_containment import E58, TEST_OXTS
from tools.v41_equivalence_probe import ATOL, RTOL
from utils.batch_materialization import attach_materialization_cache
from .fold import folded_observation


SETTINGS = Path(__file__).resolve().parents[1] / 'baseline.json'
TRACKS = ('0019/63', '0019/42', '0020/106', '0020/115',
          '0020/63', '0020/78', '0020/123', '0020/126')
SOURCE = '263f05e72a39b442aaa3ebd6fee809fc17c8e5b3089b2d665fef6c3e58b5024b'


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, default=str, indent=2)


def resources():
    return subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
                                    '--format=csv'], text=True).splitlines()


def load(settings, out_dir):
    raw = json.loads(settings.read_text())
    raw = raw.get('actual_archived_eval_config',raw)
    cfg = normalize_config(dict(raw, log_dir=None))
    ckpt = Path(cfg.checkpoint)
    assert source_identity()['sha256'] == SOURCE and hashlib.sha256(ckpt.read_bytes()).hexdigest() == E58
    assert cfg.v41_k0_odometry and cfg.v41_foreground_containment and cfg.eval_split == 'test' and cfg.test
    configure_numerics(cfg)
    pl.seed_everything(cfg.seed, workers=True)
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    host = CTSEQTRACKV41(cfg)
    host.load_state_dict(saved['state_dict'],strict=True)
    host.eval().cuda()
    loader = host.test_dataloader()
    assert loader.dataset.source.input_metadata_sha256 == saved['ct_v41_runtime']['dataset_identity']['input_metadata']['content_sha256']
    assert loader.dataset.source.odometry.identity((19, 20)) == TEST_OXTS
    save(out_dir/'setup.json', dict(source=SOURCE, checkpoint=E58, settings=dict(cfg), torch=torch.__version__,
         cuda=torch.version.cuda, fa=validate_fa_runtime(), rtol=RTOL, atol=ATOL,
         tf32_mm=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
         inference_mode=torch.is_inference_mode_enabled(), physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
         hardware=resources(), pid=os.getpid()))
    return host,loader


def panel_starts(loader):
    names = {f"{int(t[0]['scene']):04d}/{int(t[0]['track_id'])}":i
             for i,t in enumerate(loader.dataset.source.tracklet_anno_list)}
    starts = {r.tracklet:r for rows in loader.batch_sampler for r in rows if r.starts_window}
    return [(name, starts[names[name]]) for name in TRACKS]


def selected_outputs(out):
    return dict(seg_logits=out.observation.segmentation_logits, foreground=out.observation.foreground_probability,
                coarse=out.observation.coarse_box, source=out.observation.source_tokens,
                source_valid=out.observation.source_valid, q0=out.decoder.q0_box,
                candidates=out.candidates.boxes, candidate_valid=out.candidates.valid,
                accepted=out.accepted_box, selected=out.selected_index, support_mask=out.commit_decision.support_mask,
                eligible=out.commit_decision.eligible, shape_logits=out.local_vote.shape_logits,
                template_ready=out.local_vote.template_ready, gain=out.local_vote.relative_gain)


def differences(left, right):
    info = {}
    for key, a in left.items():
        b = right[key]
        assert a.shape == b.shape and a.dtype == b.dtype
        changed = a != b
        if a.is_floating_point():
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            info[key] = dict(max_abs=(a-b).abs().max().item(),
                n_changed=changed.sum().item(), n_outside=(~torch.isclose(b,a,rtol=RTOL,atol=ATOL)).sum().item())
        else:
            info[key] = dict(n_changed=changed.sum().item())
    return info


def fixed_checks(host, arms, batch):
    raw = {k:v for k,v in batch.items() if k in ONLINE_FIELDS and torch.is_tensor(v)}
    result = {}
    for case, count in [('normal',None), ('sparse',7), ('one',1), ('empty',0)]:
        data = dict(raw)
        if count is not None:
            mask = torch.zeros_like(data['point_valid'])
            valid = data['point_valid'][0, -1].nonzero().flatten()[:count]
            assert len(valid) == count
            mask[0,-1,valid] = True
            data['point_valid'] = mask
        outputs, paths = [], {}
        for arm, module in arms.items():
            host.tracker.observation = module
            counts = Counter()
            blocks = observation.point_blocks
            launch = _point_kernels.try_launch
            def point_blocks(*args, **kwargs):
                counts['packed_blocks'] += 1
                return blocks(*args,**kwargs)
            def triton(device, fn, *args):
                ok,value = launch(device, fn, *args)
                counts[f'{fn.__self__.__name__}/{"ok" if ok else "fallback"}'] += 1
                return ok,value
            attention = [m for m in host.modules() if isinstance(m, EfficientAttention)]
            before = sum(m.kernel_calls for m in attention)
            with patch.object(observation,'point_blocks',point_blocks), patch.object(_point_kernels,'try_launch',triton):
                inputs = attach_materialization_cache(dict(data), enabled=True)
                out = host.tracker(inputs, include_local_diagnostics=True)
                obs = out.observation
                invalid = ~data['point_valid']
                assert (obs.foreground_probability[invalid] == 0).all()
                assert (obs.segmentation_logits[invalid] == 0).all() and (obs.point_features[invalid] == 0).all()
                assert (obs.source_tokens[~obs.source_valid] == 0).all()
                outputs.append(selected_outputs(out))
            paths[arm] = dict(counts, fa2=sum(m.kernel_calls for m in attention)-before)
        result[case] = dict(points=int(data['point_valid'].sum()), paths=paths,
                            diff=differences(*outputs))
    return result


def b1_examples(host, loader):
    """固定四条轨的第 4 个预测；从合法首框按 B=1 递推获取基准前态。"""
    ds = loader.dataset
    examples = []
    for name, start in panel_starts(loader)[:4]:
        builder = BatchBuilder(host.config)
        builder.detailed_diagnostics = False
        for step in range(1,5):
            r = replace(start,frame=step)
            if step == 4:
                examples.append((name,r,deepcopy(builder.states.get(r.state_key)),
                                dict(builder._history_pools.get(r.state_key,{}))))
            b,o = host._forward_raw([ds[r]],builder,training=False)
            builder.commit(o,b,diagnostics=False)
            host._release_materialization(b,builder)
    return examples


def make_builder(host,example):
    _,r,state,pools = example
    builder = BatchBuilder(host.config)
    builder.detailed_diagnostics = False
    builder.states[r.state_key] = deepcopy(state)
    builder._history_pools[r.state_key] = dict(pools)
    return builder


def run_screen(host,loader,arms,out_dir):
    ds = loader.dataset
    examples = b1_examples(host,loader)
    ref, r = examples[0], examples[0][1]
    builder = make_builder(host,ref)
    b,o = host._forward_raw([ds[r]],builder,training=False)
    builder.commit(o,b,diagnostics=False)
    host._release_materialization(b,builder)
    save(out_dir/'fixed.json',fixed_checks(host,arms,b))
    del b,o
    rows = []
    for scope in ('online','modules'):
        # 预热 16 次/臂，正式 64 次/臂，四个固定前态均匀出现；同一前态交替 AB、BA。
        for rep in range(-4,16):
            for j,example in enumerate(examples):
                track,r,_,_ = example
                order = list(arms) if (rep + j) % 2 == 0 else list(reversed(arms))
                for index,arm in enumerate(order):
                    host.tracker.observation = arms[arm]
                    builder = make_builder(host,example)
                    events = {}
                    with ExitStack() as stack:
                        if scope == 'modules':
                            for name in ('seg_pointnet','mini_pointnet','feature_pointnet'):
                                net = getattr(arms[arm],name)
                                begin,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                                events[name] = begin,end
                                h1 = net.register_forward_pre_hook(lambda m,a,e=begin: e.record())
                                h2 = net.register_forward_hook(lambda m,a,o,e=end: e.record())
                                stack.callback(h1.remove)
                                stack.callback(h2.remove)
                        torch.cuda.synchronize()
                        resident = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        now = time.perf_counter_ns()
                        batch,out = host._forward_raw([ds[r]],builder,training=False)
                        builder.commit(out,batch,diagnostics=False)
                        host._release_materialization(batch,builder)
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter_ns()-now)/1e6
                        peak = torch.cuda.max_memory_allocated()
                    if rep >= 0:
                        row = dict(rep=rep, track=track, step=r.frame, order=index, arm=arm, scope=scope,
                                   ms=elapsed, incremental_peak_mib=(peak-resident)/2**20,
                                   probe_total_peak_mib=peak/2**20,
                                   modules_ms={name:b.elapsed_time(e) for name,(b,e) in events.items()})
                        rows.append(row)
                    del batch,out,builder
    save(out_dir/'timings.json', dict(records=rows, final_resources=resources()))


def field_trace(batch,out,i,state,commit):
    c = out.commit_decision
    mask = c.support_mask[i]
    return dict(selected=int(out.selected_index[i]), template=bool(out.local_vote.template_ready[i]),
        k0_switch=bool(out.local_vote.k0_audit['switched'][i]),
        local_wins=bool(out.local_vote.relative_gain[i] > 0),
        support_ids=sorted(batch['point_ids'][i,-1][mask].cpu().tolist()), eligible=bool(c.eligible[i]),
        supported=commit['supported'], velocity_valid=commit['trusted_velocity_valid'],
        velocity_updated=commit['trusted_velocity_updated'], search_reason=commit['search_reason'],
        untrusted_count=commit['consecutive_untrusted_outputs'], propagations=commit['consecutive_propagations'],
        accepted=out.accepted_box[i].cpu().tolist(), trusted=state.trusted[-1][0].tolist(),
        velocity=state.trusted_velocity.tolist(),
        crop_ids=hashlib.sha256(batch['point_ids'][i].cpu().contiguous().numpy().tobytes()).hexdigest())


def run_closed(host,loader,arm,scope,out_dir):
    ds = loader.dataset
    starts = panel_starts(loader)
    if scope == 'full':
        batches = loader
    elif scope == 'stream':
        # 同一预定面板，每次只跟踪一个目标，每轨均从其合法首框开始。
        batches = (ds.__getitems__([replace(r,frame=frame)]) for _,r in starts
                   for frame in range(1,ds.lengths[r.tracklet]))
    else:
        batches = (ds.__getitems__([replace(r,frame=step) for _,r in starts if step < ds.lengths[r.tracklet]])
                   for step in range(1,max(ds.lengths[r.tracklet] for _,r in starts)))
    host._evaluation_start('test')
    if scope in ('panel','stream'):
        # 八条轨迹均非 singleton；防止全量 loader 的 singleton 被加入面板分母。
        host.evaluation = make_evaluation(host.config,full=True)
    builder = host.evaluation_builder
    builder.detailed_diagnostics=True
    traces = []
    for rows in batches:
        b,o = host._forward_raw(rows,builder,training=False)
        states = [context['state'] for context in builder._pending]
        commit = builder.commit(o,b,diagnostics=True)
        host.evaluation.add_batch(rows,b,o,commit)
        for i,row in enumerate(rows):
            step = row['request'].frame
            frame = row['frames'][step]
            track = f"{int(frame['scene_id']):04d}/{int(frame['meta']['track_id'])}"
            traces.append(dict(track=track, step=step, scan=int(frame['raw_frame_id']),
                               **field_trace(b,o,i,states[i],commit[i])))
        host._release_materialization(b,builder)
    summary = host.evaluation.summary()
    assert (summary['initialization_frames'],len(traces)) == ((120,6304) if scope=='full' else (8,833))
    scored = {(r['scene_id'], int(r['track_id']), r['raw_frame_id']): r
              for r in host.evaluation.rows if not r['initialization']}
    for trace in traces:
        scene, track = trace['track'].split('/')
        row = scored[(scene, int(track), trace['scan'])]
        for key in ('success', 'precision', 'distance', 'iou', 'diagnostic_accepted_box_world',
                    'diagnostic_search_main_box_world', 'diagnostic_search_backup_box_world',
                    'diagnostic_search_backup_active', 'diagnostic_current_support'):
            trace[key] = row[key]
    save(out_dir/'score.json', {k:summary[k] for k in ('success','precision','initialization_frames','prediction_frames')})
    import gzip
    with gzip.open(out_dir/'traces.jsonl.gz','xt',encoding='utf8') as stream:
        for row in traces:
            stream.write(json.dumps(row)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope',choices=('screen','panel','full'))
    parser.add_argument('--arm', choices=('original','folded'), default='original')
    parser.add_argument('--settings',type=Path,default=SETTINGS)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    host,loader = load(args.settings,args.out)
    with torch.no_grad(), recipe_scope(host.config), isolated_evaluation_rng(host.config,'test',loader,host):
        if args.scope == 'screen':
            original = host.tracker.observation
            arms = dict(original=original,folded=folded_observation(original))
            run_screen(host,loader,arms,args.out)
        else:
            if args.arm == 'folded':
                host.tracker.observation = folded_observation(host.tracker.observation)
            run_closed(host,loader,args.arm,args.scope,args.out)


if __name__ == '__main__':
    main()
