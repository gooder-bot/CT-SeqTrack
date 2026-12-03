"""一次性 E59 工程窗口。重用正式 Lightning 主辅事务，完整提交后停止。"""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.ct_v41 import entry, runtime
from models.ct_v41.attention import validate_fa_runtime
from models.ct_v41.config import normalize_config, recipe_scope
from models.ct_v41.history_augmentation import HistoryAugmentation
from models.ct_v41.local_prefix import LocalPrefixBank
from models.ct_v41.monitoring import AppendCSVLogger, EpochProgress
from models.ctseqtrackv41 import CTSEQTRACKV41
from tools import benchmark_v41_training as bench
from tools.check_v41_foreground_containment import RUN, E58


def digest(value):
    h = hashlib.sha256()
    def add(v):
        if torch.is_tensor(v):
            v = v.detach().cpu().contiguous().numpy()
        if isinstance(v, np.ndarray):
            h.update(repr((v.dtype.str, v.shape)).encode())
            h.update(v.tobytes())
        elif isinstance(v, dict):
            for key in sorted(v, key=str):
                h.update(repr(key).encode())
                add(v[key])
        elif isinstance(v, (list, tuple)):
            for item in v:
                add(item)
        elif hasattr(v, '__dataclass_fields__'):
            add(vars(v))
        else:
            h.update(repr(v).encode())
    add(value)
    return h.hexdigest()


def write(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def flags(arm):
    return dict(foreach=arm == 'foreach', fused=arm == 'fused')


def select_backend(opt, arm):
    # 2.0.1 的 load_state_dict 会覆盖 implementation flags；fused 所需 step 在 CUDA。
    opt.defaults.update(flags(arm))
    for group in opt.param_groups:
        group.update(flags(arm))
        for param in group['params']:
            if param in opt.state:
                step = opt.state[param]['step']
                opt.state[param]['step'] = step.to(param.device if arm == 'fused' else 'cpu')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['original', 'foreach', 'fused'], required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--source-assets', type=Path, default=Path.home()/'study/lcyu/CT-SeqTrack')
    parser.add_argument('--warm', type=int, default=10)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.warm < 0 or args.steps + args.warm > 100:
        parser.error('short window must contain 1–100 updates')
    if not args.audit and args.warm < 1:
        parser.error('throughput measurement requires a positive warmup')
    os.chdir(ROOT)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    top = args.source_assets.resolve()
    assets = top/'artifacts/ct_checks'
    ck = top/'output'/RUN/'formal_checkpoints/epoch=058.ckpt'
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == E58
    saved = torch.load(ck, map_location='cpu', weights_only=False)
    rt = saved['ct_v41_runtime']
    assert rt['completed_epoch'] == 58 and rt['epoch_complete'] and rt['auxiliary']['complete']
    cfg = normalize_config(dict(saved['hyper_parameters']['config'], path='/home/lishengjie/data/cxtrack/training',
        devices=int(os.environ['CUDA_VISIBLE_DEVICES']), test=False, log_dir=str(out),
        v41_history_bank=str(assets/'v41-test-pair-ready-odnbYGul/artifacts/ct_checks/v41_history_pair/history_e57.json'),
        v41_local_prefix_bank=str(assets/'20261128_ideas_review/uniform_e60.sqlite'),
        v41_q0_replay_manifest=str(assets/'20261128_ideas_review/q0_prefixes.json'),
        v41_foreground_containment=True, v41_k0_odometry=True,
        v41_oxts_path=str(assets/'20261130_k_mechanism_F9fu4zas/run2/data_tracking_oxts.zip')))
    entry.apply_device_selection(cfg)
    entry.configure_numerics(cfg)
    fa = validate_fa_runtime()
    pl.seed_everything(cfg.seed, workers=True)
    identity = runtime.dataset_identity(cfg)
    for key in ('input_metadata', 'dataset_manifest'):
        assert identity[key] == rt['dataset_identity'][key]
    runtime.validate_auxiliary_payload(rt['auxiliary'], cfg, rt['sampler'])
    historical = dict(model=digest(saved['state_dict']), optimizer=digest(saved['optimizer_states'][0]),
                      scheduler=digest(saved['lr_schedulers'][0]), rng=digest(rt['rng']))
    source = entry.source_identity()['sha256']
    assert source == '263f05e72a39b442aaa3ebd6fee809fc17c8e5b3089b2d665fef6c3e58b5024b'
    groups = [{k:len(v) if k=='params' else v for k,v in g.items()} for g in saved['optimizer_states'][0]['param_groups']]
    report = dict(arm=args.arm, checkpoint_sha256=E58, initial=historical, source=source,
        checkpoint_source=rt['source']['sha256'], config=dict(cfg), original_param_groups=groups,
        scheduler=saved['lr_schedulers'][0], cuda=torch.version.cuda, torch=str(torch.__version__),
        fa=fa, physical_gpu=cfg.devices, device=torch.cuda.get_device_name(), input_bank_sha256={key:rt[key]
            for key in ('local_prefix_sha256','history_bank_sha256','q0_replay_manifest_sha256')})

    class Host(CTSEQTRACKV41):
        def configure_optimizers(self):
            adam = torch.optim.Adam
            def selected(*a, **kw):
                return adam(*a, **dict(kw, **flags(args.arm)))
            with patch.object(torch.optim, 'Adam', selected):
                return super().configure_optimizers()

        def on_load_checkpoint(self, checkpoint):
            # 工程副本用历史 E58 的成熟状态，显式核对 donor；正式 resume 入口不变。
            payload = checkpoint['ct_v41_runtime']
            assert digest(payload) == digest(rt)
            self.run_id = payload['run_id']
            self._completed_epoch = payload['completed_epoch']
            self._pending_rng = payload['rng']
            self._resume_sampler = payload['sampler']
            self._resume_auxiliary = self._last_auxiliary_audit = payload['auxiliary']
            for key in ('local_prefix_sha256','history_bank_sha256','q0_replay_manifest_sha256'):
                setattr(self, key, payload[key])

        def on_train_epoch_start(self):
            opt = self.trainer.optimizers[0]
            assert self.current_epoch == 58 and digest(self.state_dict()) == historical['model']
            assert digest(opt.state_dict()) == historical['optimizer']
            scheduler = self.trainer.lr_scheduler_configs[0].scheduler
            assert digest(scheduler.state_dict()) == historical['scheduler']
            select_backend(opt, args.arm)
            super().on_train_epoch_start()
            assert self._loaders['train'].batch_sampler.epoch == 58 and self._full_epoch_diagnostics
            report['start_rng_after_loader_setup'] = digest(runtime.capture_rng_state())

    host = Host(cfg)
    host.train_builder.history_bank = HistoryAugmentation.load(cfg.v41_history_bank)
    host.train_builder.local_prefix_bank = LocalPrefixBank(cfg.v41_local_prefix_bank)
    assert host.train_builder.history_bank.sha256 == rt['history_bank_sha256']
    assert host.train_builder.local_prefix_bank.sha256 == rt['local_prefix_sha256']
    assert entry.replay_manifest_hash(cfg) == rt['q0_replay_manifest_sha256']
    del saved
    logger = AppendCSVLogger(out)
    trainer = pl.Trainer(default_root_dir=str(out), max_epochs=cfg.epoch, accelerator=cfg.accelerator,
        devices=cfg.trainer_devices, precision=cfg.precision, inference_mode=False, deterministic=True, benchmark=False,
        logger=[logger], callbacks=[EpochProgress(cfg, logger), LearningRateMonitor(logging_interval='epoch')],
        enable_checkpointing=False, reload_dataloaders_every_n_epochs=1, check_val_every_n_epoch=1,
        val_check_interval=1., num_sanity_val_steps=0, accumulate_grad_batches=1, gradient_clip_val=0.,
        log_every_n_steps=cfg.log_every_n_steps, limit_val_batches=0, enable_progress_bar=False, enable_model_summary=False)
    calls = Counter()
    step_events = []
    clock = {}
    class Done(Exception): pass
    loop = trainer.fit_loop.epoch_loop
    original = loop.on_advance_end

    def after_step(*a, **kw):
        result = original(*a, **kw)
        n = host._epoch_steps
        if args.audit:
            audit.after(n, host, trainer.optimizers[0])
        if n == args.warm and not args.audit:
            clock['start'] = bench.counts(host)
            step_events.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            clock['t'] = time.perf_counter()
        if n == args.warm + args.steps:
            torch.cuda.synchronize()
            if not args.audit:
                report.update(wall_s=time.perf_counter()-clock['t'], warm=args.warm, steps=args.steps,
                    counts_begin=clock['start'], counts_end=bench.counts(host), optimizer_device_ms=[
                        start.elapsed_time(end) for start,end,_ in step_events],
                    optimizer_host_ms=[h for _,_,h in step_events], peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())
                assert len(step_events) == args.steps
                main_sampler = host._loaders['train'].batch_sampler
                idx = [i for i in host._auxiliary_insertions if args.warm <= i < n]
                assert idx
                report.update(main_plan=bench.workload_digest(main_sampler,args.warm,args.steps),
                    aux_indices=idx, aux_plan=bench.workload_digest(host._loaders['auxiliary'].batch_sampler,
                    clock['start'][2],len(idx)))
            report.update(dispatch=dict(calls), updates=n, global_end=int(trainer.global_step))
            assert len(calls) == 1 and sum(calls.values()) == n
            write(out/'measurement.json', report)
            raise Done()
        return result

    def observe(fn, name):
        @wraps(fn)
        def counted(*a, **kw):
            calls[name] += 1
            if args.audit:
                return fn(*a, **kw)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            begin = time.perf_counter()
            value = fn(*a, **kw)
            host_ms = 1000 * (time.perf_counter() - begin)
            end.record()
            step_events.append((start, end, host_ms))
            return value
        return counted

    loop.on_advance_end = after_step
    with ExitStack() as stack, recipe_scope(cfg):
        if args.audit:
            from train_audit import Audit
            audit = Audit(out, args.arm, digest)
            audit.install(stack, host)
        mod = importlib.import_module('torch.optim.adam')
        for name in ('_single_tensor_adam','_multi_tensor_adam','_fused_adam'):
            stack.enter_context(patch.object(mod, name, observe(getattr(mod,name), name)))
        try:
            trainer.fit(host, ckpt_path=str(ck))
        except Done:
            pass
    assert (out/'measurement.json').is_file()


if __name__ == '__main__':
    main()
