"""冻结 epoch 边界，训练集连续更新，导出更新后可独立评估的 CPU state_dict。"""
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'experiments/v41_lowcost_20261203/b'))
from adam_window import (CTSEQTRACKV41, EpochProgress, AppendCSVLogger, LearningRateMonitor,
    LocalPrefixBank, HistoryAugmentation, bench, digest, entry, normalize_config, pl,
    recipe_scope, runtime, select_backend, torch, validate_fa_runtime, write)
from train_audit import Audit


K0 = '20261130-v41-support-center-6pt-k0-odom-kitti-lr1e-4-step20-gamma01-80ep-gpu1'
SIX = '20261130-v41-support-center-6pt-kitti-lr1e-4-step20-gamma01-80ep-gpu0'
ROUND2 = '20261128-v41-support-center-kitti-lr1e-4-step20-gamma01-gpu1-round2'
SOURCE = '263f05e72a39b442aaa3ebd6fee809fc17c8e5b3089b2d665fef6c3e58b5024b'
DONORS = {
    'round2_e58': (ROUND2,58,'917c36af9a6fe4908e9d50f8bbf73786051738651aae444fac74418fa7e7cf96'),
    'k0_e10': (K0,10,'a68be60a3720db3403a67c117df41a939ef57373a8fc356ddd1798bebe83869f'),
    'k0_e30': (K0,30,'f77062f28196f0916253891bbc73beea6c664ddfa2f6e2538ab38b48f219c140'),
    'k0_e52': (K0,52,'2066c290fc586626c58b612592c75889a3226031bcfc9a0abe5393d099afe30a'),
    'six_e63': (SIX,63,'d7ca6cf4607483753ecb96aaa37ec1d7cd78b001dc7f01e9c577ef69289ae7da'),
}


class HashAudit(Audit):
    """复用已审计的真实损失/提交/梯度观测点，逐字段组保存内容 SHA256。"""
    def snapshot(self, n, host, optimizer):
        parameters = dict(host.named_parameters())
        self.record('parameters',parameters)
        self.record('all_buffers', dict(host.named_buffers()))
        for name in ('exp_avg','exp_avg_sq','step'):
            self.record('adam/'+name,{k:optimizer.state[p][name] for k,p in parameters.items() if p in optimizer.state})
        row = dict(step=n, endpoints=self.rows, loss=float(self.fields['combined_loss']['value']),
                   groups={k:digest(v) for k,v in self.fields.items()},
                   end_rng=digest(runtime.capture_rng_state()))
        with (self.out/'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        self.fields.clear()
        self.rows.clear()


def main(args):
    os.chdir(ROOT)
    out = args.out.resolve()
    run, epoch, ck_sha = DONORS[args.donor]
    top = args.source_assets.resolve()
    assets = top/'artifacts/ct_checks'
    ck = top/'output'/run/'formal_checkpoints'/f'epoch={epoch:03d}.ckpt'
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == ck_sha
    assert entry.source_identity()['sha256'] == SOURCE
    saved = torch.load(ck,map_location='cpu',weights_only=False)
    rt = saved['ct_v41_runtime']
    assert rt['completed_epoch'] == epoch and rt['epoch_complete'] and rt['auxiliary']['complete']
    cfg = normalize_config(dict(saved['hyper_parameters']['config'], path='/home/lishengjie/data/cxtrack/training',
        devices=int(os.environ['CUDA_VISIBLE_DEVICES']), test=False, log_dir=str(out),
        v41_history_bank=str(assets/'v41-test-pair-ready-odnbYGul/artifacts/ct_checks/v41_history_pair/history_e57.json'),
        v41_local_prefix_bank=str(assets/'20261128_ideas_review/uniform_e60.sqlite'),
        v41_q0_replay_manifest=str(assets/'20261128_ideas_review/q0_prefixes.json'),
        v41_foreground_containment=True, v41_k0_odometry=run!=SIX,
        v41_oxts_path=str(assets/'20261130_k_mechanism_F9fu4zas/run2/data_tracking_oxts.zip') if run!=SIX else None))
    entry.apply_device_selection(cfg)
    entry.configure_numerics(cfg)
    fa=validate_fa_runtime()
    pl.seed_everything(cfg.seed, workers=True)
    native = rt['source']['sha256'] == SOURCE
    actual_input = runtime.dataset_identity(cfg)
    for k,v in rt['dataset_identity'].items():
        assert actual_input[k] == v, k
    runtime.validate_auxiliary_payload(rt['auxiliary'],cfg,rt['sampler'])
    initial = dict(model=digest(saved['state_dict']), optimizer=digest(saved['optimizer_states'][0]),
                   scheduler=digest(saved['lr_schedulers'][0]), rng=digest(rt['rng']))
    out.mkdir(parents=True,exist_ok=False)
    group, = saved['optimizer_states'][0]['param_groups']
    warm=10 if args.timing_only else 0
    total=warm+args.steps
    report=dict(donor=args.donor, donor_epoch=epoch, donor_checkpoint=str(ck),donor_checkpoint_sha256=ck_sha,
        arm=args.arm, completed_updates=total,eval_epoch=epoch+1, source_sha256=SOURCE,
        donor_source_sha256=rt['source']['sha256'], native=native, config=dict(cfg), initial=initial,
        parameter_group={k:(len(v) if k=='params' else v) for k,v in group.items()},
        scheduler=saved['lr_schedulers'][0], fa=fa, gpu=cfg.devices, torch=str(torch.__version__),
        sampler_start=digest(rt['sampler']), auxiliary_start=digest(rt['auxiliary']), input_hash=actual_input,
        version='ct_v41_score_window_v1')
    write(out/'start.json',report)
    del saved

    class Host(CTSEQTRACKV41):
        def on_load_checkpoint(self, checkpoint):
            if native:
                return super().on_load_checkpoint(checkpoint)
            # 历史 round2 使用已复核的高分执行配置。完整恢复 epoch 边界和两流状态。
            payload = checkpoint['ct_v41_runtime']
            assert digest(payload)==digest(rt) and args.donor=='round2_e58'
            self.run_id, self._completed_epoch = payload['run_id'], epoch
            self._pending_rng, self._resume_sampler = payload['rng'],payload['sampler']
            self._resume_auxiliary = self._last_auxiliary_audit = payload['auxiliary']
            for key in ('local_prefix_sha256','history_bank_sha256','q0_replay_manifest_sha256'):
                setattr(self,key,payload[key])

        def on_train_epoch_start(self):
            optimizer, = self.trainer.optimizers
            assert self.current_epoch==epoch and digest(self.state_dict())==initial['model']
            assert digest(optimizer.state_dict())==initial['optimizer']
            assert digest(self.trainer.lr_scheduler_configs[0].scheduler.state_dict())==initial['scheduler']
            select_backend(optimizer,args.arm)
            super().on_train_epoch_start()
            assert self._loaders['train'].batch_sampler.epoch==epoch
            report['resume_rng_after_loader_setup']=digest(runtime.capture_rng_state())

    host=Host(cfg)
    host.train_builder.history_bank=HistoryAugmentation.load(cfg.v41_history_bank)
    host.train_builder.local_prefix_bank=LocalPrefixBank(cfg.v41_local_prefix_bank)
    assert host.train_builder.history_bank.sha256 == rt['history_bank_sha256']
    assert host.train_builder.local_prefix_bank.sha256 == rt['local_prefix_sha256']
    assert entry.replay_manifest_hash(cfg)==rt['q0_replay_manifest_sha256']
    logger=AppendCSVLogger(out)
    trainer=pl.Trainer(default_root_dir=str(out),max_epochs=cfg.epoch,accelerator=cfg.accelerator,
        devices=cfg.trainer_devices,precision=cfg.precision,inference_mode=False,deterministic=True,benchmark=False,
        logger=[logger],callbacks=[EpochProgress(cfg,logger),LearningRateMonitor(logging_interval='epoch')],
        enable_checkpointing=False,reload_dataloaders_every_n_epochs=1,check_val_every_n_epoch=1,
        val_check_interval=1.,num_sanity_val_steps=0,accumulate_grad_batches=1,gradient_clip_val=0.,
        log_every_n_steps=cfg.log_every_n_steps,limit_val_batches=0,enable_progress_bar=False,enable_model_summary=False)

    class Done(Exception):
        pass

    calls=Counter()
    events=[]
    clock={}
    audit=HashAudit(out,args.arm,digest)
    loop=trainer.fit_loop.epoch_loop
    finished=loop.on_advance_end
    def after_step(*a,**kw):
        result=finished(*a,**kw)
        n=host._epoch_steps
        opt,=trainer.optimizers
        if args.timing_only:
            if n==warm:
                events.clear()
                clock['counts']=bench.counts(host)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                clock['start_unix']=time.time()
                clock['t']=time.perf_counter()
        else:
            audit.snapshot(n,host,opt)
        if n==total:
            expected='_multi_tensor_adam' if args.arm=='foreach' else '_single_tensor_adam'
            assert calls=={expected:n}
            counts=bench.counts(host)
            assert counts[0]==n and counts[1]==n*cfg.batch_size and counts[2]>0 and counts[3]>0
            if args.timing_only:
                torch.cuda.synchronize()
                wall=time.perf_counter()-clock['t']
                end_unix=time.time()
                assert len(events)==args.steps
                inserts=[i for i in host._auxiliary_insertions if warm<=i<n]
                assert inserts
                report.update(timing_only=True,warm=warm,measured=args.steps,wall_s=wall,pid=os.getpid(),
                    start_epoch_s=clock['start_unix'],end_epoch_s=end_unix,actual_lr=opt.param_groups[0]['lr'],
                    step_stream_ms=[s.elapsed_time(e) for s,e,_ in events],
                    step_cpu_ms=[cpu_ms for _,_,cpu_ms in events],dispatch=dict(calls),
                    counts_begin=clock['counts'],counts_end=counts,
                    main_plan=bench.workload_digest(host._loaders['train'].batch_sampler,warm,args.steps),
                    aux_plan=bench.workload_digest(host._loaders['auxiliary'].batch_sampler,clock['counts'][2],len(inserts)),
                    aux_insertions=inserts, peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())
                write(out/'measurement.json',report)
                raise Done()
            state={k:v.detach().cpu().clone() for k,v in host.state_dict().items()}
            assert all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point())
            report.update(dispatch=dict(calls), model_state_digest=digest(state),
                counts=counts, final_rng=digest(runtime.capture_rng_state()),param_keys=len(list(host.parameters())),
                state_keys=len(state), actual_lr=opt.param_groups[0]['lr'],
                model_changed_from_donor=digest(state)!=initial['model'], global_step=int(trainer.global_step))
            assert report['model_changed_from_donor']
            torch.save(dict(state_dict=state, **report),out/'pending.pt')
            (out/'pending.pt').rename(out/'updated.pt')
            write(out/'measurement.json',report)
            raise Done()
        return result

    def counted(fn,name):
        @wraps(fn)
        def wrapper(*a,**kw):
            calls[name]+=1
            if not args.timing_only:
                return fn(*a,**kw)
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            begin=time.perf_counter()
            value=fn(*a,**kw)
            dt_ms=(time.perf_counter()-begin)*1000.
            end.record()
            events.append((start,end,dt_ms))
            return value
        return wrapper

    loop.on_advance_end=after_step
    with ExitStack() as stack,recipe_scope(cfg):
        if not args.timing_only:
            audit.install(stack,host)
        mod=importlib.import_module('torch.optim.adam')
        for name in ('_single_tensor_adam','_multi_tensor_adam','_fused_adam'):
            stack.enter_context(patch.object(mod,name,counted(getattr(mod,name),name)))
        try:
            trainer.fit(host,ckpt_path=str(ck))
        except Done:
            pass
    assert (out/'measurement.json').exists()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--donor',choices=tuple(DONORS), required=True)
    p.add_argument('--arm',choices=('original','foreach'), required=True)
    p.add_argument('--steps',type=int,choices=range(32,101),default=50)
    p.add_argument('--timing-only',action='store_true',help='预热10次，关闭逐步审计，计连续训练窗')
    p.add_argument('--source-assets',type=Path,default=Path.home()/'study/lcyu/CT-SeqTrack')
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
