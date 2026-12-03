"""KITTI Car Test：冻结权重，所有离线标签与审计字段在提交之后读取。"""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pytorch_lightning as pl
import torch
import yaml

from models.ct_v41 import candidate_audit_policy as policy
from models.ct_v41.config import normalize_config, recipe_scope
from models.ct_v41.data import box_array
from models.ct_v41.entry import configure_numerics
from models.ct_v41.epoch_runtime import isolated_evaluation_rng
from models.ct_v41.geometry import inside_final_boxes
from models.ct_v41.local_vote import GATE_FEATURES
from models.ct_v41.runtime import make_evaluation
from models.ct_v41.search import inside_box
from models.ct_v41.verification import _current_measurements
from models.ctseqtrackv41 import CTSEQTRACKV41
from tools.check_v41_foreground_containment import TEST_OXTS

ROOT = Path('/home/lishengjie/study/lcyu/CT-SeqTrack')
ARCHIVE = ROOT / 'artifacts/ct_checks/v41_query_profile_20261203_1437/infer/round2_C_p1_q32'
HASHES = {58:'917c36af9a6fe4908e9d50f8bbf73786051738651aae444fac74418fa7e7cf96',
          59:'655f43b2855db6386db6a7ca03681e0b1cd38ab7956b58acf02dccb3e67f1904',
          60:'47667857c633f5bf96bb323e5a134438f26b0fc0e574e966b83ad2008823673b'}
PANEL = ('0019/63','0019/42','0020/106','0020/115','0020/63','0020/78','0020/122','0020/126')


def dump(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, allow_nan=False, indent=2)


def batches(loader, scope):
    if scope == 'full':
        return loader
    ds = loader.dataset
    names = {f"{int(t[0]['scene']):04d}/{int(t[0]['track_id'])}":i
             for i,t in enumerate(ds.source.tracklet_anno_list)}
    starts = {r.tracklet:r for rows in loader.batch_sampler for r in rows if r.starts_window}
    rr = [starts[names[n]] for n in PANEL]
    return (ds.__getitems__([replace(r,frame=step) for r in rr if step < ds.lengths[r.tracklet]])
            for step in range(1,max(ds.lengths[r.tracklet] for r in rr)))


def extra(batch, out, ds, rows, contexts, records):
    pool = _current_measurements(out.observation, batch)
    inside = inside_final_boxes(pool['xyz'], out.candidates.boxes, batch['box_size'])
    arrays = dict(valid=pool['valid'], inside=inside, fg=pool['probability'], ids=pool['ids'],
                  own=batch['segmentation_labels'][:,-1], xyz=pool['xyz'], spt=out.verification.logits.sigmoid(),
                  cluster=out.local_vote.cluster, features=out.local_vote.features, dt=batch['current_dt'])
    a = {k:v.detach().cpu().numpy() for k,v in arrays.items()}
    for i,(raw,ctx,record) in enumerate(zip(rows,contexts,records)):
        valid = a['valid'][i]
        ids = a['ids'][i][valid]
        if len(np.unique(ids)) != len(ids):
            raise ValueError('physical ID duplication in evidence pool')
        xyz = a['xyz'][i][valid] + ctx['anchor'][:3]
        inside = a['inside'][i][:,valid]
        fg, own = a['fg'][i][valid], a['own'][i][valid] > .5
        other = np.zeros(len(ids),dtype=bool)
        for car in ds.other_cars_for(raw):
            other |= inside_box(xyz,car[:4],car[4:])
        # 框交叠时先归本车。other 只含数据源提供的同扫其他 Car 标注。
        neighbour = other & ~own
        d = record['diagnostic_candidates']
        shadow = {}
        for k in (0,3):
            vals = []
            for tau in (.3,.5,.7):
                use = inside[k] & (fg >= tau) & bool(d['measurement_candidate'][k])
                vals.append([int(use.sum()),int((use & own).sum()),int((use & neighbour).sum())])
            shadow[str(k)] = vals
        for v in d['measurement_trust_records']:
            selected = ids[inside[v['index']] & (fg >= policy.TAU_FG)] if v['valid'] else []
            if set(selected) != set(v['support']['raw_ids']):
                raise ValueError('passive support ID mismatch')
        frame = raw['request'].frame
        current, prev = raw['frames'][frame],raw['frames'][frame-1]
        gt_velocity = (box_array(current['3d_bbox'])[:3]-box_array(prev['3d_bbox'])[:3]) / (
            float(current['timestamp']) - float(prev['timestamp']))
        state = ctx['state']
        record['audit'] = dict(spt=a['spt'][i].tolist(),features=a['features'][i].tolist(),
            cluster_ids=ids[a['cluster'][i][valid]].tolist(), shadow=shadow,
            point_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
            velocity=state.trusted_velocity.tolist(), target_velocity_sensor=gt_velocity.tolist(),
            trusted_box=state.trusted[-1][0].tolist(), trusted_time=float(state.trusted[-1][1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epoch',type=int,choices=HASHES,required=True)
    p.add_argument('--donor',choices=('round2','k0'),default='round2')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scope',choices=('full','panel'),default='full')
    p.add_argument('--n',type=int,default=3)
    p.add_argument('--t',type=float,default=.5)
    p.add_argument('--fg',type=float,default=.5)
    p.add_argument('--rank',choices=('ridge','b3'),default='ridge')
    p.add_argument('--gain',type=float,default=0.)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    raw = json.loads((ARCHIVE/'settings.json').read_text())
    digest = HASHES[args.epoch]
    if args.donor == 'k0':
        if args.epoch != 58:
            raise ValueError('only E58 registered for the K0 training run')
        raw = yaml.safe_load((ARCHIVE.parent/'k0_e52_full_q32/session/resolved_config.yaml').read_text())
        digest = '6159cbc40a862f0e575f34b118538f83adcd07d83eb3a156cfaf0a1851b95a33'
    ckpt = Path(raw['checkpoint']).with_name(f'epoch={args.epoch:03}.ckpt')
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != digest:
        raise ValueError(ckpt)
    cfg = normalize_config(dict(raw,log_dir=None,checkpoint=str(ckpt),eval_checkpoint_epoch=args.epoch))
    assert cfg.test and cfg.eval_split == 'test' and cfg.batch_size == 16 and cfg.workers == 4
    assert cfg.v41_local_vote and cfg.v41_support_center and cfg.v41_k0_odometry and cfg.v41_foreground_containment
    configure_numerics(cfg)
    pl.seed_everything(cfg.seed,workers=True)
    saved = torch.load(ckpt,map_location='cpu',weights_only=False)
    host = CTSEQTRACKV41(cfg)
    host.load_state_dict(saved['state_dict'],strict=True)
    host.eval().cuda()
    loader = host.test_dataloader()
    ds = loader.dataset
    runtime = saved['ct_v41_runtime']
    assert ds.source.odometry.identity((19,20)) == TEST_OXTS
    assert ds.source.input_metadata_sha256 == runtime['dataset_identity']['input_metadata']['content_sha256']
    policy.configure(args.n,args.fg,args.t,args.rank,args.gain)
    gate = {k:v.detach().cpu().tolist() for k,v in host.tracker.local_gate.state_dict().items()}
    dump(args.out/'setup.json', dict(args={**vars(args),'out':str(args.out)},config=dict(cfg),hash=digest,
        gate=gate,features=GATE_FEATURES,donor_source=runtime['source'],test_oxts=TEST_OXTS,
        donor_run_git=json.loads((ckpt.parents[1]/'run_manifest.json').read_text())['git_head'],
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,input_meta=ds.source.input_metadata_sha256))
    with torch.no_grad(),recipe_scope(cfg),isolated_evaluation_rng(cfg,'test',loader,host):
        host._evaluation_start('test')
        if args.scope == 'panel':
            host.evaluation = make_evaluation(cfg,full=True)
        ev, builder = host.evaluation, host.evaluation_builder
        assert host._evaluation_full
        start = time.perf_counter()
        forward_commit_s = 0.
        iterator = iter(batches(loader,args.scope))
        while True:
            a = time.perf_counter()
            try:
                rows = next(iterator)
            except StopIteration:
                break
            batch,out = host._forward_raw(rows,builder,training=False)
            ctx = list(builder._pending)
            committed = builder.commit(out,batch,diagnostics=True)
            torch.cuda.synchronize()
            forward_commit_s += time.perf_counter()-a
            begin = len(ev.rows)
            ev.add_batch(rows,batch,out,committed)
            records = [r for r in ev.rows[begin:] if not r['initialization']]
            assert len(records) == len(rows)
            extra(batch,out,ds,rows,ctx,records)
            host._release_materialization(batch,builder)
        elapsed = time.perf_counter()-start
        metrics = ev.summary()
        result = {k:metrics[k] for k in ('prediction_frames','initialization_frames','success','precision')}
        if args.scope == 'full':
            assert (result['prediction_frames'],result['initialization_frames']) == (6304,120)
        with gzip.open(args.out/'frames.jsonl.gz','xt',compresslevel=1) as f:
            for r in ev.rows:
                f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
        dump(args.out/'score.json',dict(**result,loop_wall_s=elapsed,fetch_forward_commit_s=forward_commit_s))
        print(result,flush=True)


if __name__ == '__main__':
    main()

