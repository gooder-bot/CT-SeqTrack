"""单份冻结 checkpoint 的 KITTI Car Test 递推与写入后审计。"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml

from experiments.v41_lowcost_20261203.a.fold import folded_observation
from models.ct_v41.attention import EfficientAttention, validate_fa_runtime
from models.ct_v41.config import normalize_config, recipe_scope
from models.ct_v41.entry import configure_numerics, source_identity
from models.ct_v41.epoch_runtime import isolated_evaluation_rng
from models.ctseqtrackv41 import CTSEQTRACKV41
from tools.check_v41_foreground_containment import TEST_OXTS


ROOT = Path('/home/lishengjie/study/lcyu/CT-SeqTrack')
ARCHIVE = ROOT/'artifacts/ct_checks/v41_query_profile_20261203_1437/infer'
SOURCE = '263f05e72a39b442aaa3ebd6fee809fc17c8e5b3089b2d665fef6c3e58b5024b'
CASES = {
    'round2_e59': ('round2_e59_full_q32', '655f43b2855db6386db6a7ca03681e0b1cd38ab7956b58acf02dccb3e67f1904', 59, True),
    'k0_e52': ('k0_e52_full_q32', '2066c290fc586626c58b612592c75889a3226031bcfc9a0abe5393d099afe30a', 52, True),
    'k0_e58': ('current_full_q32', '6159cbc40a862f0e575f34b118538f83adcd07d83eb3a156cfaf0a1851b95a33', 58, True),
    'six_e63': ('six_e63_full_q32', 'd7ca6cf4607483753ecb96aaa37ec1d7cd78b001dc7f01e9c577ef69289ae7da', 63, False),
}


def dump(p, x):
    with p.open('x') as f:
        json.dump(x, f, indent=2, allow_nan=False)


def load(case, archived):
    folder, sha, epoch, k0 = CASES[case]
    archive = archived/folder
    settings = archive/'settings.json' if (archive/'settings.json').is_file() else archive/'session/resolved_config.yaml'
    parse = json.loads if settings.suffix=='.json' else yaml.safe_load
    cfg = normalize_config(dict(parse(settings.read_text()), log_dir=None, devices=None))
    ck = Path(cfg.checkpoint)
    receipt = json.loads((archive/'receipt.json').read_text())
    assert receipt['query']==32 and receipt['sha256']==sha and hashlib.sha256(ck.read_bytes()).hexdigest()==sha
    assert cfg.eval_split=='test' and cfg.test and cfg.eval_checkpoint_epoch==epoch and cfg.batch_size==16
    assert cfg.v41_foreground_containment and cfg.v41_local_vote and cfg.v41_k0_odometry==k0
    assert source_identity()['sha256']==SOURCE and cfg.v41_attention_backend=='fa2_varlen'
    configure_numerics(cfg)
    pl.seed_everything(cfg.seed, workers=True)
    saved = torch.load(ck, map_location='cpu', weights_only=False)
    assert saved['ct_v41_runtime']['completed_epoch']==epoch
    host = CTSEQTRACKV41(cfg)
    host.load_state_dict(saved['state_dict'], strict=True)
    host._completed_epoch = epoch
    host.run_id = saved['ct_v41_runtime']['run_id']
    host.eval().cuda()
    loader = host.test_dataloader()
    assert loader.dataset.source.input_metadata_sha256==saved['ct_v41_runtime']['dataset_identity']['input_metadata']['content_sha256']
    if k0:
        assert loader.dataset.source.odometry.identity((19,20))==TEST_OXTS
    return cfg, host, loader, dict(config=dict(cfg), source_sha256=SOURCE, checkpoint_sha256=sha,
        train_source_sha256=saved['ct_v41_runtime']['source']['sha256'], archived=str(archive),
        archived_config_sha256=hashlib.sha256(settings.read_bytes()).hexdigest(),
        archive_score={k:receipt[k] for k in ('success','precision')}, physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        pid=os.getpid(), torch=str(torch.__version__), cuda=torch.version.cuda, fa2=validate_fa_runtime())


def collect(builder, current):
    original = builder.commit
    def commit(out, batch, **kwargs):
        contexts = tuple(builder._pending)
        records = original(out,batch,**kwargs)
        decisions = out.commit_decision
        chosen = out.selected_index.detach().cpu().tolist()
        support = decisions.support_mask.detach().cpu().numpy()
        ids = batch['point_ids'].detach().cpu().numpy()
        for i,c in enumerate(contexts):
            r, state = c['row']['request'], c['state']
            f = c['row']['frames'][r.frame]
            key = (str(f['scene_id']),int(f['meta']['track_id']),int(f['raw_frame_id']))
            assert key not in current
            current[key] = dict(selected=chosen[i], accepted=state.boxes[r.frame].tolist(),
                support=sorted(ids[i,-1,support[i]].tolist()), written=bool(state.previous_measurement_eligible),
                trusted=state.trusted[-1][0].tolist(), velocity=state.trusted_velocity.tolist(),
                velocity_valid=bool(state.trusted_velocity_valid),
                velocity_updated=bool(state.last_velocity_update_time==c['timestamp']),
                search=str(c['search_plan'].reason), sampled=hashlib.sha256(ids[i].tobytes()).hexdigest())
        return records
    builder.commit = commit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', required=True, choices=CASES)
    p.add_argument('--arm', required=True, choices=('original','folded'))
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--archive', default=ARCHIVE,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cfg,host,loader,meta=load(args.case,args.archive)
    if args.arm=='folded':
        host.tracker.observation=folded_observation(host.tracker.observation)
    meta.update(case=args.case,arm=args.arm)
    dump(args.out/'setup.json',meta)
    pending, seen = {}, set()
    counts = [0,0]
    with gzip.open(args.out/'frames.jsonl.gz','xt',compresslevel=1) as stream:
        def write(r):
            key=(str(r['scene_id']),int(r['track_id']),int(r['raw_frame_id']))
            assert key not in seen and key[0] in ('0019','0020')
            seen.add(key)
            init=bool(r['initialization'])
            counts[int(not init)]+=1
            extra={} if init else pending.pop(key)
            if not init: assert extra['selected']==r['selected_index']
            row=dict(track=f'{key[0]}/{key[1]}',scan=key[2],step=r['frame'],init=init,
                **{k:r[k] for k in ('success','precision','distance','iou')},**extra)
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        host._write_evaluation_row=write
        with torch.no_grad(), recipe_scope(cfg), isolated_evaluation_rng(cfg,'test',loader,host):
            host._evaluation_start('test')
            collect(host.evaluation_builder,pending)
            for batch in loader:
                host._evaluation_step(batch)
            result=host.evaluation.summary()
    assert not pending and counts==[120,6304]
    score={k:result[k] for k in ('success','precision')}
    if args.arm=='original' and score!=meta['archive_score']:
        raise ValueError(f'original Test differs from archive: {score} vs {meta["archive_score"]}')
    calls=sum(m.kernel_calls for m in host.modules() if isinstance(m,EfficientAttention))
    assert calls>0
    dump(args.out/'score.json',dict(**score,initializations=counts[0],predictions=counts[1],fa_calls=calls))
    print(args.case,args.arm,score,flush=True)


if __name__=='__main__':
    main()
