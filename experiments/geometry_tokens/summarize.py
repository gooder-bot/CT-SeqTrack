"""独立从逐帧 CSV 与逐步日志重算 E58 因子对照。支持未完成的预算，缺组留空。"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles


BOX_METRICS = [f'{box}_{field}' for box in ('coarse', 'raw_q0', 'best', 'final')
               for field in ('iou', 'error_m')]
FRAME_METRICS = ['success', 'precision', *BOX_METRICS]
EFFECT_METRICS = [*FRAME_METRICS, 'bad_supply_pct', 'fg_pct', 'winner_pct', 'reader_pct',
                  'empty_pct', 'top4_pct', 'mean_radius_m']
CONTRASTS = {
    'continue': {'A1': 1, 'A0': -1},
    'share': {'A2': 1, 'A1': -1},
    'space': {'A3': 1, 'A1': -1},
    'combined': {'A4': 1, 'A1': -1},
    'space_given_share': {'A4': 1, 'A2': -1},
    'share_given_space': {'A4': 1, 'A3': -1},
    'interaction': {'A4': 1, 'A3': -1, 'A2': -1, 'A1': 1},
}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write_table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def rate(numerator, denominator):
    return 100*numerator/denominator if denominator else None


def load_rows(path):
    frames = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row.pop('track'), int(row.pop('step')), int(row.pop('scan')))
            if key in frames:
                raise ValueError(f'duplicate frame {key} in {path}')
            values = {k: float(v) for k, v in row.items() if v != ''}
            if not all(math.isfinite(x) for x in values.values()):
                raise ValueError(f'nonfinite metric for {key} in {path}')
            frames[key] = values
    if not frames:
        raise ValueError(f'empty evaluation file {path}')
    return frames


def aggregate(frames, mode, n_init=None):
    rows = list(frames.values())
    n = len(rows)
    if n_init is None:
        n_init = len({k[0] for k in frames}) if mode == 'closed' else 0
    sums = lambda field: sum(row[field] for row in rows)
    stats = {'pred': n, 'init': n_init}
    for field in FRAME_METRICS:
        stats[field] = ((100*n_init + sums(field))/(n_init+n)
                        if field in ('success','precision') else sums(field)/n if n else None)
    for source, prefix in [('target_points',''),('crop_gt_points','crop_'),('raw_gt_points','raw_')]:
        visible = [r for r in rows if r[source] > 0]
        failures = sum(r['best_iou'] < .5 for r in visible)
        stats[prefix+'visible_frames'] = len(visible)
        stats[prefix+'bad_supply_frames'] = failures
        stats[prefix+'bad_supply_pct'] = rate(failures,len(visible))
    for src, dest in [('target_fg','fg'), ('target_pool_winners','winner'),
                      ('target_reader','reader'), ('target_fg_reader','fg_reader'),
                      ('target_top4_mass','top4')]:
        stats[dest+'_count'] = int(sums(src))
        stats[dest+'_pct'] = rate(sums(src), sums('target_points'))
    stats['raw_target_points'] = int(sums('raw_gt_points'))
    stats['crop_target_points'] = int(sums('crop_gt_points'))
    stats['target_points'] = int(sums('target_points'))
    stats['target_token_total'] = int(sums('target_tokens'))
    stats['winner_token_total'] = int(sums('target_winner_tokens'))
    stats['target_tokens_per_visible'] = (sums('target_tokens')/stats['visible_frames']
                                          if stats['visible_frames'] else None)
    stats['empty_pct'] = rate(sums('empty_tokens'), sums('token_capacity'))
    stats['mean_radius_m'] = (sums('radius_sum_m') / sums('current_points')
                              if sums('current_points') else None)
    return stats


def track_names(frames, scope):
    names = {k[0] for k in frames}
    # 固定 KITTI Test 0020/94 仅有合法首帧；全量预测 CSV 无该轨迹的预测行。
    if scope == 'full':
        names.add('0020/94')
        if len(names) != 120:
            raise ValueError('incomplete full Test track population')
    return sorted(names)


def differences(values, terms):
    def effect(k):
        if any(values[arm][k] is None for arm in terms):
            return None
        return sum(coef*values[arm][k] for arm, coef in terms.items())
    return {k: effect(k) for k in EFFECT_METRICS}


def dataset_key(meta):
    cfg = meta['config']
    return (meta['checkpoint_sha256'], meta['source_sha256'], meta['oxts_sha256'],
            meta['input_metadata']['content_sha256'], meta['seed'], cfg['v41_k0_odometry'],
            cfg['v41_foreground_containment'], cfg['batch_size'], cfg['precision'])


def evaluate_receipts(root, tables, audit):
    groups = defaultdict(dict)
    setups = {}
    for path in sorted(root.rglob('identity.json')):
        meta = read(path)
        if meta.get('split') != 'Test' or 'training_seed' not in meta:
            continue
        arm, scope, step = meta['arm'], meta['scope'], meta['step']
        for mode in ('closed','paired'):
            file = path.parent/(mode+'_frames.csv')
            if not file.exists():
                continue
            frames = load_rows(file)
            native = read(path.parent/(mode+'.json'))
            names = track_names(frames,scope)
            summary = aggregate(frames,mode,len(names) if mode == 'closed' else 0)
            for k in FRAME_METRICS:
                if not math.isclose(summary[k], native[k], abs_tol=1e-7, rel_tol=1e-9):
                    raise ValueError(f'{k} disagrees with {file}')
            if native['predictions'] != len(frames) or native['first_frame_initializations'] != summary['init']:
                raise ValueError(f'frame coverage disagrees with {file}')
            # 200 步筛查和 800 步密集复核可共用目录。依据真实 scan 清单区分基线。
            signature = hashlib.sha256(json.dumps(sorted(frames),separators=(',',':')).encode()).hexdigest()
            key = (scope, mode, step, meta['training_seed'], signature)
            if arm in groups[key]:
                if setups[key,arm] != dataset_key(meta) or frames != groups[key][arm]:
                    raise ValueError(f'differing repeated receipts for {key} {arm} under {root}')
                audit.setdefault('identical_repeats',[]).append(str(file.relative_to(root)))
                continue
            groups[key][arm] = frames
            setups[key,arm] = dataset_key(meta)
            info = dict(scope=scope,mode=mode,panel_sha256=signature,updates=step,
                        training_seed=meta['training_seed'],arm=arm)
            tables['arm_metrics'].append(dict(info, parameters=meta['parameter_count'], **summary))
            for track in names:
                sample = {k:v for k,v in frames.items() if k[0] == track}
                tables['track_metrics'].append(dict(info,track=track,**aggregate(sample,mode,int(mode=='closed'))))
            audit['frame_files'].append(str(file.relative_to(root)))
    for key, arms in groups.items():
        scope, mode, step, seed, signature = key
        if step == 0:
            continue
        frozen = [k for k in groups if k[:3] == (scope,mode,0) and k[4] == signature and 'A0' in groups[k]
                  and setups[k,'A0'] == setups[key,next(iter(arms))]]
        if len(frozen) == 1:
            arms['A0'] = groups[frozen[0]]['A0']
        ids = set(next(iter(arms.values())))
        for arm, frames in arms.items():
            if set(frames) != ids:
                raise ValueError(f'unmatched frames at {key}, {arm}')
        configurations = {setups[key,a] for a in arms if a != 'A0'}
        if len(configurations) != 1:
            raise ValueError(f'evaluation runtime mismatch {key}')
        if mode == 'paired':
            reference = next(iter(arms.values()))
            for arm,frames in arms.items():
                for k in ids:
                    if any(frames[k][f] != reference[k][f] for f in
                           ('current_points','raw_gt_points','crop_gt_points','target_points','token_capacity')):
                        raise ValueError(f'fixed point-pool counts differ at {key}, {arm}, {k}')
        info = dict(scope=scope,mode=mode,panel_sha256=signature,updates=step,training_seed=seed)
        tracks = track_names(ids,scope)
        scores = {a:aggregate(rows,mode,len(tracks) if mode == 'closed' else 0) for a,rows in arms.items()}
        split_scores = {t:{a:aggregate({k:v for k,v in rows.items() if k[0] == t},mode,int(mode=='closed'))
                           for a,rows in arms.items()} for t in tracks}
        # S/P 的剔除单轨范围反映对面板构成的敏感性，不把相关帧当独立重复。
        for label, terms in CONTRASTS.items():
            if not terms.keys() <= arms.keys():
                continue
            overall = dict(info, contrast=label, **differences(scores,terms))
            dropped = defaultdict(list)
            for track in tracks:
                per_track = differences(split_scores[track],terms)
                tables['track_contrasts'].append(dict(info,track=track,contrast=label,**per_track))
                for field in ('success','precision'):
                    total, part = scores[next(iter(terms))], split_scores[track][next(iter(terms))]
                    total_n, part_n = total['init']+total['pred'], part['init']+part['pred']
                    if total_n > part_n:
                        dropped[field].append((total_n*overall[field]-part_n*per_track[field])/(total_n-part_n))
            for f, deltas in dropped.items():
                overall[f+'_leave_one_track_min'] = min(deltas)
                overall[f+'_leave_one_track_max'] = max(deltas)
            tables['contrasts'].append(overall)
            if mode == 'paired' and len(terms) == 2:
                reference = next(arm for arm,coef in terms.items() if coef < 0)
                variant = next(arm for arm,coef in terms.items() if coef > 0)
                for evidence in ('target_points','crop_gt_points','raw_gt_points'):
                    # 以同一前态、同一点池的可见性为条件；闭环时各臂点池会分叉。
                    eligible = [k for k in ids if arms[reference][k][evidence] > 0]
                    swaps = defaultdict(int)
                    for k in eligible:
                        pair = tuple(arms[arm][k]['best_iou'] >= .5 for arm in (reference,variant))
                        swaps[pair] += 1
                    tables['supply_transitions'].append(dict(info,contrast=label,evidence=evidence,
                        eligible=len(eligible),both_bad=swaps[False,False],both_good=swaps[True,True],
                        recovered=swaps[False,True],lost=swaps[True,False]))
        audit['comparisons'].append(dict(info,arms=sorted(arms),tracks=len(tracks),frames=len(ids)))


def training_receipts(root,tables,audit):
    workload = defaultdict(set)
    settings = defaultdict(set)
    for path in sorted(root.rglob('steps.jsonl')):
        receipt = path.parent/'config.json'
        if not receipt.exists():
            continue
        config = read(receipt)
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if [r['step'] for r in records] != list(range(1,len(records)+1)):
            raise ValueError(f'noncontiguous train steps in {path}')
        previous, seconds, main, aux = 0, 0., 0, 0
        steps = sorted(path.parent.glob('step[0-9]*.json'),key=lambda p:int(p.stem[4:]))
        for milestone in steps:
            summary = read(milestone)
            n = summary['step']
            if n > len(records):
                raise ValueError(f'incomplete step ledger at {milestone}')
            cfg = config['config']
            segment = records[previous:n]
            recent = min(50,len(segment))
            duration = summary['seconds']-seconds
            # 从相邻正常训练事务墙钟重建每次更新耗时，跳过各臂前十步预热。
            intervals = [1000*(records[i]['seconds']-records[i-1]['seconds'])
                         for i in range(max(previous,10),n)]
            centiles = quantiles(intervals,n=100,method='inclusive') if len(intervals)>1 else None
            info = dict(arm=config['arm'],training_seed=config['training_seed'],updates=n)
            tables['train_cost'].append(dict(info,stage_start=previous+1,stage_seconds=duration,
                step_samples=len(intervals), step_p50_ms=centiles[49] if centiles else None,
                step_p95_ms=centiles[94] if centiles else None,
                stage_main_rows=summary['main_rows']-main,stage_aux_rows=summary['aux_rows']-aux,
                stage_updates_s=len(segment)/duration,stage_first_loss=mean(r['loss'] for r in segment[:recent]),
                stage_last_loss=mean(r['loss'] for r in segment[-recent:]),loss_window=recent,
                cumulative_seconds=summary['seconds'],main_endpoints_s=summary['main_endpoints_s'],
                updates_s=summary['updates_s'],peak_allocated_mib=summary['peak_allocated_mib'],
                peak_reserved_mib=summary['peak_reserved_mib'],workload_sha256=summary['workload_sha256'],
                parameters=config['parameter_count'],physical_gpu=config['physical_gpu']))
            comparison = (n,config['training_seed'])
            workload[comparison].add(summary['workload_sha256'])
            settings[comparison].add(tuple(str(p) for p in (config['checkpoint_sha256'],
                config['source_sha256'],config['oxts_sha256'],config['train_source'],config['replay_sha256'],
                config['prefix_sha256'],config['history_sha256'],cfg['lr'],cfg['batch_size'],cfg['precision'],
                cfg['v41_k0_odometry'],cfg['v41_foreground_containment'])))
            previous,seconds,main,aux = n,summary['seconds'],summary['main_rows'],summary['aux_rows']
    for key in workload:
        if len(workload[key]) != 1 or len(settings[key]) != 1:
            raise ValueError(f'training settings or realized replay/window order differ at {key}')
        audit['matched_training'].append(dict(updates=key[0],seed=key[1],workload_sha256=next(iter(workload[key])),
            arms=sorted(row['arm'] for row in tables['train_cost']
                        if (row['updates'],row['training_seed']) == key)))


def timing_receipts(root,tables):
    for path in root.rglob('summary.json'):
        summary = read(path)
        if not {'identity','hardware','results','repeats','states','timing'} <= summary.keys():
            continue
        for arm,scopes in summary['results'].items():
            setup = summary['identity'][arm]['setup']
            for scope, cost in scopes.items():
                tables['latency'].append(dict(arm=arm,scope=scope,updates=setup['step'],
                    training_seed=setup['training_seed'],gpu=summary['gpu'],batch=summary['batch_size'],
                    precision=summary['precision'],attention_precision=summary['attention_precision'],
                    hardware_receipt=str(path.relative_to(root)),**cost))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    tables = defaultdict(list)
    audit = dict(frame_files=[],comparisons=[],matched_training=[])
    evaluate_receipts(root,tables,audit)
    training_receipts(root,tables,audit)
    timing_receipts(root,tables)
    if not any(tables.values()):
        p.error('no evaluation, training or timing receipts found')
    args.out.mkdir(parents=True,exist_ok=False)
    for name, rows in tables.items():
        write_table(args.out/(name+'.csv'),rows)
    audit['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.out/'checks.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
    print({name:len(rows) for name,rows in tables.items()})


if __name__ == '__main__':
    main()
