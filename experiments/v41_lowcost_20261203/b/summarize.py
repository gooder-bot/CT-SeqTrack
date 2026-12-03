"""汇总两次反向排列，核对 E58 状态、实际调用和两流样本计划一致。"""
import json
from pathlib import Path
import statistics as stat
import sys


def main(out):
    rows = []
    arms = {}
    results = {}
    paths = sorted(out.glob('time-*/measurement.json'))
    assert len(paths) == 6
    for file in paths:
        r = json.loads(file.read_text())
        rows.append(r)
        if len(rows) > 1:
            for key in ('checkpoint_sha256','source','initial','start_rng_after_loader_setup','main_plan',
                        'aux_plan','aux_indices','counts_begin','counts_end','original_param_groups',
                        'scheduler','updates','global_end','physical_gpu'):
                assert r[key] == rows[0][key], key
        arm = r['arm']
        name = dict(original='_single_tensor_adam',foreach='_multi_tensor_adam',fused='_fused_adam')[arm]
        assert r['dispatch'] == {name:r['updates']}
        arms.setdefault(arm,[]).append(dict(window=file.parent.name, seconds=r['wall_s'],
            per_step_ms=1000*r['wall_s']/r['steps'], main_per_s=r['main_plan'][1]/r['wall_s'],
            all_per_s=(r['main_plan'][1]+r['aux_plan'][1])/r['wall_s'],
            adam_stream_p50_ms=stat.median(r['optimizer_device_ms']),adam_host_p50_ms=stat.median(r['optimizer_host_ms']),
            peak_allocated_mib=r['peak_allocated']/2**20,peak_reserved_mib=r['peak_reserved']/2**20))
    for arm, windows in arms.items():
        assert len(windows) == 2
        terminal = json.loads((out/f'audit-{arm}/audit.jsonl').read_text().splitlines()[-1])
        ar = json.loads((out/f'audit-{arm}/measurement.json').read_text())
        assert ar['updates'] == terminal['step'] == 32
        assert ar['initial'] == rows[0]['initial'] and ar['start_rng_after_loader_setup'] == rows[0]['start_rng_after_loader_setup']
        results[arm] = dict(windows=windows,
            pair_wall_delta_ms=[w['per_step_ms']-o['per_step_ms'] for w,o in zip(windows,arms['original'])],
            medians={k:stat.median([w[k] for w in windows]) for k in windows[0] if k != 'window'},
            first_numeric_by_group=terminal['first'], numeric_totals=terminal['total'],
            audit_updates=ar['updates'])
    summary = dict(checkpoint=rows[0]['checkpoint_sha256'],source=rows[0]['source'],
        count_begin=rows[0]['counts_begin'], count_end=rows[0]['counts_end'],
        main_plan=rows[0]['main_plan'],aux_plan=rows[0]['aux_plan'],aux_indices=rows[0]['aux_indices'],
        cfg=rows[0]['config'],original_param_groups=rows[0]['original_param_groups'],
        scheduler=rows[0]['scheduler'],initial=rows[0]['initial'],banks=rows[0]['input_bank_sha256'],
        results=results,fixed_gradient=json.loads((out/'fixed_update.json').read_text()))
    with (out/'b_summary.json').open('x') as stream:
        json.dump(summary,stream,ensure_ascii=False,indent=2,allow_nan=False)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
