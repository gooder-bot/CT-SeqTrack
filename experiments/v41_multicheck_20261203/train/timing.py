"""对按原、foreach、foreach、原顺序传入的四个短窗按工作量复核并计算耗时。"""
import argparse
import json
from pathlib import Path
from statistics import median


def summarize(directories):
    data=[json.loads((p/'measurement.json').read_text()) for p in directories]
    if [r['arm'] for r in data]!=['original','foreach','foreach','original']:
        raise ValueError('expected original / foreach / foreach / original')
    for k in ('donor_checkpoint_sha256','initial','resume_rng_after_loader_setup','parameter_group','main_plan',
              'aux_plan','aux_insertions','counts_begin','counts_end','measured','warm','gpu','actual_lr'):
        vals=[r.get(k) for r in data]
        if not all(v==vals[0] for v in vals):
            raise ValueError('different timed workloads or identities: '+k)
    rows=[]
    for r in data:
        begin,end=r['counts_begin'],r['counts_end']
        updates,main,aux_batches,aux=[b-a for a,b in zip(begin,end)]
        assert updates==r['measured'] and aux_batches==len(r['aux_insertions'])
        assert r['dispatch']=={('_multi_tensor_adam' if r['arm']=='foreach' else '_single_tensor_adam'):r['completed_updates']}
        rows.append(dict(arm=r['arm'],updates=updates,main_endpoints=main,aux_endpoints=aux,wall_s=r['wall_s'],
            full_step_ms=1000*r['wall_s']/updates,optimizer_stream_median_ms=median(r['step_stream_ms']),
            optimizer_host_median_ms=median(r['step_cpu_ms']),peak_allocated_mib=r['peak_allocated']/2**20,
            peak_reserved_mib=r['peak_reserved']/2**20,all_endpoints_per_sec=(main+aux)/r['wall_s']))
    deltas=[100*(rows[f]['wall_s']/rows[o]['wall_s']-1) for o,f in ((0,1),(3,2))]
    return dict(donor=data[0]['donor'],gpu=data[0]['gpu'],warm=data[0]['warm'],
                measurements=rows,foreach_wall_time_change_percent=deltas)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('windows',type=Path,nargs=4)
    a=p.parse_args()
    print(json.dumps(summarize(a.windows),indent=2))
