"""从各份未舍入回执生成跨 checkpoint 对照表，含原 round2 E58 的既有结果。"""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cases=[]
    prev=json.loads(args.previous.read_text())
    cases.append(dict(case='round2_e58',source='previous full Test',original={k:prev['original_score'][k] for k in ('success','precision')},
        folded={k:prev['candidate_score'][k] for k in ('success','precision')},delta=prev['native_delta'],
        selected=prev['fields']['selected']['changed_frames'],trusted_writes=prev['fields']['supported']['changed_frames'],
        velocity_updates=prev['fields']['velocity_updated']['changed_frames'],search=prev['fields']['search_reason']['changed_frames'],
        cold_delta={k:prev['groups']['cold_tracks']['scores'][k]['delta'] for k in ('success','precision')}))
    for case in ('round2_e59','k0_e52','k0_e58','six_e63'):
        receipt=json.loads((args.checkpoints/f'{case}_comparison.json').read_text())
        f=receipt['field_comparison']
        cases.append(dict(case=case,source='new paired full Test',original=receipt['original'],folded=receipt['folded'],delta=receipt['delta'],
            selected=f['selected']['changed_frames'],trusted_writes=f['written']['changed_frames'],
            velocity_updates=f['velocity_updated']['changed_frames'],search=f['search']['changed_frames'],
            cold_delta=receipt['groups']['cold']['delta'], roi_ids_changed=f['sampled']['changed_frames'],
            first_selected=f['selected']['first_exact'],checkpoint=receipt['checkpoint_sha256']))
    any_drop=[c['case'] for c in cases if min(c['delta'].values())<0]
    result=dict(cases=cases,declined_any_metric=any_drop,no_drop=len(cases)-len(any_drop),
                confirmation=json.loads((args.checkpoints/'confirmation.json').read_text()))
    with args.out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
