"""核对独立八轨首次对照，按物理轨迹检查原始点池和首次决策。"""
import argparse
import gzip
import json
from pathlib import Path


def rows(path):
    with gzip.open(path/'frames.jsonl.gz','rt') as f:
        return [r for line in f if not (r:=json.loads(line))['initialization']]


def compare(base, alt, arm):
    changed = {}
    first_batch = None
    for a,b in zip(base,alt):
        key = f"{a['scene_id']}/{a['track_id']}"
        assert (key,a['raw_frame_id']) == (f"{b['scene_id']}/{b['track_id']}",b['raw_frame_id'])
        if key in changed:
            continue
        d,e = a['diagnostic_candidates'], b['diagnostic_candidates']
        equal_pool = a['audit']['point_ids_sha256'] == b['audit']['point_ids_sha256']
        equal_boxes = d['boxes_anchor_relative'] == e['boxes_anchor_relative']
        before_feedback = first_batch is None or a['frame'] <= first_batch
        if before_feedback:
            assert equal_pool and equal_boxes
        if before_feedback and arm != 'fg70':
            assert a['audit']['spt'] == b['audit']['spt'] and d['local_predicted_gain'] == e['local_predicted_gain']
        stages = dict(spt=a['audit']['spt'] != b['audit']['spt'],
            support=[v['support']['raw_ids'] for v in d['measurement_trust_records']] !=
                    [v['support']['raw_ids'] for v in e['measurement_trust_records']],
            winner=a['selected_index'] != b['selected_index'],
            strong=a['strong'] != b['strong'], write=a['trusted_write'] != b['trusted_write'])
        if any(stages.values()):
            if first_batch is None:
                first_batch = a['frame']
            changed[key]=dict(scan=a['raw_frame_id'],changed=stages,slot=a['selected_index'],
                batch_step=a['frame'],same_pool=equal_pool,same_boxes=equal_boxes,before_batch_feedback=before_feedback,
                native_support=a['geometric_fg_count'], native_T=a['trusted_score'],
                native_write=a['trusted_write'], alternative_write=b['trusted_write'],
                native_strong=a['strong'],alternative_strong=b['strong'])
    assert len(base)==len(alt)==817
    return changed


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('results',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    base=rows(args.results/'p58_native')
    data={arm:compare(base,rows(args.results/f'p58_{arm}'),arm) for arm in ['n2','t60','fg70']}
    with args.out.open('x') as f:
        json.dump(data,f,indent=2)
    print({k:len(v) for k,v in data.items()})

