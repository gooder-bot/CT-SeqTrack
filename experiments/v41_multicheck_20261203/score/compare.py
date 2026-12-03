"""复算原生逐帧分数，对齐两次独立 Test 的采点、预测、门控和状态。"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def read(arm):
    result = json.loads((arm/'result.json').read_text())
    stream_hash = hashlib.sha256()
    rows = {}
    with gzip.open(arm/'frames.jsonl.gz','rb') as stream:
        for data in stream:
            stream_hash.update(data)
            row = json.loads(data)
            key = (row['scene_id'],int(row['track_id']),int(row['raw_frame_id']))
            if key in rows or key[0] not in ('0019','0020'):
                raise ValueError(key)
            rows[key] = row
    assert stream_hash.hexdigest() == result['frame_bytes_sha256']
    assert len(rows) == result['frames'] == 6424
    assert sum(r['initialization'] for r in rows.values()) == result['initialization_frames'] == 120
    for k in ('success','precision'):
        assert result[k] == 100 * sum(r[k] for r in rows.values()) / len(rows)
    return result, rows


def pair(first_dir, second_dir):
    a, frames_a = read(first_dir)
    b, frames_b = read(second_dir)
    assert (a['arm'],b['arm']) == ('original','foreach')
    cfgs = [dict(x['config']) for x in (a,b)]
    for cfg, info in zip(cfgs,(a,b)):
        assert cfg.pop('checkpoint') == info['weights']
    assert cfgs[0] == cfgs[1]
    for key in ('source_sha256','donor_checkpoint_sha256','eval_epoch','donor_epoch','completed_updates',
                'test_input_sha256','physical_gpu','donor_model_digest','fa2_kernel_calls'):
        assert a[key] == b[key], key
    assert list(frames_a) == list(frames_b)
    changed, first = Counter(), {}
    for key,x in frames_a.items():
        y = frames_b[key]
        assert x.keys()==y.keys() and x['frame']==y['frame'] and x['initialization']==y['initialization']
        for f in x:
            if x[f] != y[f]:
                changed[f] += 1
                if f not in first:
                    first[f] = dict(scene=key[0],track=key[1],scan=key[2], prediction_step=x['frame'])
    return dict(donor_sha256=a['donor_checkpoint_sha256'], donor_epoch=a['donor_epoch'],
        eval_epoch=a['eval_epoch'], completed_updates=a['completed_updates'],
        source_sha256=a['source_sha256'], physical_gpu=a['physical_gpu'],
        evaluation_settings_without_weight_path_sha256=hashlib.sha256(json.dumps(cfgs[0],sort_keys=True).encode()).hexdigest(),
        test_input_sha256=a['test_input_sha256'], initialization_frames=120,prediction_frames=6304,
        state_dict_entries=a['state_dict_entries'], all_updated_state_equal=a['model_state_digest']==b['model_state_digest'],
        updated_state_sha256=[x['model_state_digest'] for x in (a,b)], updated_model_files=[x['weights'] for x in (a,b)],
        gate_state_equal=a['gate_digest']==b['gate_digest'], bn_state_equal=a['bn_digest']==b['bn_digest'],
        gate_fitted=a['gate_fitted'], independently_scored=['original','foreach'],
        frame_bytes_sha256=[x['frame_bytes_sha256'] for x in (a,b)], changed_fields=dict(changed), first_difference=first,
        score_original={k:a[k] for k in ('success','precision','over10m_frames')},
        score_foreach={k:b[k] for k in ('success','precision','over10m_frames')},
        delta_pp={k:b[k]-a[k] for k in ('success','precision')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original', type=Path)
    p.add_argument('foreach', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = pair(args.original,args.foreach)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
