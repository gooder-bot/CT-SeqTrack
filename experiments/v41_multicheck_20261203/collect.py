"""把每对试验、完整 Test 和优化器真实分派与预登记的 donor 对齐。"""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def require_equal(a, b, label):
    if a != b:
        raise ValueError(f'identity mismatch: {label}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--previous', required=True, type=Path, help='上轮 lowcost 实验工具/回执目录')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root = args.results
    plan = read(root/'inventory.json')
    previous = read(args.previous/'a/full_folded_vs_original.json')
    previous_cfg = read(args.previous/'baseline.json')
    require_equal(previous_cfg['checkpoint_sha256'], plan['donors']['round2_e58']['checkpoint_sha256'], 'round2 E58')
    folds, windows = {}, {}
    for name, donor in plan['donors'].items():
        expected = donor['checkpoint_sha256']
        if donor['fold']:
            if name == 'round2_e58':
                baseline, trial = previous['original_score'], previous['candidate_score']
                switched = previous['fields']['selected']['changed_frames']
                writes = previous['fields']['supported']['changed_frames']
            else:
                pair = read(root/'fold'/f'{name}_comparison.json')
                require_equal(pair['checkpoint_sha256'], expected, name)
                require_equal(pair['predictions'], 6304, name)
                require_equal(pair['initializations'], 120, name)
                baseline, trial = pair['original'], pair['folded']
                switched = pair['field_comparison']['selected']['changed_frames']
                writes = pair['field_comparison']['written']['changed_frames']
            folds[name] = dict(original={k:baseline[k] for k in ('success','precision')},
                               folded={k:trial[k] for k in ('success','precision')},
                               delta_pp={k:trial[k]-baseline[k] for k in ('success','precision')},
                               switched=switched, changed_writes=writes,
                               provenance='reused' if name == 'round2_e58' else 'new')
        if not donor['foreach']:
            continue
        pair = read(root/'score'/name/'pair.json')
        require_equal(pair['donor_sha256'], expected, name)
        require_equal(pair['completed_updates'], 50, name)
        require_equal((pair['initialization_frames'],pair['prediction_frames']), (120,6304), name)
        starts, hashes, records = [], [], []
        for i, arm in enumerate(('original','foreach')):
            directory = root/'train'/name/arm
            train = read(directory/'measurement.json')
            require_equal(train['donor_checkpoint_sha256'], expected, name)
            require_equal(train['arm'], arm, name)
            require_equal(train['dispatch'], {('_single_tensor_adam','_multi_tensor_adam')[i]:50}, name)
            require_equal(train['model_state_digest'], pair['updated_state_sha256'][i], name)
            if train['initial']['model'] == train['model_state_digest']:
                raise ValueError(f'{name}/{arm} evaluated initial weights')
            starts.append(train['initial'])
            step_file = directory/'steps.jsonl'
            hashes.append(hashlib.sha256(step_file.read_bytes()).hexdigest())
            records.append([json.loads(line) for line in step_file.read_text().splitlines()])
        require_equal(starts[0], starts[1], name)
        require_equal([r['step'] for r in records[0]],list(range(1,51)),name)
        require_equal([r['step'] for r in records[1]],list(range(1,51)),name)
        windows[name] = dict(original=pair['score_original'], foreach=pair['score_foreach'], delta_pp=pair['delta_pp'],
                             lr=train['actual_lr'], counts=train['counts'], checked_step_records=50,
                             exact_steps=sum(a==b for a,b in zip(*records)), step_file_sha256=hashes,
                             updated_model_equal=pair['all_updated_state_equal'],
                             trace_equal=pair['frame_bytes_sha256'][0]==pair['frame_bytes_sha256'][1],
                             changed_trace_fields=pair['changed_fields'])
    require_equal(len(folds), 5, 'fold donors')
    require_equal(len(windows), 5, 'training donors')
    answer=dict(source=plan['source'],Test=dict(scenes=['0019','0020'],initial=120,predictions=6304),
                fold=folds,fold_confirmation=read(root/'fold/confirmation.json'),foreach=windows)
    with args.out.open('x') as stream:
        json.dump(answer,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
