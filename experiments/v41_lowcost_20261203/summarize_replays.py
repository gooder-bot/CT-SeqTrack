"""按原写入顺序核对完整逐帧记录与未舍入分数。只读评估完成后的文件。"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path


def read_arm(directory):
    with gzip.open(directory / 'traces.jsonl.gz','rb') as stream:
        digest = sha256()
        count = 0
        first = None
        for line in stream:
            digest.update(line)
            count += 1
            if first is None:
                first = json.loads(line)
    scores = json.loads((directory / 'score.json').read_text())
    if count != scores['prediction_frames'] or first is None:
        raise ValueError(f'incomplete trace at {directory}')
    entry = dict(scores=scores, trace_sha256=digest.hexdigest(), fields=list(first))
    counts = directory / 'path_counts.json'
    if counts.exists():
        entry['restore'] = json.loads(counts.read_text())
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for scope, arms in [('stream', ('original','scatter')), ('panel', ('original','folded','scatter')),
                        ('full', ('original','folded','scatter','both'))]:
        compared = {arm:read_arm(args.directory / f'{scope}_{arm}') for arm in arms}
        for arm in arms:
            row = compared[arm]
            reference = compared['folded' if arm == 'both' else 'original']
            row['trace_and_scores_equal_to_reference'] = (
                row['trace_sha256'] == reference['trace_sha256'] and row['scores'] == reference['scores'])
            row['delta_vs_original_pp'] = {key:row['scores'][key] - compared['original']['scores'][key]
                                           for key in ('success','precision')}
            inits, pred = (row['scores'][key] for key in ('initialization_frames','prediction_frames'))
            if (inits,pred) != ((120,6304) if scope == 'full' else (8,833)):
                raise ValueError(f'incomplete coverage {scope}/{arm}')
        result[scope] = compared
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
