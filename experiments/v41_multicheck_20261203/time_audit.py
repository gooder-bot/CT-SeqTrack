"""核对 E30 正反序窗口的实际工作量及同一物理 GPU 的外部负载。"""
import argparse
import datetime
import json
from pathlib import Path

from experiments.v41_multicheck_20261203.train.timing import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    folders = [args.results/'timing'/d for d in ('p1_original','p1_foreach','p2_foreach','p2_original')]
    output = summarize(folders)
    samples = [json.loads(line) for line in (args.results/'load.jsonl').read_text().splitlines()]
    for row, path in zip(output['measurements'],folders):
        data = json.loads((path/'measurement.json').read_text())
        utc = lambda t: datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat()
        start, end = map(utc, (data['start_epoch_s'],data['end_epoch_s']))
        seen, others, clocks = 0, set(), set()
        for sample in samples:
            if not start <= sample['utc'] <= end:
                continue
            gpu, = [g for g in sample['gpu'] if int(g[0]) == data['gpu']]
            pids = {int(proc[1]) for proc in sample['processes'] if proc[0]==gpu[1]}
            seen += data['pid'] in pids
            others.update(pids - {data['pid']})
            clocks.add(gpu[4])
        row.update(measurement_pid=data['pid'], start_utc=start,end_utc=end,samples_with_own_pid=seen,
                   other_compute_pids=sorted(others), sm_clock_mhz=sorted(clocks))
    with args.out.open('x') as f:
        json.dump(output,f,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
