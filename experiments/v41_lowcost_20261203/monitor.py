"""低频记录两张实验卡的使用率与计算进程。创建输出目录内的 STOP 文件结束采样。"""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import time


def query(name, fields):
    values = subprocess.check_output(['nvidia-smi', f'--query-{name}={fields}',
                                      '--format=csv,noheader,nounits'], text=True)
    return [line.split(', ') for line in values.splitlines() if line.strip()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x', buffering=1) as log:
        while not args.output.with_name('STOP').exists():
            record = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      'gpu': query('gpu', 'index,uuid,utilization.gpu,memory.used,clocks.sm,power.draw'),
                      'processes': query('compute-apps', 'gpu_uuid,pid,used_memory')}
            log.write(json.dumps(record) + '\n')
            time.sleep(4)
