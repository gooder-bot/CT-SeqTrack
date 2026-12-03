"""CPU 逐调用审计。读取实际 E58 输入快照，计数 packed point projection 和公开槽 gather。"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from models.ct_v41 import observation, packed_points
from tools.check_v41_foreground_containment import E58
from .model_variant import install


def trace(net, batch):
    projections, gathers = [], []
    names = {id(m):name for name,m in net.named_modules()}
    project = packed_points.project_rows
    gather = packed_points.PointSlotLayout.pack

    def project_and_record(conv, rows):
        projections.append(dict(layer=names[id(conv)], rows=len(rows),
            width=rows.shape[1], outputs=conv.out_channels))
        return project(conv,rows)

    def gather_and_record(layout, dense):
        gathers.append(dict(frames=layout.groups, slots=layout.slots,
                            width=dense.shape[1], valid_rows=len(layout.flat_indices)))
        return gather(layout,dense)

    with patch.object(packed_points,'project_rows',project_and_record), \
         patch.object(observation,'project_rows',project_and_record), \
         patch.object(packed_points.PointSlotLayout,'pack',gather_and_record), torch.no_grad():
        result = net(batch)
    return dict(source_shape=list(result.source_tokens.shape), projections=projections, gathers=gathers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != E58:
        raise ValueError('unexpected donor checkpoint')
    saved = torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    donor = observation.B0Observation(128,query_context=True,coarse_condition=True).eval()
    prefix = 'tracker.observation.'
    donor.load_state_dict({k[len(prefix):]:v for k,v in saved['state_dict'].items()
                           if k.startswith(prefix)},strict=True)
    donor.execution_profile = 'optimized_fp32'
    payload = torch.load(args.snapshot,map_location='cpu',weights_only=True)
    batch = payload['raw']
    results = {arm:trace(install(deepcopy(donor),arm),batch) for arm in ('A1','A2','A3','A4')}
    removed = []
    for baseline,shared in (('A1','A2'),('A3','A4')):
        before = {p['layer']:p for p in results[baseline]['projections']}
        after = {p['layer']:p for p in results[shared]['projections']}
        removed = sorted(before.keys()-after.keys())
        assert removed == ['feature_pointnet.seq_per_point.0.0','feature_pointnet.seq_per_point.1.0']
        assert all(before[k]==v for k,v in after.items())
        assert len(results[baseline]['projections']) == len(results[shared]['projections'])+2
    receipt = dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=E58,
        device='cpu',precision='float32',snapshot=str(args.snapshot.resolve()),
        snapshot_sha256=hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),frames=payload['rows'],
        results=results,removed=removed)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(receipt,f,indent=2)
    for arm,result in results.items():
        print(arm,len(result['projections']),'projections;',len(result['gathers']),'gathers')


if __name__ == '__main__':
    main()
