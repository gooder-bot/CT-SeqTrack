"""仅在独立审计进程采样，训练与计时均不读参考输出。"""
import json
from unittest.mock import patch
import numpy as np
import torch

from tools.v41_equivalence_probe import ATOL, RTOL


def cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x.copy())
    return x


def compare(a, b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        if a == b:
            return None
        if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
            return dict(n=1, outside=int(not np.isclose(a,b,atol=ATOL,rtol=RTOL)), max_abs=float(abs(a-b)))
        return dict(n=1, outside=1)
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(n=1, outside=1, shapes=[list(a.shape),list(b.shape)])
    changed = a != b
    if not changed.any():
        return None
    n = int(changed.sum())
    item = dict(n=n, outside=n)
    if a.is_floating_point():
        close = torch.isclose(a, b, atol=ATOL, rtol=RTOL)
        item.update(max_abs=float((a[changed]-b[changed]).abs().max()), outside=int((~close).sum()))
    first = torch.nonzero(changed, as_tuple=False)[0].tolist()
    item['first_element'] = first
    return item


class Audit:
    def __init__(self, out, arm, digest):
        self.out, self.arm = out, arm
        self.digest = digest
        self.fields, self.first, self.tally = {}, {}, {}
        self.ref = out.parent/'audit-original'
        self.rows = {}

    def record(self, group, mapping):
        self.fields[group] = {key:cpu(value) for key,value in mapping.items()}

    def install(self, stack, model):
        def observe_loss(fn, role):
            def capture(batch, output):
                self.record(role+'/input_ids', dict(ids=batch['point_ids'], valid=batch['point_valid']))
                self.record(role+'/inputs', {k:batch[k] for k in ('points','anchor_box','history_boxes','fallback_box')})
                self.record(role+'/candidates', dict(boxes=output.candidates.boxes,logits=output.verification.logits))
                self.record(role+'/selected', dict(selected=output.selected_index))
                self.record(role+'/candidate_validity', dict(valid=output.candidates.valid,
                    aliases=output.candidates.alias_of, branch=output.decoder.support_center.branch,
                    rival=output.local_vote.rival_index))
                self.record(role+'/commit_gates', dict(source=output.commit_decision.source,
                    eligible=output.commit_decision.eligible,
                    local_valid=output.local_vote.valid, template=output.local_vote.template_ready))
                self.record(role+'/support_mask',dict(mask=output.commit_decision.support_mask))
                self.record(role+'/k0_gates',{k:v for k,v in (output.local_vote.k0_audit or {}).items()
                    if k in ('opportunity','switched','native','alternative')})
                self.record(role+'/accepted_box', dict(value=output.accepted_box))
                losses = fn(batch,output)
                self.record(role+'/losses', {k:v for k,v in losses.items() if torch.is_tensor(v)})
                return losses
            return capture

        def commit(fn, builder, role):
            def capture(*a, **kw):
                held = [(ctx['row']['request'], ctx['row']['tracklet_key'], ctx['state']) for ctx in builder._pending]
                result = fn(*a, **kw)
                self.rows[role] = [[track, int(req.frame), int(req.branch)] for req,track,_ in held]
                self.record(role+'/state_discrete', {f'{i}/{key}':getattr(st,key) for i,(_,_,st) in enumerate(held)
                    for key in ('previous_measurement_eligible','trusted_velocity_valid','previous_is_propagation',
                                'consecutive_propagations','consecutive_untrusted_outputs','last_velocity_update_time',
                                'last_supported_time','last_strong_time')})
                self.record(role+'/trusted_write', {str(i):st.previous_measurement_eligible
                    for i,(_,_,st) in enumerate(held)})
                self.record(role+'/state_accepted', {str(i):st.boxes[req.frame]
                    for i,(req,_,st) in enumerate(held)})
                self.record(role+'/state_trusted_position', {str(i):st.trusted[-1][0]
                    for i,(_,_,st) in enumerate(held)})
                self.record(role+'/state_velocity', {str(i):st.trusted_velocity
                    for i,(_,_,st) in enumerate(held)})
                self.record(role+'/state_quality', {str(i):st.last_supported_quality
                    for i,(_,_,st) in enumerate(held)})
                return result
            return capture

        for role, name, builder in [('main','compute_losses',model.train_builder),
                                    ('aux','compute_aux_losses',model.auxiliary_builder)]:
            stack.enter_context(patch.object(model.tracker,name,observe_loss(getattr(model.tracker,name),role)))
            stack.enter_context(patch.object(builder,'commit',commit(builder.commit,builder,role)))
        before = model.on_before_optimizer_step
        def grad(opt):
            before(opt)
            self.record('gradients', {k:p.grad for k,p in model.named_parameters()})
        stack.enter_context(patch.object(model,'on_before_optimizer_step',grad))
        step = model.training_step
        def train(rows, batch_idx):
            loss = step(rows,batch_idx)
            self.record('combined_loss',dict(value=loss))
            return loss
        stack.enter_context(patch.object(model,'training_step',train))

    def after(self, n, model, opt):
        params = dict(model.named_parameters())
        self.record('parameters', params)
        for name in ('exp_avg','exp_avg_sq','step'):
            self.record('adam/'+name,{k:opt.state[p][name] for k,p in params.items() if p in opt.state})
        self.record('bn', {k:v for k,v in model.named_buffers()
            if k.endswith(('running_mean','running_var','num_batches_tracked'))})
        path = self.ref/f'step-{n:02d}.pt'
        if self.arm == 'original':
            torch.save(dict(fields=self.fields,rows=self.rows),path)
        else:
            saved = torch.load(path,map_location='cpu',weights_only=False)
            assert saved['rows'] == self.rows and self.fields.keys() == saved['fields'].keys()
            for group, actual in self.fields.items():
                expected = saved['fields'][group]
                assert actual.keys() == expected.keys()
                for key, value in actual.items():
                    delta = compare(value,expected[key])
                    if delta is None:
                        continue
                    row = None
                    role = group.partition('/')[0]
                    if role in self.rows:
                        if '/state_' in group or group.endswith('/trusted_write'):
                            row = self.rows[role][int(key.partition('/')[0])]
                        elif '/losses' not in group and delta.get('first_element'):
                            row = self.rows[role][delta['first_element'][0]]
                    self.first.setdefault(group,dict(step=n, field=key,row=row,**delta))
                    stats = self.tally.setdefault(group,dict(leaves=0,elements=0,outside=0,max_abs=0.))
                    stats['leaves'] += 1
                    stats['elements'] += delta['n']
                    stats['outside'] += delta['outside']
                    stats['max_abs'] = max(stats['max_abs'],delta.get('max_abs',0.))
        with (self.out/'audit.jsonl').open('a') as stream:
            json.dump(dict(step=n,endpoint_counts={k:len(v) for k,v in self.rows.items()},
                combined_loss=self.fields['combined_loss']['value'].item(),first=self.first,
                total=self.tally, atol=ATOL,rtol=RTOL), stream,allow_nan=False)
            stream.write('\n')
        self.fields.clear()
        self.rows.clear()
