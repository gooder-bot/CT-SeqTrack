"""实际 decode 维度、四帧 K/V、当前框坐标与 8-query 双流训练合同。"""
from collections import defaultdict
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.ct_v41 import decoder as decoder_module
from models.ct_v41.data import BatchBuilder, EndpointRequest, RawEndpointDataset
from models.ct_v41.model import JointTracker
from models.ct_v41.training_diagnostics import TrainingDiagnostics
from tests.helpers.raw_tracking import TinySource
from tests.helpers.synthetic_batch import batch as synthetic_batch


@pytest.fixture(autouse=True, scope='module')
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config(**extra):
    return dict(ct_engineering_check=True, v41_attention_backend='math', workers=0,
                batch_size=3, point_sample_size=12, v41_local_vote=True, v41_support_center=True,
                v41_foreground_containment=True, v41_k0_odometry=True, v41_mini_soft_weight=True,
                v41_history_training='window_1448', **extra)


def observations():
    batch = synthetic_batch(3, 12)
    batch['point_valid'][1] = False
    batch['point_valid'][1, 0, 3] = True  # 只有一个历史点，当前帧为空。
    batch['point_valid'][2] = False       # 四帧全空，但仍然需要 quality 与 fallback。
    batch['history_valid'][0, 1] = False
    batch['history_pair_valid'][0] = False
    batch['anchor_box'][:, 3] = torch.tensor([.9, -.7, 1.2])
    batch['frame_times'] += torch.tensor([.17, .38, .52])[:, None]
    batch.update(local_template_xyz=torch.zeros(3, 128, 3),
                 local_template_valid=torch.ones(3, 128, dtype=torch.bool),
                 consecutive_untrusted_outputs=torch.zeros(3, dtype=torch.long),
                 k0_cold=torch.tensor([False, False, True]), k0_static_xy=torch.zeros(3, 2).double(),
                 future_valid=torch.ones(3, 2, dtype=torch.bool), future_dt=torch.ones(3, 2),
                 future_displacement=torch.ones(3, 2, 2), history_box_provenance=batch['history_valid'].int())
    return batch


def traced_forward(model, batch, route, count, monkeypatch):
    """在实际投影和每层计算前检查张量，同时确认没有重复调用。"""
    decoder = model.decoder
    calls = defaultdict(list)
    with ExitStack() as hooks, monkeypatch.context() as patch:
        original = decoder_module.box_corners_xyz

        def corners(boxes, size):
            calls['corner_boxes'].append(boxes.shape[1])
            return original(boxes, size)

        def record(name, value):
            def collect(_, args):
                calls[name].append(value(args))
            return collect

        def trace(module, name, value):
            hooks.enter_context(module.register_forward_pre_hook(record(name, value)))

        patch.setattr(decoder_module, 'box_corners_xyz', corners)
        trace(decoder.corner_projection, 'corners', lambda args: args[0].detach().clone())
        trace(decoder.source_projection, 'source', lambda args: args[0].shape[1])
        trace(decoder.local_reader, 'local_seed', lambda args: args[2].shape[1])
        trace(decoder.decoder, 'mask', lambda args: args[3])
        trace(decoder.box_projection, 'box_features', lambda args: args[0].shape[1])
        for layer in decoder.decoder.layer_stack:
            trace(layer.enc_attn.w_qs, 'query', lambda args: args[0].shape[1])
            trace(layer.enc_attn.w_ks, 'key', lambda args: args[0].shape[1])
            trace(layer.enc_attn.w_vs, 'value', lambda args: args[0].shape[1])
            trace(layer.pos_ffn, 'ffn', lambda args: args[0].shape[1])
        model.train(route != 'eval')
        output = model.forward_aux(batch) if route == 'aux' else model(batch)
    assert calls['corner_boxes'] == calls['box_features'] == [count // 8]
    assert calls['query'] == calls['ffn'] == [count] * 3
    assert calls['source'] == [4] and calls['local_seed'] == [1]
    assert len(calls['corners']) == len(calls['mask']) == 1
    corners, mask = calls['corners'][0], calls['mask'][0]
    assert corners.shape == (3, count, 7)
    torch.testing.assert_close(corners[:, -8:, 3], batch['frame_times'][:, -1:].expand(-1, 8))
    assert not corners[:, -8:, 4:].any()
    src = output.observation.source_valid.flatten(1)
    assert torch.equal(mask.key_valid, torch.cat((src, src), dim=1))
    assert calls['key'] == calls['value'] == [2 * src.shape[1]] * 3
    assert mask.query_valid.shape == (3, count) and mask.query_valid[:2, -8:].all()
    assert not mask.query_valid[2].any()
    if count == 32:
        assert not mask.query_valid[0, 8:16].any()
        assert output.decoder.history_boxes.shape == (3, 3, 4)
    else:
        assert output.decoder.history_boxes is None
    assert output.observation.sequence_valid.tolist() == [True, True, False]
    assert torch.equal(output.decoder.support_center.raw_box[2], output.prior.box[2])
    assert torch.isfinite(output.decoder.q0_quality_logits).all()
    assert output.candidates.boxes.shape == (3, 4, 4)
    return output, corners[:, -8:]


def test_actual_work_and_same_weight_q0_geometry(monkeypatch):
    batch = observations()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(41)
        original = JointTracker(config())
        post_init = torch.get_rng_state()
        torch.manual_seed(41)
        compact = JointTracker(config(v41_decoder_query_count=8))
        assert torch.equal(torch.get_rng_state(), post_init)
        assert original.state_dict().keys() == compact.state_dict().keys()
        for name, value in original.state_dict().items():
            assert torch.equal(value, compact.state_dict()[name]), name
        # 零初始化头会遮住 q0 索引和坐标错误；使用非零共享权重。
        for head in (original.decoder.pose_head, original.decoder.quality_head,
                     original.decoder.context_fusion, original.decoder.local_reader.output,
                     original.decoder.prior_adapter[-1]):
            head.weight.normal_(std=.015)
        compact.load_state_dict(original.state_dict(), strict=True)
        a, corners_a = traced_forward(original, batch, 'eval', 32, monkeypatch)
        b, corners_b = traced_forward(compact, batch, 'eval', 8, monkeypatch)
        torch.testing.assert_close(corners_a, corners_b, atol=0, rtol=0)
        for x, y in ((a.decoder.support_center.raw_box, b.decoder.support_center.raw_box),
                     (a.decoder.q0_quality_logits, b.decoder.q0_quality_logits),
                     (a.decoder.query_context_norm, b.decoder.query_context_norm)):
            torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
        # 在同一份输出固定其它预测只移除历史损失，独立检验损失权重。
        losses_a = original.compute_losses(batch, a)
        a.decoder.history_boxes = None
        losses_b = compact.compute_losses(batch, a)
        assert losses_a.keys() - losses_b.keys() == {'loss_history', 'loss_history_angle', 'loss_history_center'}
        torch.testing.assert_close(losses_a['loss_total'] - losses_a['loss_history'], losses_b['loss_total'])
        for name in losses_b.keys() - {'loss_total'}:
            torch.testing.assert_close(losses_b[name], losses_a[name], atol=0, rtol=0, equal_nan=True)


def test_main_auxiliary_gradients_diagnostics_and_adam(monkeypatch):
    torch.manual_seed(42)
    model = JointTracker(config(v41_decoder_query_count=8))
    data = observations()
    del data['history_target_boxes']
    output, _ = traced_forward(model, data, 'main', 8, monkeypatch)
    losses = model.compute_losses(data, output)
    rows = [dict(tracklet_key=str(i), request=SimpleNamespace(epoch=0, branch=0, window_start=1, frame=1))
            for i in range(3)]
    diagnostics = TrainingDiagnostics(optimized=True)
    diagnostics.add_batch(rows, data, output, losses)
    summary = diagnostics.summary()
    for ledger in (losses, summary['batch_losses'], summary['totals']['loss_statistics']):
        assert not any(k.startswith('loss_history') for k in ledger)
    assert {'loss_seg_history', 'loss_bc_history', 'loss_m', 'loss_quality'} <= losses.keys()
    for name in ('loss_seg_history', 'loss_bc_history', 'loss_m'):
        assert losses[name].item() > 0
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    losses['loss_total'].backward()
    pose = model.decoder.pose_head.weight
    before = pose.detach().clone()
    assert pose.grad.abs().sum() > 0
    assert all(p.grad is not None for p in model.decoder.parameters())
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    aux, _ = traced_forward(model, data, 'aux', 8, monkeypatch)
    aux_losses = model.compute_aux_losses(data, aux)
    upstream_grad = pose.grad.clone()
    aux_losses['loss_total'].backward()
    assert torch.equal(pose.grad, upstream_grad)
    assert model.local_vote_head.offset.weight.grad is not None
    optimizer.step()
    assert not torch.equal(pose, before) and optimizer.state[pose]['step'] == 1
    assert all(p.isfinite().all() for p in model.parameters())


def test_eight_query_commits_accepted_world_box_into_next_search():
    cfg = config(v41_decoder_query_count=8)
    cfg['point_sample_size'] = 1024  # 搜索器保留正式主区/备用区配额。
    dataset = RawEndpointDataset(TinySource((3,), dt=.1), local_vote=True)
    builder = BatchBuilder(cfg)
    tracker = JointTracker(cfg).eval()
    with torch.no_grad():
        for frame in (1, 2):
            rows = [dataset[EndpointRequest(0, 0, 4, 1, 3, frame)]]
            data = builder.prepare(rows)
            if frame == 2:
                np.testing.assert_allclose(data['anchor_box'][0].numpy(), previous, atol=1e-6)
                assert data['history_box_provenance'][0, -1] == 3
            out = tracker(data)
            previous = out.accepted_box[0].numpy().copy()
            previous[:3] += data['anchor_box'][0, :3].numpy()
            builder.commit(out, data)
    assert not builder.states
