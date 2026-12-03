"""当前 Mini 软权重与原生 Seg、历史汇聚和四候选接口的合同。"""
from dataclasses import fields

import pytest
import torch
from torch.nn import functional as F

from models.ct_v41.model import JointTracker
from models.ct_v41.observation import B0Observation
from tests.helpers.synthetic_batch import batch as synthetic_batch


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def mixed_measurements():
    batch = synthetic_batch(2, 8)
    batch['point_valid'][0, -1, 2] = False
    batch['point_ids'][0, -1, 6] = batch['point_ids'][0, -1, 3]
    batch['history_valid'][0, 1] = False
    batch['point_valid'][1, -1] = False
    return batch


@pytest.mark.parametrize('profile', ['legacy', 'optimized_fp32'])
def test_current_head_uses_seg_classifier_features_and_matches_manual_reweighting(profile):
    batch = mixed_measurements()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        original = B0Observation(4, query_context=True).eval()
        torch.manual_seed(29)
        changed = B0Observation(4, query_context=True, mini_soft_weight=True).eval()
    original.execution_profile = changed.execution_profile = profile
    valid = changed.measurement_mask(batch)[:, -1]
    inputs = []

    def collect_features(module, args):
        inputs.append(args)

    with torch.no_grad(), changed.mini_soft_weight_head.register_forward_pre_hook(collect_features):
        changed.mini_soft_weight_head.net[-1].bias.fill_(1.)
        result = changed(batch)
    features, prob = inputs[0]
    assert features.shape == (int(valid.sum()), 128)
    assert torch.equal(prob, result.foreground_probability[:, -1][valid])
    fc = changed.seg_pointnet.fc
    reconstructed = F.linear(features, fc.weight[:, :, 0], fc.bias)
    actual_seg = torch.cat((result.segmentation_logits[:, -1], result.bc_prediction[:, -1]), dim=-1)
    torch.testing.assert_close(reconstructed, actual_seg[valid], rtol=1e-5, atol=1e-6)

    def manual_mini(module, args):
        xyz_and_bc, point_mask, original_probability = args
        weights = original_probability.clone()
        current = weights[:, -valid.shape[1]:]
        p = current[valid]
        current[valid] = p + p * (1 - p) * p.new_tensor(1.).tanh()
        return xyz_and_bc, point_mask, weights

    with torch.no_grad():
        baseline = original(batch)
        with original.mini_pointnet.register_forward_pre_hook(manual_mini):
            expected = original(batch)
    for field in fields(expected):
        want, got = getattr(expected, field.name), getattr(result, field.name)
        if torch.is_tensor(want):
            torch.testing.assert_close(got, want, rtol=0, atol=0, msg=field.name)
    assert torch.equal(baseline.foreground_probability, result.foreground_probability)
    assert not torch.equal(baseline.coarse_features[0], result.coarse_features[0])
    assert torch.equal(baseline.coarse_features[1], result.coarse_features[1])


@pytest.mark.parametrize('profile', ['legacy', 'optimized_fp32'])
def test_coarse_geometry_trains_the_residual_without_a_new_gradient_to_seg(profile):
    batch = mixed_measurements()
    batch['history_valid'].zero_()  # 第一行的 Mini 通道赢家只能来自当前帧。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model = B0Observation(4, mini_soft_weight=True).eval()
    model.execution_profile = profile
    weights = []

    def collect_weights(module, args, kwargs):
        weights.append(kwargs['current_weights'])

    with model.mini_pointnet.register_forward_pre_hook(collect_weights, with_kwargs=True):
        output = model(batch)
    seg_grads = torch.autograd.grad(weights[0].sum(), tuple(model.seg_pointnet.parameters()),
                                    allow_unused=True, retain_graph=True)
    assert all(grad is None for grad in seg_grads)
    geometry = F.smooth_l1_loss(output.coarse_box[0, :3], batch['target_box'][0, :3])
    last = model.mini_soft_weight_head.net[-1]
    gradient, = torch.autograd.grad(geometry, last.bias)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_zero_initialization_preserves_four_slot_selection_and_trusted_write():
    cfg = dict(v41_local_vote=True, v41_support_center=True, v41_k0_odometry=True,
               v41_history_training='window_1448', ct_engineering_check=True,
               v41_attention_backend='math', point_sample_size=8)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        original = JointTracker(cfg).eval()
        rng_after_original = torch.get_rng_state()
        torch.manual_seed(41)
        enabled = JointTracker(dict(cfg, v41_mini_soft_weight=True)).eval()
        assert torch.equal(rng_after_original, torch.get_rng_state())
    # 同一随机初始化也必须保留所有公共参数与缓冲区。
    new_state = enabled.state_dict()
    for key, value in original.state_dict().items():
        assert torch.equal(value, new_state[key]), key
    assert sum(p.numel() for p in enabled.observation.mini_soft_weight_head.parameters()) == 4193
    batch = mixed_measurements()
    batch.update(local_template_xyz=torch.zeros(2, 128, 3),
                 local_template_valid=torch.ones(2, 128, dtype=torch.bool),
                 consecutive_untrusted_outputs=torch.zeros(2, dtype=torch.long),
                 k0_cold=torch.tensor([False, True]), k0_static_xy=torch.zeros(2, 2, dtype=torch.float64))
    with torch.no_grad():
        before, after = original(batch), enabled(batch)
    assert before.candidates.boxes.shape == (2, 4, 4)
    for a, b in ((before.observation.coarse_box, after.observation.coarse_box),
                 (before.decoder.q0_box, after.decoder.q0_box),
                 (before.candidates.boxes, after.candidates.boxes),
                 (before.candidates.valid, after.candidates.valid),
                 (before.accepted_box, after.accepted_box),
                 (before.selected_index, after.selected_index),
                 (before.commit_decision.eligible, after.commit_decision.eligible),
                 (before.commit_decision.support_mask, after.commit_decision.support_mask)):
        assert torch.equal(a, b)

    # 主流原生 loss_total 可更新零初始化头；辅助核验流继续隔离整个 B0。
    enabled.train()
    batch.update(future_valid=torch.ones(2, 2, dtype=torch.bool), future_dt=torch.ones(2, 2),
                 future_displacement=torch.zeros(2, 2, 2))
    main = enabled.compute_losses(batch, enabled(batch))['loss_total']
    head = enabled.observation.mini_soft_weight_head
    grad, = torch.autograd.grad(main, head.net[-1].weight)
    assert grad.isfinite().all() and grad.abs().sum() > 0
    aux = enabled.compute_aux_losses(batch, enabled.forward_aux(batch))['loss_total']
    aux_grads = torch.autograd.grad(aux, tuple(head.parameters()), allow_unused=True)
    assert all(grad is None for grad in aux_grads)
