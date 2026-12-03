from copy import deepcopy

import pytest
import torch

from models.ct_v41.observation import B0Observation
from tests.helpers.synthetic_batch import make_batch
from experiments.geometry_tokens.model_variant import group_slots, install, _pool_tokens


@pytest.fixture(autouse=True)
def cpu_seed():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(271)
            yield
    finally:
        torch.set_num_threads(prev)


@pytest.mark.parametrize('spatial', [False, True])
def test_member_map_matches_actual_max_and_mask(spatial):
    xyz = torch.randn(4, 15, 3)
    valid = torch.rand(4, 15) > .25
    valid[0] = False
    valid[1] = False
    valid[1, 3] = True
    xyz[~valid] = float('nan')
    x = torch.randn(4, 5, 15)
    groups = group_slots(xyz, valid, 4, spatial)
    tokens, mask = _pool_tokens(x, xyz, valid, 4, valid.sum(-1), spatial)
    assert (groups[~valid] == -1).all()
    assert (groups[valid] >= 0).all()
    for row in range(len(x)):
        for token in range(4):
            members = groups[row] == token
            assert mask[row, token] == members.any()
            expected = x[row, :, members].amax(-1) if members.any() else torch.zeros(5)
            torch.testing.assert_close(tokens[row, :, token], expected, rtol=0, atol=0)


def test_morton_permutation_keeps_membership():
    xyz = torch.randn(3, 21, 3)
    valid = torch.rand(3, 21) > .3
    perm = torch.randperm(21)
    membership = group_slots(xyz, valid, 5, spatial=True)
    assert torch.equal(group_slots(xyz[:, perm], valid[:, perm], 5, spatial=True), membership[:, perm])


@pytest.mark.parametrize('profile', ['optimized_fp32', 'legacy'])
@pytest.mark.parametrize('arm', ['A1', 'A2', 'A3', 'A4'])
def test_variant_normal_entry_gradient_and_empty_slots(profile, arm):
    model = B0Observation(4)
    model.execution_profile = profile
    native = deepcopy(model)
    keys = set(model.state_dict())
    install(model, arm)
    shared = arm in {'A2', 'A4'}
    dropped = {k for k in keys if k.startswith(('feature_pointnet.seq_per_point.0.',
                                                 'feature_pointnet.seq_per_point.1.'))}
    assert set(model.state_dict()) == (keys - dropped if shared else keys)
    data = make_batch(3, 13)
    data['point_valid'][0] = False
    data['point_valid'][1, 1:, 2::3] = False
    data['points'][~data['point_valid']] = float('nan')
    data['points'].requires_grad_()
    if shared:
        # 同一 Seg 初始化的独立 Feature 与 A2 应有相同的逐点前向。
        for index in (0, 1):
            native.feature_pointnet.seq_per_point[index].load_state_dict(
                native.seg_pointnet.seq_per_point[index].state_dict())
    model.train()
    native.train()
    output = model(data)
    ref = native(data)
    assert torch.equal(output.source_valid, ref.source_valid)
    assert torch.equal(output.point_features, ref.point_features)
    assert torch.equal(output.coarse_box, ref.coarse_box)
    assert torch.isfinite(output.source_tokens).all()
    assert torch.count_nonzero(output.source_tokens[~output.source_valid]) == 0
    if arm in {'A1', 'A2'}:
        torch.testing.assert_close(output.source_tokens, ref.source_tokens, atol=2e-4, rtol=2e-4)
    # 单独反传 source，能区分共享了数值与共享了梯度。
    (output.source_tokens * torch.randn_like(output.source_tokens)).mean().backward()
    grad = model.seg_pointnet.seq_per_point[0][0].weight.grad
    if shared:
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0
    else:
        assert grad is None
    assert torch.isfinite(data['points'].grad).all()
    assert torch.count_nonzero(data['points'].grad[~data['point_valid']]) == 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
