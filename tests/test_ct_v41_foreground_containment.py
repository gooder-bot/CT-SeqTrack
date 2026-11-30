from dataclasses import replace
from types import SimpleNamespace

import torch

from models.ct_v41.input import online_batch
from models.ct_v41.model import JointTracker
from models.ct_v41.observation import foreground_containment_offset
from tests.helpers.synthetic_batch import batch as synthetic_batch


def test_containment_counts_unique_current_points_and_projects_each_axis():
    data = synthetic_batch(6, 8)
    # Public axes at yaw=90 degrees: local (3.1, -1.5, 1.1) -> (1.5, 3.1, 1.1).
    center = torch.tensor([2., -3., 1.])
    data['points'][:, -1, :, :3] = center + torch.tensor([1.5, 3.1, 1.1])
    data['point_ids'][1, -1, 5] = data['point_ids'][1, -1, 4]  # six slots, five distinct IDs
    data['point_valid'][2, -1] = False
    data['points'][2, -1, :, :3] = float('nan')
    data['points'][3, -1, :, :3] = center
    data['points'][3, -1, 5, :3] = center + torch.tensor([0., 3.1, 0.])  # q90 rank 4.5 rounds to 4
    data['points'][4, -1, :, :3] = center + torch.tensor([-1.5, 2.6, 0.])
    data['points'][4, -1, :3, 1] -= 5.2  # too wide on length axis, still correct on width
    data['points'][5, -1, 5, 1] = center[1] + 3.5  # outside 0.85 * length
    batch = online_batch(data)
    prob = torch.full_like(batch['point_valid'], .5, dtype=torch.float32)
    prob[:, -1, 6:] = .49
    box = torch.cat((center, torch.tensor([torch.pi / 2]))).expand(6, -1)
    delta, count = foreground_containment_offset(SimpleNamespace(coarse_box=box, foreground_probability=prob), batch)
    assert count.tolist() == [6, 5, 0, 6, 6, 5]
    expected = torch.zeros(6, 3)
    expected[0] = torch.tensor([.2, .4, .1125])  # three caps, shrink by 6/(6+6)
    expected[4, 0] = -.2
    torch.testing.assert_close(delta, expected, atol=1e-6, rtol=0)


def test_native_decoder_seed_is_isolated_in_main_and_auxiliary_paths():
    tracker = JointTracker(dict(v41_local_vote=True, v41_support_center=True, v41_history_training='window_1448',
                                v41_attention_backend='math', ct_engineering_check=True, point_sample_size=8)).eval()
    data = synthetic_batch(2, 8)
    data['points'][:, -1, :, :3] = torch.tensor([3., 0., 0.])
    data.update(local_template_xyz=torch.zeros(2, 128, 3), local_template_valid=torch.ones(2, 128, dtype=torch.bool),
                consecutive_untrusted_outputs=torch.zeros(2, dtype=torch.long))

    def fixed_observation(module, args, output):
        # Fix the geometry and foreground decisions while retaining the live B0 gradient.
        box = output.coarse_box - output.coarse_box.detach()
        prob = torch.ones_like(output.foreground_probability)
        prob[:, -1, 6:] = 0.
        return replace(output, coarse_box=box, foreground_probability=prob)

    seen = []
    with tracker.observation.register_forward_hook(fixed_observation), tracker.decoder.register_forward_pre_hook(
            lambda module, args: seen.append(args[0])):
        for forward in (tracker, tracker.forward_aux):
            out = forward(data)
            raw = out.observation
            seed = seen[-1]
            expected = torch.tensor([[.4, 0., 0., 0.]]).expand(2, -1)
            torch.testing.assert_close(seed.coarse_box, expected)
            assert torch.equal(raw.coarse_box, torch.zeros_like(raw.coarse_box))
            assert seed.source_tokens is raw.source_tokens and seed.coarse_features is raw.coarse_features
            assert out.decoder.containment_count.tolist() == [6, 6]
            torch.testing.assert_close(out.decoder.containment_offset, expected[:, :3])
            assert not out.decoder.containment_offset.requires_grad
            if forward is tracker:
                grad, = torch.autograd.grad(seed.coarse_box.sum(), raw.coarse_box)
                assert torch.equal(grad, torch.ones_like(grad))
        tracker.config.v41_foreground_containment = False
        with torch.no_grad():
            off = tracker(data)
        assert seen[-1] is off.observation and off.decoder.containment_offset is None
