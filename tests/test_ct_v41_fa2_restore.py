"""FA2 输出回填只在注册的无梯度推理路径生效。"""
from types import SimpleNamespace

import pytest
import torch

from models.ct_v41 import attention
from models.ct_v41.decoder import SharedHypothesisDecoder


@pytest.mark.parametrize('enabled,training,grad,uses_restore', [
    (True, False, False, True), (False, False, False, False),
    (True, True, False, False), (True, False, True, False),
])
@pytest.mark.parametrize('self_attention', [True, False])
def test_eval_restore_gates_and_native_gradients(monkeypatch, enabled, training, grad, uses_restore, self_attention):
    decoder = SimpleNamespace(compact_attention_masks=True, training=training, eval_fa2_restore=enabled)
    core = attention.EfficientAttention(8., backend='fa2_varlen', eval_fa2_restore=enabled).train(training)
    valid = torch.tensor([[True, False, True]])
    rows = torch.ones((2, 4, 64), dtype=torch.bfloat16, requires_grad=grad)
    attempts = []
    def unavailable(result, mask, slots):
        attempts.append(slots)
        return None
    monkeypatch.setattr(attention, '_try_eval_restore', unavailable)
    with torch.set_grad_enabled(grad):
        key_valid = valid if self_attention else torch.ones((1, 2), dtype=torch.bool)
        mask = SharedHypothesisDecoder._attention_mask(decoder, valid, key_valid)
        assert (mask._restore_indices is not None) == uses_restore
        out = core._restore_output(rows, mask, 1, 3)
        assert out.dtype == torch.float32 and out.shape == (1, 4, 3, 64)
        assert out[:, :, 1].count_nonzero() == 0
        assert (out[:, :, [0, 2]] == 1).all()
        if grad:
            out.sum().backward()
            assert torch.equal(rows.grad, torch.ones_like(rows))
    assert attempts == ([3] if uses_restore else [])
    assert core.eval_restore_calls == 0


def test_inference_tensors_do_not_need_a_version_counter():
    with torch.inference_mode():
        valid = torch.ones(1, 3, dtype=torch.bool)
        mask = attention.ValidityMask.from_valid(valid, valid, record_query_slots=True)
        assert mask._restore_indices is None


def test_training_replay_in_eval_mode_keeps_native_restore_on_exception():
    core = attention.EfficientAttention(8., backend='fa2_varlen').eval()
    with torch.no_grad():
        with pytest.raises(RuntimeError, match='abort replay'), attention.native_attention_restore():
            assert not attention.use_eval_restore(core)
            raise RuntimeError('abort replay')
        assert attention.use_eval_restore(core)


@pytest.fixture
def fa2_device():
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA, FA2 2.5.8 and Triton 2.0')
    flash = pytest.importorskip('flash_attn')
    dev = torch.device('cuda', torch.cuda.current_device())
    if (flash.__version__.split('+')[0] != '2.5.8' or not torch.cuda.is_bf16_supported()
            or attention._point_backend(dev) is None):
        pytest.skip('requires the registered FA2/Triton fast path')
    return dev


def test_real_fa2_restore_matches_native_for_sparse_empty_and_changed_indices(fa2_device):
    dev = fa2_device
    fast = attention.EfficientAttention(8., backend='fa2_varlen').eval()
    ref = attention.EfficientAttention(8., backend='fa2_varlen', eval_fa2_restore=False).eval()
    q = torch.randn(2, 4, 4, 64, device=dev)
    valid = torch.tensor([[True, False, True, True], [False] * 4], device=dev)
    with torch.no_grad():
        mask = attention.ValidityMask.from_valid(valid, valid, record_query_slots=True)
        def compare(mask):
            a, _ = fast(q, q, q, mask, zero_invalid_rows=True)
            b, _ = ref(q, q, q, mask, zero_invalid_rows=True)
            assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
        compare(mask)
        assert fast.eval_restore_calls == 1 and ref.eval_restore_calls == 0
        # 原地改回相同数值也会改变 version，替换索引则失去原对象身份。
        mask.query_indices.add_(0)
        compare(mask)
        mask.query_indices = mask.query_indices.clone()
        compare(mask)
        compare(attention.ValidityMask.from_allowed(valid[:, :, None] & valid[:, None, :]))
        empty = torch.zeros_like(valid)
        compare(attention.ValidityMask.from_valid(empty, empty, record_query_slots=True))
        assert fast.eval_restore_calls == 1
        assert fast.kernel_calls == ref.kernel_calls == 4


def test_tracker_nine_fa2_restores_only_in_online_evaluation(fa2_device):
    from models.ct_v41.model import JointTracker
    from tests.helpers.synthetic_batch import batch

    cfg = dict(v41_local_vote=True, v41_support_center=True, v41_history_training='window_1448',
               ct_engineering_check=True, workers=0, point_sample_size=16, batch_size=2)
    fast = JointTracker(cfg).to(fa2_device).eval()
    ref = JointTracker(dict(cfg, v41_eval_fa2_restore=False)).to(fa2_device).eval()
    ref.load_state_dict(fast.state_dict(), strict=True)
    data = batch(2, 16)
    data.update(local_template_xyz=torch.zeros(2, 128, 3), local_template_valid=torch.ones(2, 128, dtype=torch.bool),
                consecutive_untrusted_outputs=torch.zeros(2, dtype=torch.long))
    data = {name: value.to(fa2_device) for name, value in data.items()}
    fast_cores = [m for m in fast.modules() if isinstance(m, attention.EfficientAttention)]
    ref_cores = [m for m in ref.modules() if isinstance(m, attention.EfficientAttention)]
    with torch.no_grad():
        actual, baseline = fast(data), ref(data)
    assert [m.eval_restore_calls for m in fast_cores] == [1] * 9
    assert [m.eval_restore_calls for m in ref_cores] == [0] * 9
    assert torch.equal(actual.candidates.boxes, baseline.candidates.boxes)
    assert torch.equal(actual.accepted_box, baseline.accepted_box)
    assert torch.equal(actual.selected_index, baseline.selected_index)
    assert torch.equal(actual.commit_decision.support_mask, baseline.commit_decision.support_mask)
    fast.train().forward_aux(data)
    assert [m.kernel_calls for m in fast_cores] == [2] * 9
    assert [m.eval_restore_calls for m in fast_cores] == [1] * 9
