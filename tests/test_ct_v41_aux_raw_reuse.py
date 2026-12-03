"""辅助整轨训练只跨提交复用原云，下一帧按新的接受框裁剪。"""
from collections import Counter
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from datasets.cache import process_pointcloud_cache
from datasets.kitti_v41 import KITTIRawFrame
from models.ct_v41.data import EndpointRequest
from tests.helpers.raw_tracking import fake_output
from tests.test_ct_v41_compact_frames import compact_source
from tests.test_ct_v41_history_pool import builder


def auxiliary_rows(source, frame, end=6, tracklet=0):
    request = EndpointRequest(8, tracklet, 5, 1, end, frame)
    history = tuple(max(0, i) for i in range(frame - 3, frame))
    indices = sorted(set(history + (frame,)))
    frames = dict(zip(indices, source.endpoint_frames(tracklet, indices, worker_required=set())))
    row = dict(request=request, frames=frames, history_ids=history, tracklet_key=f'car-{tracklet}')
    if request.starts_window:
        row['first_frame'] = frames[0]
    return [row]


def test_auxiliary_raw_reuse_recrops_committed_box_and_survives_retry(tmp_path, monkeypatch):
    source, _ = compact_source(tmp_path, 'auxiliary')
    for frame, count in enumerate((90, 1500, 0, 1, 1500, 32)):
        cloud = np.random.default_rng(frame).uniform(-1, 1, size=(count, 4)).astype(np.float32)
        cloud[1::2, 0] += 25.
        cloud.tofile(tmp_path / '0000' / f'{frame:06d}.bin')

    reads = Counter()
    original_read = KITTIRawFrame._read

    def count_read(ref):
        reads[ref.frame] += 1
        return original_read(ref)

    monkeypatch.setattr(KITTIRawFrame, '_read', count_read)
    cached, fresh = builder(), builder()
    monkeypatch.setattr(fresh, '_retain_aux_current_raw', lambda *args: None)
    for frame in range(1, 6):
        rows = auxiliary_rows(source, frame)
        # 模拟中间若干主步已经逐出共享 LRU 中的整云。
        process_pointcloud_cache(0)
        reads.clear()
        actual = cached.prepare(rows)
        if frame > 1:
            assert reads[frame - 1] == 0
        process_pointcloud_cache(0)
        reads.clear()
        expected = fresh.prepare(rows)
        if frame > 1:
            assert reads[frame - 1] == 1
        assert actual.keys() == expected.keys()
        for field in actual:
            assert torch.equal(actual[field], expected[field]), (frame, field)

        # 同一物理帧从“当前”转为最新历史：接受框移动 25m，所需原始行由偶数变为奇数。
        if frame == 1:
            valid = actual['point_valid'][0, 3]
            assert torch.equal(actual['point_ids'][0, 3, valid], torch.arange(0, 1500, 2))
        if frame == 2:
            valid = actual['point_valid'][0, 2]
            assert torch.equal(actual['point_ids'][0, 2, valid], torch.arange(1, 1500, 2))

        if frame == 3:
            previous = cached._aux_previous_raw
            bad = fake_output(actual)
            bad.accepted_box[0, 0] = float('nan')
            with pytest.raises(FloatingPointError, match='accepted box'):
                cached.commit(bad, actual)
            assert cached._aux_previous_raw is previous and not cached._aux_pending_raw
            cached._pending = None  # host 丢弃失败事务，仍从已提交前态重试。
            retry = cached.prepare(rows)
            for field in actual:
                assert torch.equal(retry[field], actual[field]), field
            actual = retry

        for model, batch in ((cached, actual), (fresh, expected)):
            model.commit(fake_output(batch, delta=25. if frame == 1 else .13), batch)
        if frame < 5:
            assert len(cached._aux_previous_raw) == 1
            restored = pickle.loads(pickle.dumps(cached))
            assert not restored._aux_previous_raw and not restored._aux_pending_raw
        else:
            assert not cached._aux_previous_raw and not cached._aux_pending_raw
            assert cached._aux_pending_bytes == 0 and not cached.states


def test_only_auxiliary_immutable_clouds_within_budget_are_retained(tmp_path):
    source, _ = compact_source(tmp_path, 'auxiliary')
    frame = source.endpoint_frames(0, [0], worker_required=set())[0]
    ref = frame['_v41_raw_ref']
    coords, ids = ref.arrays()
    model = builder()
    model._retain_aux_current_raw(dict(frame, v41_data_role='train'), coords.T, ids)
    model._retain_aux_current_raw(dict(frame, pc=object()), coords.T, ids)
    model._retain_aux_current_raw(frame, coords.T.copy(), ids)
    assert not model._aux_pending_raw
    size = coords.nbytes + ids.nbytes
    for budget in (0, 2 * size - 1):
        small = KITTIRawFrame(ref.velo_dir, ref.scene, ref.frame, budget)
        model._retain_aux_current_raw(dict(frame, _v41_raw_ref=small), coords.T, ids)
        assert not model._aux_pending_raw
    model._retain_aux_current_raw(frame, coords.T, ids)
    model._retain_aux_current_raw(dict(frame), coords.T, ids)
    assert len(model._aux_pending_raw) == 1 and model._aux_pending_bytes == size
    model.reset()
    with pytest.raises(FileNotFoundError):
        model.prepare(auxiliary_rows(source, 1))
    assert not model._aux_pending_raw and not model._aux_previous_raw


def test_arrays_only_source_keeps_its_own_read_path(tmp_path):
    source, raw = compact_source(tmp_path, 'auxiliary')
    for frame_id in (1, 2):
        raw.tofile(tmp_path / '0000' / f'{frame_id:06d}.bin')
    model = builder()
    first = model.prepare(auxiliary_rows(source, 1))
    model.commit(fake_output(first), first)
    assert model._aux_previous_raw

    rows = auxiliary_rows(source, 2)
    for frame in rows[0]['frames'].values():
        frame['_v41_raw_ref'] = SimpleNamespace(arrays=frame['_v41_raw_ref'].arrays)
    batch = model.prepare(rows)
    valid = batch['point_valid'][0, 2]
    assert batch['point_ids'][0, 2, valid].tolist() == [1, 5, 8]
    model.commit(fake_output(batch), batch)
    assert not model._aux_previous_raw


def test_mixed_auxiliary_batch_retains_only_continuing_current_scans(tmp_path):
    source, raw = compact_source(tmp_path, 'auxiliary')
    for frame_id in (1, 2):
        raw.tofile(tmp_path / '0000' / f'{frame_id:06d}.bin')
    model = builder()
    first = model.prepare(auxiliary_rows(source, 1, end=3))
    model.commit(fake_output(first), first)

    ending = auxiliary_rows(source, 2, end=3)
    starting = auxiliary_rows(source, 1, end=3, tracklet=1)
    mixed = model.prepare(ending + starting)
    model.commit(fake_output(mixed), mixed)
    assert set(model.states) == {starting[0]['request'].state_key}
    assert {ref.frame for ref, _ in model._aux_previous_raw} == {1}

    last = model.prepare(auxiliary_rows(source, 2, end=3, tracklet=1))
    model.commit(fake_output(last), last)
    assert not model.states and not model._aux_previous_raw
