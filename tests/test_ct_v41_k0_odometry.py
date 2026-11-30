from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from datasets.kitti_odometry import KittiOdometry, static_reference_xy, velodyne_poses
from datasets.kitti_v41 import get_v41_raw_dataset
from models.ct_v41.config import config_identity, normalize_config, recipe_identity
from models.ct_v41.data import BatchBuilder, EndpointRequest, RawEndpointDataset
from models.ct_v41.entry import parse_config
from models.ct_v41.model import select_candidates
from models.ct_v41.runtime import dataset_identity
from tests.helpers.synthetic_batch import batch as synthetic_batch
from tests.test_ct_v41_local_vote_history import SparseFirst
from tests.test_ct_v41_training import output_for


def test_k0_uses_final_unique_support_valid_slots_and_strict_fp64_distance():
    b = 10
    batch = synthetic_batch(b, 3)
    batch['points'][..., :3] = torch.tensor([2., 0., 0.])
    probability = torch.zeros(b, 4, 3)
    probability[1, -1, 0] = .5  # A single predicted support point vetoes K0.
    observation = SimpleNamespace(foreground_probability=probability)
    boxes = torch.zeros(b, 4, 4)
    boxes[:, :, 0] = torch.tensor([2., .25, .5, 2.])
    boxes[8, 1, 0] = 4.  # A valid B1 has priority even when fallback would be closer.
    boxes.requires_grad_()
    valid = torch.ones(b, 4, dtype=torch.bool)
    valid[4, 1:3] = False
    valid[6, 1] = False  # B1 aliased away; fallback is the remaining propagation.
    candidates = SimpleNamespace(boxes=boxes, valid=valid, raw_valid=torch.ones_like(valid),
        q0_quality_logits=torch.zeros(b), measurement_candidate=torch.tensor([1, 0, 0, 1]).bool().expand(b, -1))
    local = SimpleNamespace(relative_gain=torch.zeros(b), rival_index=torch.zeros(b, dtype=torch.long),
                            template_ready=torch.zeros(b, dtype=torch.bool))
    local.template_ready[3] = True
    local.relative_gain[6] = 1.
    local.rival_index[7] = 1
    verification = SimpleNamespace(logits=torch.zeros(b, 4, 3), utility=torch.arange(4.).expand(b, -1))
    native, _, _, _ = select_candidates(candidates, verification, observation, batch, local_vote=local)
    batch['k0_cold'] = torch.ones(b, dtype=torch.bool)
    batch['k0_cold'][2] = False
    batch['k0_static_xy'] = torch.zeros(b, 2, dtype=torch.float64)
    batch['k0_static_xy'][5, 0] = 1.125  # exact midpoint
    batch['k0_static_xy'][9, 0] = 1.125 - 1e-12
    pick, commit, quality, _ = select_candidates(candidates, verification, observation, batch,
                                                 local_vote=local, k0_odometry=True)
    indices = torch.tensor([1, 0, 0, 0, 0, 0, 2, 1, 0, 1])
    assert local.k0_audit['native'].tolist() == native.selected_index.tolist()
    assert local.k0_audit['opportunity'].tolist() == [True, False, False, False, False, True, True, False, True, True]
    assert torch.equal(pick.selected_index, indices) and torch.equal(commit.source, indices)
    row = torch.arange(b)
    assert torch.equal(pick.accepted_box, boxes[row, indices])
    assert torch.equal(pick.output_utility, verification.utility[row, indices])
    switched = local.k0_audit['switched']
    assert torch.equal(switched, native.selected_index != indices)
    assert not (commit.eligible[switched].any() or commit.support_mask[switched].any())
    assert not (commit.trusted_score[switched].any() or quality[switched].any())
    assert commit.support_mask[1].sum() == 1
    pick.accepted_box.sum().backward()
    assert torch.equal(boxes.grad.sum(-1), torch.nn.functional.one_hot(indices, 4).float() * 4)


def test_static_world_reference_includes_extrinsic_and_uses_physical_scan():
    # IMU rotates 90 degrees about Z with a 1 m IMU->LiDAR lever arm.
    gps = np.zeros((4, 6))
    gps[3, 5] = np.pi / 2
    extrinsic = np.eye(4)[:3].copy()
    extrinsic[0, 3] = 1.
    poses = velodyne_poses(gps, extrinsic)
    previous = dict(scene_id='0019', raw_frame_id=1, k0_world_from_velodyne=poses[1])
    current = dict(scene_id='0019', raw_frame_id=3, k0_world_from_velodyne=poses[3])
    # Old LiDAR x=3 is world x=2, then current IMU (0,-2), current LiDAR (1,-2).
    np.testing.assert_allclose(static_reference_xy(previous, current, [3., 0., 6., 1.]), [-2., -2.], atol=1e-12)
    with pytest.raises(ValueError, match='chronological'):
        static_reference_xy(current, previous, [3., 0., 6.])
    with pytest.raises(ValueError, match='one KITTI scene'):
        static_reference_xy(previous, dict(current, scene_id='0020'), [3., 0., 6.])
    gps[3] = gps[1]
    gps[3, 1] = np.rad2deg(1. / 6378137.)  # 1 m east at the equator
    poses = velodyne_poses(gps, extrinsic)
    np.testing.assert_allclose(static_reference_xy(dict(previous, k0_world_from_velodyne=poses[1]),
        dict(current, k0_world_from_velodyne=poses[3]), [13., 2., 0.]), [-1., 0.], atol=1e-12)


def test_oxts_archive_and_directory_have_same_poses_and_identity(tmp_path):
    directory, archive_path = tmp_path / 'oxts', tmp_path / 'tracking.zip'
    directory.mkdir()
    with ZipFile(archive_path, 'w') as archive:
        for i in range(21):
            name = f'{i:04d}.txt'
            content = b'49 8 100 0 0 0 0\n49 8 101 0.2 -0.1 1 0\n'
            (directory / name).write_bytes(content)
            archive.writestr('training/oxts/' + name, content)
    unpacked, zipped = KittiOdometry(tmp_path), KittiOdometry(tmp_path, archive_path)
    assert unpacked.identity() == zipped.identity()
    extrinsic = np.eye(4)[:3]
    np.testing.assert_array_equal(unpacked.pose('0019', 1, extrinsic), zipped.pose('0019', 1, extrinsic))
    with pytest.raises(ValueError, match='no pose'):
        unpacked.pose('0019', 2, extrinsic)
    with pytest.raises(ValueError, match='Tr_imu_velo'):
        zipped.pose('0000', 1, None)


def test_builder_cold_flag_ends_at_first_supported_write_before_template_rebuild():
    dataset = RawEndpointDataset(SparseFirst((5, 5), dt=.1), local_vote=True)
    builder = BatchBuilder(dict(v41_local_vote=True, v41_k0_odometry=True, v41_history_training='window_1448',
                                ct_engineering_check=True, v41_attention_backend='math', workers=0))
    builder.detailed_diagnostics = False
    for frame in (1, 2):
        rows = dataset.__getitems__([EndpointRequest(0, track, 4, 1, 5, frame) for track in (0, 1)])
        for row in rows:
            for i, raw in row['frames'].items():
                pose = np.eye(4)
                pose[0, 3] = 3. * i
                raw.update(raw_frame_id=11+i, k0_world_from_velodyne=pose)
        batch = builder.prepare(rows)
        assert batch['k0_cold'].tolist() == [frame == 1, False]
        assert batch['k0_static_xy'].dtype == torch.float64
        assert batch['k0_static_xy'].tolist() == [[-3. if frame == 1 else 0., 0.], [0., 0.]]
        assert not batch['local_template_valid'][0].any()
        builder.commit(output_for(batch, selected=0), batch)


def test_formal_kitti_reads_the_physical_oxts_row_and_binds_its_input(tmp_path):
    root = tmp_path / 'training'
    for directory in ('label_02', 'calib', 'velodyne'):
        (root / directory).mkdir(parents=True)
    transform = '1 0 0 0 0 1 0 0 0 0 1 0\n'
    for i in range(21):
        name = f'{i:04d}.txt'
        (root / 'label_02' / name).write_text('2 7 Car 0 0 0 0 0 1 1 2 2 4 3 1 10 0\n')
        (root / 'calib' / name).write_text('Tr_velo_cam: ' + transform + 'Tr_imu_velo: ' + transform)
    cfg = normalize_config(dict(path=str(tmp_path), v41_local_vote=True, v41_history_training='window_1448'))
    original = get_v41_raw_dataset(cfg, 'test')
    native_frame = original.endpoint_metadata(0, 0)
    assert 'k0_world_from_velodyne' not in native_frame
    original_identity = dataset_identity(cfg)
    enabled = normalize_config(dict(cfg, v41_k0_odometry=True))
    with pytest.raises(FileNotFoundError, match='K0 requires'):
        get_v41_raw_dataset(enabled, 'test')
    (root / 'oxts').mkdir()
    for i in range(21):
        (root / 'oxts' / f'{i:04d}.txt').write_text('49 8 10 0 0 0\n49 8 12 0 0 0\n49 8 15 0 0 0\n')
    augmented = get_v41_raw_dataset(enabled, 'test')
    measured = augmented.endpoint_metadata(0, 0)
    assert measured['raw_frame_id'] == 2 and measured['k0_world_from_velodyne'][2, 3] == 5.
    np.testing.assert_array_equal(measured['3d_bbox'].center, native_frame['3d_bbox'].center)
    assert augmented.input_metadata_sha256 == original.input_metadata_sha256
    assert dataset_identity(enabled) == dict(original_identity, k0_oxts_sha256=augmented.odometry.identity())


def test_k0_config_is_opt_in_and_input_path_is_portable():
    directory = Path(__file__).resolve().parents[1] / 'cfgs' / 'ct_seqtrack'
    parent = parse_config(['--cfg', str(directory / '41_support_center_kitti.yaml')])
    args = ['--cfg', str(directory / '41_support_center_k0_odometry_kitti.yaml')]
    enabled = parse_config(args)
    disabled = parse_config([*args, '--no-v41_k0_odometry'])
    assert not parent.v41_k0_odometry and enabled.v41_k0_odometry and not disabled.v41_k0_odometry
    assert config_identity(enabled) != config_identity(disabled)
    assert recipe_identity(parent) == recipe_identity(disabled)
    assert config_identity(enabled) == config_identity(parse_config([*args, '--v41_oxts_path', 'moved.zip']))
    with pytest.raises(ValueError, match='four-slot KITTI'):
        normalize_config(dict(v41_k0_odometry=True))
