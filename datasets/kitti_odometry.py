"""KITTI Tracking OXTS (GPS/IMU) poses in the Velodyne frame."""
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np


class KittiOdometry:
    def __init__(self, training_root, oxts_path=None):
        self.path = Path(oxts_path).expanduser() if oxts_path is not None else Path(training_root) / 'oxts'
        if not self.path.is_dir() and not self.path.is_file():
            raise FileNotFoundError(f'K0 requires KITTI OXTS at {self.path} (directory or official ZIP)')
        self._poses = {}

    def _read(self, scene):
        if self.path.is_dir():
            return (self.path / f'{scene}.txt').read_bytes()
        member = f'training/oxts/{scene}.txt'
        with ZipFile(self.path) as archive:
            try:
                return archive.read(member)
            except KeyError as exc:
                raise ValueError(f'{self.path} is missing {member}') from exc

    def identity(self, scenes=range(21)):
        # Bind the same logical input to a run whether stored unpacked or zipped.
        return {f'oxts/{i:04d}.txt': hashlib.sha256(self._read(f'{i:04d}')).hexdigest()
                for i in scenes}

    def pose(self, scene, scan, calibration):
        if scene not in self._poses:
            try:
                gps = np.loadtxt(io.BytesIO(self._read(scene)), usecols=range(6), ndmin=2)
                poses = velodyne_poses(gps, calibration)
                poses.setflags(write=False)
                self._poses[scene] = poses
            except ValueError as exc:
                raise ValueError(f'invalid KITTI odometry for scene {scene}: {exc}') from exc
        poses = self._poses[scene]
        if not 0 <= scan < len(poses):
            raise ValueError(f'KITTI OXTS has no pose for {scene}/{scan:06d}')
        return poses[scan]


def velodyne_poses(gps, imu_to_velodyne):
    """world_from_imu @ imu_from_velodyne, using KITTI's first-latitude Mercator scale."""
    gps = np.asarray(gps, dtype=np.float64)
    if gps.ndim != 2 or gps.shape[1] != 6 or not len(gps) or not np.isfinite(gps).all():
        raise ValueError('OXTS requires finite latitude, longitude, altitude, roll, pitch and yaw')
    lat, lon, alt, roll, pitch, yaw = gps.T
    if (np.abs(lat) >= 90).any() or (np.abs(lon) > 180).any():
        raise ValueError('invalid OXTS latitude or longitude')
    extrinsic = np.asarray(imu_to_velodyne, dtype=np.float64)
    if extrinsic.shape != (3, 4) or not np.isfinite(extrinsic).all():
        raise ValueError('calibration requires a finite 3x4 Tr_imu_velo')
    rotation = extrinsic[:, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3) or np.linalg.det(rotation) <= 0:
        raise ValueError('invalid rotation in Tr_imu_velo')
    imu_to_velo = np.eye(4)
    imu_to_velo[:3] = extrinsic
    scale = np.cos(np.deg2rad(lat[0])) * 6378137.
    x = scale * np.deg2rad(lon)
    y = scale * np.log(np.tan(np.deg2rad(90. + lat) / 2.))
    poses = np.tile(np.eye(4), (len(gps), 1, 1))
    poses[:, :3, 3] = np.column_stack((x-x[0], y-y[0], alt-alt[0]))
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    # Rz(yaw) @ Ry(pitch) @ Rx(roll), each column expressed in the world frame.
    poses[:, :3, 0] = np.column_stack((cy*cp, sy*cp, -sp))
    poses[:, :3, 1] = np.column_stack((cy*sp*sr-sy*cr, sy*sp*sr+cy*cr, cp*sr))
    poses[:, :3, 2] = np.column_stack((cy*sp*cr+sy*sr, sy*sp*cr-cy*sr, cp*cr))
    return poses @ np.linalg.inv(imu_to_velo)


def static_reference_xy(previous, current, anchor):
    """Last accepted center as a static world point, relative to the decoder's current origin."""
    if previous['scene_id'] != current['scene_id'] or previous['raw_frame_id'] >= current['raw_frame_id']:
        raise ValueError('K0 requires chronological physical scans in one KITTI scene')
    xyz = np.asarray(anchor[:3], dtype=np.float64)
    world = previous['k0_world_from_velodyne'] @ np.r_[xyz, 1.]
    current_point = np.linalg.solve(current['k0_world_from_velodyne'], world)
    reference = current_point[:2] - xyz[:2]
    if not np.isfinite(reference).all():
        raise ValueError('nonfinite K0 odometry reference')
    return reference
