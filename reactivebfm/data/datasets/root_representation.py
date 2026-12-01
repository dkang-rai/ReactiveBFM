"""Root representations of the 36-dim G1 motion format.

``position`` (the original format): root position (world, Z-up), root quaternion (xyzw), 29 joint positions.

``velocity``: the root as per-frame motion in its heading frame, the joints unchanged:

    [0] longitudinal velocity (m/s)  [1] lateral velocity (m/s)  [2] root height (m)  [3] yaw rate (rad/s)
    [4:7] gravity direction in the root frame (unit vector; encodes roll and pitch)  [7:36] joint positions

Frame t's velocities are the motion from frame t-1 to frame t, expressed in the heading frame of frame t-1 (frame 0
repeats frame 1's), so integrating them from a frame's world position and heading recovers the trajectory exactly.
Unlike world positions, whose normalization spreads over whole clips, these channels have a frame-scale range: the
planner's small per-frame errors stay small after denormalization, and the root channels match the velocity commands.
"""

from __future__ import annotations

import numpy as np

REPRESENTATIONS = ("position", "velocity")


def _yaw_pitch_roll(quat_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ZYX Euler angles of quaternions (xyzw)."""
    x, y, z, w = np.moveaxis(quat_xyzw, -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return yaw, pitch, roll


def _quat_from_yaw_pitch_roll(yaw: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """Quaternions (xyzw) of ZYX Euler angles: Rz(yaw) Ry(pitch) Rx(roll)."""
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.stack([x, y, z, w], axis=-1)


def position_to_velocity(motion: np.ndarray, fps: float) -> np.ndarray:
    """Converts motions (T, 36) of the position representation to the velocity representation (T >= 2)."""
    motion = np.asarray(motion, dtype=np.float64)
    position, quat, joints = motion[:, :3], motion[:, 3:7], motion[:, 7:]
    yaw, pitch, roll = _yaw_pitch_roll(quat / np.linalg.norm(quat, axis=-1, keepdims=True))

    delta = np.diff(position[:, :2], axis=0)  # frame t-1 -> t, world
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])  # heading of frame t-1
    velocity = np.stack([c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]], axis=-1) * fps
    yaw_rate = np.angle(np.exp(1j * np.diff(yaw))) * fps
    velocity = np.concatenate([velocity[:1], velocity], axis=0)
    yaw_rate = np.concatenate([yaw_rate[:1], yaw_rate], axis=0)

    # gravity in the root frame: R^T (0, 0, -1) with R = Rz Ry Rx
    gravity = np.stack([np.sin(pitch), -np.cos(pitch) * np.sin(roll), -np.cos(pitch) * np.cos(roll)], axis=-1)
    return np.concatenate([velocity, position[:, 2:3], yaw_rate[:, None], gravity, joints], axis=-1).astype(np.float32)


def velocity_to_position(motion: np.ndarray, fps: float, start_xy: np.ndarray, start_yaw: float) -> np.ndarray:
    """Converts motions (T, 36) of the velocity representation back to the position representation.

    Integrates the root from frame 0's world position ``start_xy`` and heading ``start_yaw`` (frame 0's own
    velocities are not used).
    """
    motion = np.asarray(motion, dtype=np.float64)
    velocity, height, yaw_rate, gravity, joints = (
        motion[:, :2], motion[:, 2], motion[:, 3], motion[:, 4:7], motion[:, 7:]
    )
    yaw = start_yaw + np.concatenate([[0.0], np.cumsum(yaw_rate[1:] / fps)])
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    delta = np.stack([c * velocity[1:, 0] - s * velocity[1:, 1], s * velocity[1:, 0] + c * velocity[1:, 1]], axis=-1) / fps
    xy = np.asarray(start_xy, dtype=np.float64) + np.concatenate([np.zeros((1, 2)), np.cumsum(delta, axis=0)])

    gravity = gravity / np.linalg.norm(gravity, axis=-1, keepdims=True)
    pitch = np.arcsin(np.clip(gravity[:, 0], -1.0, 1.0))
    roll = np.arctan2(-gravity[:, 1], -gravity[:, 2])
    quat = _quat_from_yaw_pitch_roll(yaw, pitch, roll)
    return np.concatenate([xy, height[:, None], quat, joints], axis=-1).astype(np.float32)


def heading(motion_position: np.ndarray) -> np.ndarray:
    """Heading (yaw) of each frame of a position-representation motion."""
    quat = motion_position[:, 3:7]
    return _yaw_pitch_roll(quat / np.linalg.norm(quat, axis=-1, keepdims=True))[0]
