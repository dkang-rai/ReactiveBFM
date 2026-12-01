"""Forward kinematics of a URDF chain with NumPy, for evaluating generated motions.

The planner generates joint angles and a root pose but no body positions; evaluation metrics that need, e.g., foot
positions compute them with the robot's own URDF. Only fixed, revolute and continuous joints are supported.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_angle_matrices(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rotation matrices (T, 3, 3) about a unit ``axis`` by ``angles`` (T,)."""
    x, y, z = axis
    c, s = np.cos(angles), np.sin(angles)
    t = 1.0 - c
    return np.stack(
        [
            np.stack([t * x * x + c, t * x * y - s * z, t * x * z + s * y], -1),
            np.stack([t * x * y + s * z, t * y * y + c, t * y * z - s * x], -1),
            np.stack([t * x * z - s * y, t * y * z + s * x, t * z * z + c], -1),
        ],
        axis=-2,
    )


def quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=-2,
    )


@dataclass
class _Joint:
    name: str
    joint_type: str
    parent: str
    origin_rotation: np.ndarray
    origin_translation: np.ndarray
    axis: np.ndarray


class URDFKinematics:
    """World positions of URDF links from a root pose and joint angles."""

    def __init__(self, urdf_path: str):
        root = ET.parse(urdf_path).getroot()
        self._joint_to_child: dict[str, _Joint] = {}
        for joint in root.findall("joint"):
            origin = joint.find("origin")
            xyz = np.zeros(3) if origin is None else np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
            rpy = np.zeros(3) if origin is None else np.array([float(v) for v in origin.get("rpy", "0 0 0").split()])
            axis_element = joint.find("axis")
            axis = np.array([1.0, 0.0, 0.0]) if axis_element is None else np.array(
                [float(v) for v in axis_element.get("xyz").split()]
            )
            joint_type = joint.get("type")
            if joint_type not in ("fixed", "revolute", "continuous"):
                raise ValueError(f"Unsupported joint type {joint_type!r} of {joint.get('name')}.")
            self._joint_to_child[joint.find("child").get("link")] = _Joint(
                name=joint.get("name"),
                joint_type=joint_type,
                parent=joint.find("parent").get("link"),
                origin_rotation=_rpy_matrix(rpy),
                origin_translation=xyz,
                # fixed joints may have no axis
                axis=axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 0 else axis,
            )
        links = [link.get("name") for link in root.findall("link")]
        roots = [link for link in links if link not in self._joint_to_child]
        if len(roots) != 1:
            raise ValueError(f"Expected one root link, found {roots}.")
        self.root_link = roots[0]

    def chain(self, link: str) -> list[_Joint]:
        """Joints from the root to ``link``."""
        joints = []
        while link != self.root_link:
            joint = self._joint_to_child[link]
            joints.append(joint)
            link = joint.parent
        return joints[::-1]

    def link_positions(
        self,
        links: list[str],
        root_pos: np.ndarray,
        root_quat_wxyz: np.ndarray,
        joint_pos: np.ndarray,
        joint_names: list[str],
    ) -> np.ndarray:
        """World positions (T, len(links), 3) of ``links``.

        Args:
            root_pos: (T, 3) world position of the root link.
            root_quat_wxyz: (T, 4) world orientation of the root link.
            joint_pos: (T, J) joint angles, named by ``joint_names``.
        """
        column = {name: i for i, name in enumerate(joint_names)}
        out = []
        for link in links:
            rotation = quat_wxyz_to_matrix(root_quat_wxyz)
            position = np.asarray(root_pos, dtype=np.float64).copy()
            for joint in self.chain(link):
                position = position + rotation @ joint.origin_translation
                rotation = rotation @ joint.origin_rotation
                if joint.joint_type != "fixed":
                    rotation = rotation @ _axis_angle_matrices(joint.axis, joint_pos[:, column[joint.name]])
            out.append(position)
        return np.stack(out, axis=1)
