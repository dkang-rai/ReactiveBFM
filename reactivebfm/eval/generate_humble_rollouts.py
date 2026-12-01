"""Generate kinematic motions with a velocity-command planner, for the HuMBLE FID evaluation.

The planner (trained with ``--cond_mode command``) generates motion autoregressively, chunk by chunk: each chunk of
``pred_len`` frames is conditioned on the last ``context_len`` frames it generated and on the velocity commands of
its frames. No physics is involved; foot positions come from the robot's URDF.

Protocols (``--protocol``), matching the HuMBLE policy evaluation:

- ``in_distribution``: every clip of ``--clips_dir`` (HuMBLE .h5 files), from its first ``context_len`` frames (taken
  from the clip), following the clip's annotated commands for the clip's length.
- ``out_of_distribution``: constant commands on the HuMBLE paper's G1 grid (three slices of the command space, 469
  commands). Each motion starts from a standing frame (``--standing_clip``, its first frame repeated), holds a zero
  command for ``--stand_s``, then the grid command.

The output has the layout of the HuMBLE policy recorders (eval_humble_fid_*_distribution.py in core), so core's
plot_fid.py evaluates it as it evaluates the policies: ``data/demo_<n>/{meta_data, robot_data, commands}`` and
``meta_data/{joint_labels, feet_labels}``.

Example:
    python -m reactivebfm.eval.generate_humble_rollouts --checkpoint save/<run>/model000100000.pt \\
        --clips_dir /path/to/may15_july10_walk_mirror_v2 --urdf /path/to/g1_halo_backpack_torso_base_feet.urdf \\
        --protocol in_distribution --output out/planner_in_distribution.hdf5
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from reactivebfm.data.datasets.convert_humble_to_rbfm import G1_JOINT_ORDER, convert_clip
from reactivebfm.data.datasets.root_representation import heading, position_to_velocity, velocity_to_position
from reactivebfm.eval.urdf_kinematics import URDFKinematics
from reactivebfm.model.motion_planner.inference import MOTION_DIM, _load_args, _load_stats
from reactivebfm.model.motion_planner.factory import create_model_and_diffusion_smooth
from reactivebfm.utils.training.models import load_saved_model
from reactivebfm.utils.training.sampling import TextConditionCFGSampleModel

FEET_LINKS = ["left_ankle_roll_link", "right_ankle_roll_link"]
STEP_DT = 0.02  # the policies' control step; HuMBLE's sampler plays a clip of duration T in ceil(T / STEP_DT) steps
# The command grid of the HuMBLE paper's G1 step-response evaluation.
LIN_VEL_VALUES = np.round(np.arange(-6, 7) * 0.22, 2)
ANG_VEL_VALUES = np.round(np.arange(-6, 7) * 0.28, 2)


def command_grid() -> np.ndarray:
    """Commands (longitudinal, lateral, turn rate) of the three slices, each command once: (469, 3)."""
    commands = [(lon, lat, 0.0) for lon in LIN_VEL_VALUES for lat in LIN_VEL_VALUES]
    commands += [(lon, 0.0, turn) for lon in LIN_VEL_VALUES for turn in ANG_VEL_VALUES]
    commands += [(0.0, lat, turn) for lat in LIN_VEL_VALUES for turn in ANG_VEL_VALUES]
    return np.array(list(dict.fromkeys(commands)), dtype=np.float32)


class CommandPlanner:
    """Batched autoregressive generation with a command-conditioned planner checkpoint."""

    def __init__(self, checkpoint: str, data_dir: str | None, device: str, use_ema: bool, guidance: float):
        self.args = _load_args(Path(checkpoint))
        if getattr(self.args, "cond_mode", "text") != "command":
            raise ValueError(f"{checkpoint} was not trained with --cond_mode command.")
        self.mean, self.std = _load_stats(self.args.dataset, data_dir or self.args.data_dir, None, None)
        self.relative_root_xy = bool(getattr(self.args, "relative_root_xy", False))
        # root representation of the training data (convert_humble_to_rbfm.py records it)
        summary = Path(data_dir or self.args.data_dir).expanduser() / "split_summary.json"
        self.representation = (
            json.loads(summary.read_text()).get("root_representation", "position") if summary.is_file() else "position"
        )
        if self.representation == "velocity" and self.relative_root_xy:
            raise ValueError("relative_root_xy applies to root positions; the dataset stores root velocities.")
        self.context_len, self.pred_len = int(self.args.context_len), int(self.args.pred_len)
        self.device = torch.device(device)
        model, self.process = create_model_and_diffusion_smooth(self.args, data=None)
        load_saved_model(model, checkpoint, use_avg=use_ema)
        model.eval().to(self.device)
        self.guidance = float(guidance)
        self.model = TextConditionCFGSampleModel(model) if self.guidance != 1.0 else model

    @torch.inference_mode()
    def generate_chunk(self, prefix: np.ndarray, command: np.ndarray) -> np.ndarray:
        """Next ``pred_len`` frames (B, pred_len, 36) after ``prefix`` (B, context_len, 36), raw units."""
        batch = len(prefix)
        normalized = (prefix - self.mean) / self.std
        offset = np.zeros((batch, 1, 2), dtype=np.float32)
        if self.relative_root_xy:
            # as in training: root xy relative to the first frame of the window, in normalized units
            offset = normalized[:, :1, :2].copy()
            normalized[..., :2] -= offset
        y = {
            "prefix": torch.from_numpy(normalized.transpose(0, 2, 1)[:, :, None, :]).float().to(self.device),
            "mask": torch.ones((batch, 1, 1, self.pred_len), dtype=torch.bool, device=self.device),
            "lengths": torch.full((batch,), self.pred_len, dtype=torch.long, device=self.device),
            "command": torch.from_numpy(command).float().to(self.device),
        }
        if self.guidance != 1.0:
            y["scale"] = torch.full((batch,), self.guidance, device=self.device)
        sampled = self.process.p_sample_loop_gt_prefix(
            self.model, (batch, MOTION_DIM, 1, self.pred_len), model_kwargs={"y": y}, device=self.device, progress=False
        )
        out = sampled[:, :, 0, :].permute(0, 2, 1).cpu().numpy()
        out[..., :2] += offset
        return (out * self.std + self.mean).astype(np.float32)

    def rollout(self, prefix: np.ndarray, commands: np.ndarray, num_frames: int) -> np.ndarray:
        """Motions (B, num_frames, 36): ``prefix`` (B, context_len, 36), then chunks following ``commands``.

        ``commands`` (B, >= num_frames, 3) gives the command of every frame; the prefix frames' commands are unused.
        """
        motion = [prefix]
        length = self.context_len
        while length < num_frames:
            context = np.concatenate(motion, axis=1)[:, -self.context_len :]
            command = commands[:, length : length + self.pred_len]
            if command.shape[1] < self.pred_len:
                command = np.concatenate(
                    [command, np.repeat(command[:, -1:], self.pred_len - command.shape[1], axis=1)], axis=1
                )
            motion.append(self.generate_chunk(context, command))
            length += self.pred_len
        return np.concatenate(motion, axis=1)[:, :num_frames]


def quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
    return quat[..., [3, 0, 1, 2]]


def angular_velocity_world(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity from a quaternion trajectory: 2 * dq/dt * q^-1."""
    quat = quat_wxyz.copy()
    for i in range(1, len(quat)):
        if np.dot(quat[i - 1], quat[i]) < 0:
            quat[i] = -quat[i]
    dq = np.gradient(quat, dt, axis=0)
    w, x, y, z = np.moveaxis(quat, -1, 0)
    dw, dx, dy, dz = np.moveaxis(dq, -1, 0)
    # vector part of dq * conj(q)
    return 2.0 * np.stack(
        [-dw * x + dx * w - dy * z + dz * y, -dw * y + dx * z + dy * w - dz * x, -dw * z - dx * y + dy * x + dz * w],
        axis=-1,
    )


def heading_frame_velocity(root_pos: np.ndarray, root_quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """(T, 3): longitudinal and lateral velocity in the heading frame, and turn rate."""
    w, x, y, z = np.moveaxis(root_quat_wxyz, -1, 0)
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    velocity = np.gradient(root_pos[:, :2], dt, axis=0)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * velocity[:, 0] + s * velocity[:, 1], -s * velocity[:, 0] + c * velocity[:, 1],
                     np.gradient(yaw, dt)], axis=-1)  # fmt: skip


def write_episode(file, index, motion, command, meta, fk, joint_labels, dt):
    """One episode in the layout of the HuMBLE policy recorders."""
    root_pos = motion[:, :3]
    root_quat = quat_xyzw_to_wxyz(motion[:, 3:7])
    root_quat /= np.linalg.norm(root_quat, axis=-1, keepdims=True)
    joint_pos = motion[:, 7:]
    episode = file.create_group(f"data/demo_{index}")
    meta_group = episode.create_group("meta_data")
    for name, value in meta.items():
        meta_group.create_dataset(name, data=value if isinstance(value, np.ndarray) else [value])
    robot = episode.create_group("robot_data")
    robot.create_dataset("time", data=np.arange(len(motion), dtype=np.float32) * dt)
    robot.create_dataset("joint_pos", data=joint_pos, compression="gzip")
    robot.create_dataset("joint_vel", data=np.gradient(joint_pos, dt, axis=0).astype(np.float32), compression="gzip")
    robot.create_dataset("root_pos_w", data=root_pos, compression="gzip")
    robot.create_dataset("root_quat_w", data=root_quat.astype(np.float32), compression="gzip")
    robot.create_dataset("root_lin_vel_w", data=np.gradient(root_pos, dt, axis=0).astype(np.float32), compression="gzip")
    robot.create_dataset("root_ang_vel_w", data=angular_velocity_world(root_quat, dt).astype(np.float32), compression="gzip")
    feet = fk.link_positions(FEET_LINKS, root_pos, root_quat, joint_pos, joint_labels)
    robot.create_dataset("feet_pos_w", data=feet.astype(np.float32), compression="gzip")
    commands = episode.create_group("commands")
    commands.create_dataset("cmd_lin_vel_xy", data=command[:, :2].astype(np.float32))
    commands.create_dataset("cmd_ang_vel_z", data=command[:, 2].astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=None, help="Planner checkpoint (model*.pt next to args.json).")
    parser.add_argument(
        "--ground_truth",
        action="store_true",
        help="in_distribution: write the clips themselves instead of generated motions, to check the pipeline (an FID"
        " of these against the dataset is about 0).",
    )
    parser.add_argument("--clips_dir", required=True, help="Folder of HuMBLE .h5 clips (the source of the dataset).")
    parser.add_argument("--urdf", required=True, help="URDF of the robot, rooted at the dataset's root body.")
    parser.add_argument("--protocol", choices=["in_distribution", "out_of_distribution"], default="in_distribution")
    parser.add_argument("--output", required=True, help="HDF5 file to write.")
    parser.add_argument("--data_dir", default=None, help="Converted dataset (normalization). Defaults to training's.")
    parser.add_argument("--clips", nargs="*", default=None, help="Clip names to generate (default: all).")
    parser.add_argument("--guidance", type=float, default=1.0, help="Classifier-free guidance scale (1: none).")
    parser.add_argument("--no_ema", action="store_true", help="Use the raw weights instead of the EMA weights.")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed (recorded as the episode's seed).")
    parser.add_argument("--batch_size", type=int, default=256, help="Motions generated together.")
    parser.add_argument("--standing_clip", default=None, help="out_of_distribution: clip whose first frame stands.")
    parser.add_argument("--stand_s", type=float, default=1.0, help="out_of_distribution: zero command before the step.")
    parser.add_argument("--settle_s", type=float, default=3.0, help="out_of_distribution: time until steady state.")
    parser.add_argument("--steady_s", type=float, default=60.0, help="out_of_distribution: steady-state time.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.ground_truth and args.protocol != "in_distribution":
        parser.error("--ground_truth needs --protocol in_distribution.")
    if not args.ground_truth and args.checkpoint is None:
        parser.error("--checkpoint is required unless --ground_truth.")
    planner = None if args.ground_truth else CommandPlanner(
        args.checkpoint, args.data_dir, args.device, not args.no_ema, args.guidance
    )
    context_len = 1 if planner is None else planner.context_len
    fps = 1.0 / STEP_DT
    fk = URDFKinematics(args.urdf)
    joint_labels = [f"{name}_joint" for name in G1_JOINT_ORDER]
    paths = {path.name: path for path in sorted(Path(args.clips_dir).expanduser().rglob("*.h5"))}
    if args.clips:
        names = [name if name.endswith(".h5") else f"{name}.h5" for name in args.clips]
        paths = {name: paths[name] for name in names}

    episodes = []  # (prefix, commands, num_frames, meta)
    starts = []  # world position (xy) and heading of each motion's first frame, to integrate root velocities

    def planner_prefix(world_motion: np.ndarray) -> np.ndarray:
        """The first context frames of a motion in the planner's root representation."""
        if planner is not None and planner.representation == "velocity":
            return position_to_velocity(world_motion, fps)[:context_len]
        return world_motion[:context_len]

    if args.protocol == "in_distribution":
        for name, path in paths.items():
            motion, command = convert_clip(path, fps, "base")
            with h5py.File(path, "r") as file:
                time = file["robot_data/trajectory_data/time"][:]
            # the policies follow a clip for ceil(T / STEP_DT) steps
            num_frames = min(len(motion), math.ceil(round((time[-1] - time[0]) / STEP_DT, 6)))
            meta = {"clip": name}
            # with --ground_truth, the whole clip is the "prefix"
            episodes.append((motion if planner is None else planner_prefix(motion), command, num_frames, meta))
            starts.append((motion[0, :2], heading(motion[:1])[0]))
    else:
        standing = args.standing_clip or next(iter(paths))
        motion, _ = convert_clip(paths[standing if standing.endswith(".h5") else f"{standing}.h5"], fps, "base")
        start = (motion[0, :2], heading(motion[:1])[0])
        prefix = planner_prefix(np.repeat(motion[:1], max(context_len, 2), axis=0))
        step_index = round(args.stand_s / STEP_DT)
        settle_steps = round(args.settle_s / STEP_DT)
        num_frames = step_index + settle_steps + round(args.steady_s / STEP_DT)
        for grid_command in command_grid():
            command = np.zeros((num_frames, 3), dtype=np.float32)
            command[step_index:] = grid_command
            meta = {"command": grid_command, "step_index": np.array([step_index]), "settle_steps": np.array([settle_steps])}
            episodes.append((prefix, command, num_frames, meta))
            starts.append(start)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    errors = []
    with h5py.File(args.output, "w") as file:
        meta_group = file.create_group("meta_data")
        meta_group.create_dataset("joint_labels", data=joint_labels)
        meta_group.create_dataset("feet_labels", data=FEET_LINKS)
        for start in range(0, len(episodes), args.batch_size):
            batch = episodes[start : start + args.batch_size]
            longest = max(num_frames for _, _, num_frames, _ in batch)
            commands = np.stack(
                [np.concatenate([c, np.repeat(c[-1:], max(0, longest - len(c)), axis=0)])[:longest] for _, c, _, _ in batch]
            )
            if planner is None:
                motions = [prefix for prefix, _, _, _ in batch]
            else:
                motions = planner.rollout(np.stack([p for p, _, _, _ in batch]), commands, longest)
            for offset, ((_, command, num_frames, meta), motion) in enumerate(zip(batch, motions)):
                if planner is not None and planner.representation == "velocity":
                    motion = velocity_to_position(motion, fps, *starts[start + offset])
                motion, command = motion[:num_frames], command[:num_frames]
                source = "ground_truth" if planner is None else os.path.abspath(args.checkpoint)
                policy_type = "ground_truth" if planner is None else "planner"
                meta = {"policy_type": policy_type, "policy_run": source, "seed": str(args.seed), **meta}
                write_episode(file, start + offset, motion, command, meta, fk, joint_labels, STEP_DT)
                root_quat = quat_xyzw_to_wxyz(motion[:, 3:7])
                velocity = heading_frame_velocity(motion[:, :3], root_quat, STEP_DT)
                skip = round(1.0 / STEP_DT)
                errors.append(np.abs(velocity[skip:] - command[skip:]).mean(axis=0))
            print(f"[INFO] {min(start + len(batch), len(episodes))}/{len(episodes)} motions")
    errors = np.array(errors)
    print(
        f"[INFO] Wrote {len(episodes)} motions to {args.output}. Mean |velocity - command| after 1 s: "
        f"longitudinal {errors[:, 0].mean():.3f} m/s, lateral {errors[:, 1].mean():.3f} m/s, "
        f"turn {errors[:, 2].mean():.3f} rad/s"
    )


if __name__ == "__main__":
    main()
