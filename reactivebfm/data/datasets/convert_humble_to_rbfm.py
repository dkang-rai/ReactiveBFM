"""Convert HuMBLE G1 motion clips (HDF5) into a ReactiveBFM planner dataset with velocity commands.

Each HuMBLE clip (``robot_data/trajectory_data`` of a ``.h5`` file) holds the retargeted G1 motion and, per frame,
the annotated velocity command of the performer (``cmd_lin_vel_xy`` in the heading frame, ``cmd_ang_vel_z``). The
clips are resampled to ``--fps`` and written in the 36-dim G1 format of ``reactivebfm/data/README.md``:

- ``motion`` (T, 36): root position (world, Z-up), root quaternion (xyzw), 29 joint positions in actuator order; or,
  with ``--root_representation velocity``, the root as heading-frame velocities, height, yaw rate and gravity
  direction (see root_representation.py). The representation is recorded in ``split_summary.json``.
- ``command`` (T, 3): longitudinal and lateral velocity (heading frame) and turn rate, for ``--cond_mode command``.
- ``text``: one placeholder caption, since the loaders keep only captioned clips.

The loaders draw one random window per clip and epoch, which suits many short clips. HuMBLE clips last minutes, so
each clip is cut into consecutive segments of about ``--segment_s`` seconds (``<clip>__seg<k>``): an epoch then
covers the data in proportion to its duration and fills large batches. Splits are drawn per clip pair: a clip, its
mirrored copy (``<name>_mirrored``) and all their segments share a split. ``Mean.npy`` and ``Std.npy`` are computed
over the training frames.

Example:
    python -m reactivebfm.data.datasets.convert_humble_to_rbfm \
        --input_dir /path/to/may15_july10_walk_mirror_v2 \
        --output_dir $REACTIVEBFM_DATASET_ROOT/humble_walk_g1_36dim
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path

import h5py
import numpy as np

from reactivebfm.data.datasets.root_representation import REPRESENTATIONS, position_to_velocity

# The 29-DoF actuator order of the 36-dim format (reactivebfm/data/README.md).
G1_JOINT_ORDER = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]  # fmt: skip
MIRROR_SUFFIX = "_mirrored"
SEGMENT_SEPARATOR = "__seg"


def pair_name(name: str) -> str:
    """The clip pair of a clip or segment name: the clip name without its segment and mirror suffixes."""
    return name.split(SEGMENT_SEPARATOR)[0].removesuffix(MIRROR_SUFFIX)


def segment_bounds(num_frames: int, segment_frames: int) -> list[tuple[int, int]]:
    """Consecutive segments of about ``segment_frames``; a short remainder is merged into the last segment."""
    if segment_frames <= 0 or num_frames < 2 * segment_frames:
        return [(0, num_frames)]
    starts = list(range(0, num_frames - segment_frames + 1, segment_frames))
    bounds = [(start, start + segment_frames) for start in starts]
    bounds[-1] = (bounds[-1][0], num_frames)
    return bounds


def continuous_quaternions(quat: np.ndarray) -> np.ndarray:
    """Flips signs so that consecutive quaternions lie in the same hemisphere."""
    quat = quat.copy()
    for i in range(1, len(quat)):
        if np.dot(quat[i - 1], quat[i]) < 0.0:
            quat[i] = -quat[i]
    return quat


def resample(values: np.ndarray, time: np.ndarray, query: np.ndarray) -> np.ndarray:
    flat = values.reshape(len(values), -1)
    out = np.stack([np.interp(query, time, flat[:, i]) for i in range(flat.shape[1])], axis=-1)
    return out.reshape(len(query), *values.shape[1:])


def convert_clip(path: Path, fps: float, root_body: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns the motion (T, 36) and the commands (T, 3) of a clip, resampled to ``fps``."""
    with h5py.File(path, "r") as file:
        data = file["robot_data/trajectory_data"]
        time = data["time"][:].astype(np.float64)
        joint_labels = [label.decode() for label in data["joints/labels"][:]]
        joint_pos = data["joints/pos"][:]
        body_labels = [label.decode() for label in data["bodies/labels"][:]]
        root = body_labels.index(root_body)
        root_pos = data["bodies/pos_w"][:, root]
        root_quat_wxyz = data["bodies/quat_w"][:, root]
        command = np.concatenate([data["cmd_lin_vel_xy"][:], data["cmd_ang_vel_z"][:][:, None]], axis=-1)

    names = [label.removesuffix("_joint") for label in joint_labels]
    missing = [name for name in G1_JOINT_ORDER if name not in names]
    if missing:
        raise KeyError(f"{path.name} has no joints {missing}.")
    joint_pos = joint_pos[:, [names.index(name) for name in G1_JOINT_ORDER]]

    query = np.arange(time[0], time[-1] + 1e-9, 1.0 / fps)
    quat = resample(continuous_quaternions(root_quat_wxyz / np.linalg.norm(root_quat_wxyz, axis=-1, keepdims=True)), time, query)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    motion = np.concatenate(
        [resample(root_pos, time, query), quat[:, [1, 2, 3, 0]], resample(joint_pos, time, query)], axis=-1
    )
    return motion.astype(np.float32), resample(command, time, query).astype(np.float32)


def split_pairs(names: list[str], val_pairs: int, test_pairs: int, seed: int) -> dict[str, list[str]]:
    """Assigns clips to train / val / test per pair of a clip and its mirror."""
    pairs = sorted({pair_name(name) for name in names})
    random.Random(seed).shuffle(pairs)
    if val_pairs + test_pairs >= len(pairs):
        raise ValueError(f"{len(pairs)} clip pairs cannot hold {val_pairs} val and {test_pairs} test pairs.")
    split_of_pair = {pair: "val" for pair in pairs[:val_pairs]}
    split_of_pair.update({pair: "test" for pair in pairs[val_pairs : val_pairs + test_pairs]})
    splits = {"train": [], "val": [], "test": []}
    for name in sorted(names):
        splits[split_of_pair.get(pair_name(name), "train")].append(name)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", required=True, help="Folder of HuMBLE .h5 clips (searched recursively).")
    parser.add_argument("--output_dir", required=True, help="Dataset folder to write.")
    parser.add_argument("--fps", type=float, default=50.0, help="Frame rate of the converted clips.")
    parser.add_argument("--root_body", default="base", help="Body whose pose is the root of the 36-dim format.")
    parser.add_argument(
        "--root_representation",
        choices=REPRESENTATIONS,
        default="position",
        help="Root as world position and orientation, or as heading-frame velocities (root_representation.py).",
    )
    parser.add_argument("--caption", default="walk", help="Placeholder caption of every clip.")
    parser.add_argument(
        "--segment_s", type=float, default=8.0, help="Approximate segment length in seconds; 0 keeps whole clips."
    )
    parser.add_argument("--val_pairs", type=int, default=3, help="Clip pairs (clip + mirror) held out for val.")
    parser.add_argument("--test_pairs", type=int, default=3, help="Clip pairs (clip + mirror) held out for test.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the split.")
    args = parser.parse_args()

    paths = sorted(Path(args.input_dir).expanduser().rglob("*.h5"))
    if not paths:
        raise FileNotFoundError(f"No .h5 clips under {args.input_dir}.")
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dict = {}
    segment_frames = round(args.segment_s * args.fps)
    for path in paths:
        motion, command = convert_clip(path, args.fps, args.root_body)
        if args.root_representation == "velocity":
            # from the whole clip, before segmenting, so every frame has its preceding frame
            motion = position_to_velocity(motion, args.fps)
        bounds = segment_bounds(len(motion), segment_frames)
        for index, (start, stop) in enumerate(bounds):
            name = path.stem if len(bounds) == 1 else f"{path.stem}{SEGMENT_SEPARATOR}{index:03d}"
            data_dict[name] = {
                "motion": motion[start:stop],
                "command": command[start:stop],
                "length": stop - start,
                "text": [{"caption": args.caption, "tokens": []}],
            }
    name_list = sorted(data_dict)
    with open(output_dir / "full_train.pkl", "wb") as file:
        pickle.dump(
            {
                "name_list": name_list,
                "length_list": [data_dict[name]["length"] for name in name_list],
                "data_dict": data_dict,
            },
            file,
        )

    splits = split_pairs(name_list, args.val_pairs, args.test_pairs, args.seed)
    for split, names in splits.items():
        (output_dir / f"{split}.txt").write_text("".join(f"{name}\n" for name in names))
    train_frames = np.concatenate([data_dict[name]["motion"] for name in splits["train"]])
    np.save(output_dir / "Mean.npy", train_frames.mean(axis=0))
    np.save(output_dir / "Std.npy", np.maximum(train_frames.std(axis=0), 1e-6))
    summary = {
        "source": str(Path(args.input_dir).expanduser()),
        "fps": args.fps,
        "root_body": args.root_body,
        "root_representation": args.root_representation,
        "segment_s": args.segment_s,
        "joint_order": G1_JOINT_ORDER,
        "command": ["lin_vel_x (heading frame)", "lin_vel_y (heading frame)", "ang_vel_z"],
        "segments": {split: len(names) for split, names in splits.items()},
        "clips": {split: len({n.split(SEGMENT_SEPARATOR)[0] for n in names}) for split, names in splits.items()},
        "frames": {split: int(sum(data_dict[n]["length"] for n in names)) for split, names in splits.items()},
        "splits": splits,
    }
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Converted {len(paths)} clips ({len(name_list)} segments) to {output_dir}: {summary['segments']} segments, {summary['frames']} frames.")


if __name__ == "__main__":
    main()
