"""Validate teleop episodes against the X-VLA training input contract.

Checks action/proprio shapes, interleaved rot6d, JPEG observations, required
metadata, episode-level splits and 30x20 padded chunks.

Example:
    python scripts/check_teleop_format.py --root outputs/alicia_teleop
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kite.robot.alicia import rot6d_to_matrix  # noqa: E402
from scripts.train_alicia_softprompt import (  # noqa: E402
    build_chunk,
    build_samples,
)

REQUIRED_META = (
    "episode_id",
    "instruction",
    "instruction_en",
    "task_id",
    "fps",
    "action_layout",
    "rot6d",
    "units",
    "renderer",
    "depth_unit",
    "camera_intrinsics",
    "camera_extrinsics",
    "source",
    "controller",
    "grasp_assist",
    "frames",
    "split",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查遥操作数据是否符合 X-VLA 训练格式")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "outputs/alicia_teleop")
    return parser.parse_args()


def main() -> int:
    root = parse_args().root
    episodes = sorted(path for path in root.iterdir() if (path / "meta.json").exists())
    errors: list[str] = []
    warnings: list[str] = []
    actions = 0
    images = 0
    max_rot_error = 0.0
    max_abs_xyz = 0.0
    grips: list[np.ndarray] = []

    for episode in episodes:
        meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
        for key in REQUIRED_META:
            if key not in meta:
                errors.append(f"{episode.name}: missing {key}")
        if meta.get("rot6d") != "interleaved":
            errors.append(f"{episode.name}: rot6d={meta.get('rot6d')}")
        if int(meta.get("fps", 0)) != 20:
            errors.append(f"{episode.name}: fps={meta.get('fps')}")
        action = np.load(episode / "action.npy")
        proprio = np.load(episode / "proprio.npy")
        if action.ndim != 2 or action.shape[1] != 10:
            errors.append(f"{episode.name}: action {action.shape}")
        if proprio.shape != (len(action), 20):
            errors.append(f"{episode.name}: proprio {proprio.shape}")
        if not np.isfinite(action).all() or not np.isfinite(proprio).all():
            errors.append(f"{episode.name}: non-finite values")
        if not np.allclose(proprio[:, 10:], 0.0):
            errors.append(f"{episode.name}: proprio tail is not zero")
        grips.append(action[:, 9])
        max_abs_xyz = max(max_abs_xyz, float(np.abs(action[:, :3]).max()))
        for index in range(0, len(action), max(1, len(action) // 20)):
            rotation = rot6d_to_matrix(action[index, 3:9])
            max_rot_error = max(
                max_rot_error, float(np.abs(rotation @ rotation.T - np.eye(3)).max())
            )
        frames = meta.get("frames", [])
        if not isinstance(frames, list):
            errors.append(f"{episode.name}: frames is not a list")
            continue
        for index in frames:
            for view in ("front", "wrist"):
                path = episode / "obs" / f"{index:04d}_{view}.jpg"
                if not path.exists():
                    errors.append(f"{episode.name}: missing {path.name}")
                    continue
                with Image.open(path) as image:
                    if image.size != (224, 224) or image.mode != "RGB":
                        errors.append(f"{episode.name}: {path.name} {image.size} {image.mode}")
                images += 1
        actions += len(action)

    split_path = root / "splits.json"
    if not split_path.exists():
        errors.append("missing splits.json")
        train, val = [], []
    else:
        split = json.loads(split_path.read_text(encoding="utf-8"))
        train, val = split.get("train", []), split.get("val", [])
        if set(train) & set(val):
            errors.append("train/val overlap")
        if set(train) | set(val) != {episode.name for episode in episodes}:
            errors.append("split does not cover all episodes")
        for episode in episodes:
            meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
            expected = "val" if episode.name in val else "train"
            if meta.get("split") != expected:
                errors.append(f"{episode.name}: meta split != {expected}")

    train_samples = build_samples(root, train)
    val_samples = build_samples(root, val)
    if train_samples:
        chunk = build_chunk(train_samples[0]["actions"], train_samples[0]["index"])
        if chunk.shape != (30, 20):
            errors.append(f"chunk shape {chunk.shape}")
        if not np.allclose(chunk[:, 10:], 0.0):
            errors.append("chunk second arm is not zero")
    grip = np.concatenate(grips) if grips else np.array([])
    if grip.size and (grip.min() < 0.0 or grip.max() > 1.0):
        errors.append("gripper outside [0,1]")

    print(
        f"episodes={len(episodes)} actions={actions} images={images} "
        f"train_samples={len(train_samples)} val_samples={len(val_samples)}"
    )
    grip_range = f"{float(grip.min())}..{float(grip.max())}" if grip.size else "empty"
    print(f"grip={grip_range} max_rot_error={max_rot_error:.2e} max_abs_xyz={max_abs_xyz:.3f}")
    if max_abs_xyz > 0.75:
        warnings.append(f"max |xyz|={max_abs_xyz:.3f} 超出工作空间上界 0.75")
    for warning in warnings:
        print(f"WARN {warning}")
    for error in errors:
        print(f"FAIL {error}")
    print("PASS" if not errors else f"FAILED {len(errors)}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
