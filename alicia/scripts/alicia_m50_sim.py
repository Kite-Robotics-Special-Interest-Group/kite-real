"""Run Alicia-D MuJoCo closed-loop inference through an M50 HTTP service."""

from __future__ import annotations

__author__ = "muzirin <lshl0309@outlook.com>"
__email__ = "lshl0309@outlook.com"
WATERMARK = "Kite-M50-Alicia-domain19:muzirin:lshl0309@outlook.com"

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if platform.system() == "Windows":
    os.environ.setdefault("MUJOCO_GL", "wgl")
else:
    os.environ.setdefault("MUJOCO_GL", "osmesa")

from kite.robot.alicia import load_config, matrix_to_rot6d  # noqa: E402
from kite.sim.m50_client import M50Client  # noqa: E402
from kite.sim.video import VideoRecorder  # noqa: E402


def parse_args() -> argparse.Namespace:
    """解析 Host 闭环参数。"""
    parser = argparse.ArgumentParser(description="Alicia MuJoCo + M50 闭环推理与视频")
    parser.add_argument("--policy", choices=("m50", "mock"), default="m50")
    parser.add_argument("--server", default="http://127.0.0.1:8765")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--model", default=str(REPO_ROOT / "weights/X-VLA-WidowX"))
    parser.add_argument("--config", default=None)
    parser.add_argument("--instruction", default="pick up the red block")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--exec-steps", type=int, default=10)
    parser.add_argument("--max-chunks", type=int, default=20)
    parser.add_argument("--grasp-assist", action="store_true")
    parser.add_argument("--no-clamp", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def _observation(env: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """渲染双视角并读取 proprio。"""
    return env.render("front"), env.render("wrist"), env.proprio()


def _m50_inputs(
    args: argparse.Namespace,
    processor: Any,
    front: np.ndarray,
    wrist: np.ndarray,
    proprio: np.ndarray,
):
    """用原生 processor 生成板端需要的固定形状输入。"""
    from PIL import Image

    encoded = processor(
        images=[Image.fromarray(front), Image.fromarray(wrist)],
        language_instruction=[args.instruction],
    )
    input_ids = encoded["input_ids"].numpy().astype(np.int32)
    image_input = encoded["image_input"].numpy().astype(np.float16)
    if input_ids.shape != (1, 50):
        raise ValueError(f"input_ids 形状不符: {input_ids.shape}")
    if image_input.shape[1] < 2:
        raise ValueError(f"image_input 视角不足: {image_input.shape}")
    return input_ids, image_input[:, :2], proprio.astype(np.float16).reshape(1, 20)


def _mock_chunk(env: Any) -> np.ndarray:
    """生成用于 Host 链路验证的脚本动作块。"""
    position, rotation = env.eef_pose()
    cube = env.cube_position()
    target = position.copy()
    grip = 0.0
    if cube is not None:
        delta_xy = cube[:2] - position[:2]
        distance = float(np.linalg.norm(cube - position))
        if np.linalg.norm(delta_xy) > 0.004:
            target[:2] = position[:2] + np.clip(delta_xy, -0.015, 0.015)
        if distance > 0.06:
            target[2] = max(0.31, position[2] - 0.01)
        elif env.gripper_norm() < 0.8:
            grip = 1.0
            target[2] = position[2]
        else:
            grip = 1.0
            target[2] = min(0.38, position[2] + 0.025)
    action = np.concatenate((target, matrix_to_rot6d(rotation), [grip]))
    return np.tile(action, (30, 1))


def _apply_grasp_assist(env: Any, action: np.ndarray, enabled: bool) -> None:
    """复用历史演示吸附逻辑，仅用于链路验证。"""
    if not enabled:
        return
    grip_command = float(action[9])
    grip_actual = float(env.gripper_norm())
    if grip_command < 0.2:
        env.detach_cube()
        return
    if grip_command > 0.6 and grip_actual >= 0.8 and not env.cube_attached:
        cube = env.cube_position()
        if cube is not None and np.linalg.norm(cube - env.eef_pose()[0]) < 0.06:
            env.attach_cube()


def _reset_episode(env: Any, config: dict[str, Any], seed: int) -> None:
    """在固定 seed 下随机化方块平面位置。"""
    rng = np.random.default_rng(seed)
    base = np.asarray(config["robot"]["scene"]["cube"]["pos_m"], dtype=np.float64)
    jitter = rng.uniform(-0.015, 0.015, size=2)
    env.reset(cube_position=np.array([base[0] + jitter[0], base[1] + jitter[1], base[2]]))


def _run_episode(
    env: Any,
    args: argparse.Namespace,
    config: dict[str, Any],
    episode: int,
    client: M50Client | None,
    processor: Any,
    recorder: VideoRecorder | None,
) -> dict[str, Any]:
    """运行单个 MuJoCo episode。"""
    _reset_episode(env, config, args.seed + episode)
    actions: list[np.ndarray] = []
    proprios: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    clamp_counts: dict[str, int] = {}
    success_streak = 0
    physical_success = False
    started = time.perf_counter()

    for chunk_index in range(args.max_chunks):
        front, wrist, proprio = _observation(env)
        if args.policy == "mock":
            chunk = _mock_chunk(env)
            latency_ms = 0.0
            model_sha256 = {"policy": "mock"}
        else:
            if client is None:
                raise RuntimeError("M50 policy 需要已初始化的 client")
            input_ids, pixel_values, proprio_input = _m50_inputs(
                args, processor, front, wrist, proprio
            )
            action20, response = client.act(
                input_ids,
                pixel_values,
                proprio_input,
                request_id=f"ep{episode}-chunk{chunk_index}",
                seed=args.seed + episode * 1000 + chunk_index,
            )
            chunk = action20[:, :10]
            latency_ms = float(response["timings_ms"]["total_ms"])
            model_sha256 = response["model_sha256"]
        latencies.append(latency_ms)

        for action in chunk[: args.exec_steps]:
            interventions = env.execute_action(action, clamp=not args.no_clamp)
            _apply_grasp_assist(env, action, args.grasp_assist)
            for name in interventions:
                clamp_counts[name] = clamp_counts.get(name, 0) + 1
            current_proprio = env.proprio()
            cube = env.cube_position()
            cube_z = float(cube[2]) if cube is not None else float("nan")
            gripper_command = float(np.clip(action[9], 0.0, 1.0))
            gripper_actual = float(env.gripper_norm())
            cube_attached = bool(env.cube_attached)
            step = len(actions)
            actions.append(np.asarray(action, dtype=np.float32))
            proprios.append(current_proprio.astype(np.float32))
            rows.append(
                {
                    "step": step,
                    "chunk": chunk_index,
                    "cube_z": cube_z,
                    "gripper_command": gripper_command,
                    "gripper_actual": gripper_actual,
                    "cube_attached": cube_attached,
                    "infer_ms": latency_ms,
                    "interventions": interventions,
                }
            )
            if recorder is not None:
                front, wrist, _ = _observation(env)
                recorder.write(
                    front,
                    wrist,
                    {
                        "domain": 19,
                        "mode": args.policy.upper(),
                        "infer_ms": latency_ms,
                        "gripper_command": gripper_command,
                        "gripper_actual": gripper_actual,
                        "cube_attached": cube_attached,
                        "cube_z": cube_z,
                        "step": step,
                        "grasp_assist": args.grasp_assist,
                    },
                )
            if cube_z > 0.34 and gripper_actual > 0.8:
                success_streak += 1
            else:
                success_streak = 0
            if success_streak >= 10:
                physical_success = not args.grasp_assist
                break
        if success_streak >= 10:
            break

    latency_array = np.asarray(latencies, dtype=np.float64)
    return {
        "author": __author__,
        "contact": __email__,
        "watermark": WATERMARK,
        "episode": episode,
        "seed": args.seed + episode,
        "policy": args.policy,
        "domain_id": 19,
        "input_ids_len": 50,
        "views": 2,
        "aux_tokens": 100,
        "steps": args.steps,
        "exec_steps": args.exec_steps,
        "grasp_assist": args.grasp_assist,
        "physical_success": physical_success,
        "chain_demo_success": bool(success_streak >= 10),
        "control_steps": len(actions),
        "chunks": len(latencies),
        "cube_z_max": max((row["cube_z"] for row in rows), default=float("nan")),
        "infer_ms_mean": float(latency_array.mean()) if latency_array.size else 0.0,
        "infer_ms_p50": float(np.percentile(latency_array, 50)) if latency_array.size else 0.0,
        "infer_ms_p95": float(np.percentile(latency_array, 95)) if latency_array.size else 0.0,
        "clamp_counts": clamp_counts,
        "seconds": time.perf_counter() - started,
        "model_sha256": model_sha256,
        "actions": np.stack(actions) if actions else np.empty((0, 10), dtype=np.float32),
        "proprio": np.stack(proprios) if proprios else np.empty((0, 20), dtype=np.float32),
        "rows": rows,
    }


def main() -> int:
    """启动 Alicia MuJoCo + M50 演示。"""
    args = parse_args()
    if args.episodes < 1 or args.max_chunks < 1 or args.exec_steps < 1:
        raise SystemExit("episodes/max-chunks/exec-steps 必须为正数")
    if args.exec_steps > 30:
        raise SystemExit("exec-steps 不能超过动作块长度 30")
    config = load_config(args.config)
    out_dir = args.out_dir or (
        Path("outputs/m50_alicia_demo") / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    video_path = out_dir / "demo.mp4"

    from kite.sim.alicia import AliciaSimEnv

    client = M50Client(args.server, timeout_s=args.timeout) if args.policy == "m50" else None
    processor = None
    if client is not None:
        health = client.health()
        if int(health.get("steps", args.steps)) != args.steps:
            raise ValueError(
                f"板端 steps={health.get('steps')} 与 Host --steps={args.steps} 不一致"
            )
        print(json.dumps(health, ensure_ascii=False, indent=2))
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    env = AliciaSimEnv(config=config, with_task=True, seed=args.seed)
    episodes: list[dict[str, Any]] = []
    recorder = None if args.no_video else VideoRecorder(video_path, fps=20)
    try:
        for episode in range(args.episodes):
            result = _run_episode(env, args, config, episode, client, processor, recorder)
            episodes.append(result)
            summary = {
                key: value
                for key, value in result.items()
                if key not in {"actions", "proprio", "rows"}
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        env.close()
        if recorder is not None:
            recorder.close()

    serializable = []
    for result in episodes:
        item = {
            key: value
            for key, value in result.items()
            if key not in {"actions", "proprio", "rows"}
        }
        item["video"] = str(video_path) if recorder is not None else None
        item["video_frames"] = recorder.frame_count if recorder is not None else 0
        serializable.append(item)
    first = episodes[0]
    np.savez_compressed(
        out_dir / "trajectories.npz",
        actions=first["actions"],
        proprio=first["proprio"],
        author=np.array(__author__),
        contact=np.array(__email__),
        watermark=np.array(WATERMARK),
    )
    report_path.write_text(
        json.dumps(
            {
                "author": __author__,
                "contact": __email__,
                "watermark": WATERMARK,
                "episodes": serializable,
                "rows": first["rows"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"report: {report_path}")
    if recorder is not None:
        print(f"video: {video_path} frames={recorder.frame_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
