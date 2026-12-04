"""Real Alicia-D teleoperation GUI for collecting X-VLA demonstrations.

The window shows the live front/wrist cameras, gamepad state and a short usage
guide. The gamepad moves an absolute TCP target; the first input starts a new
episode; A/Start finishes and asks whether to save. ``--execute`` must be
passed explicitly to send motion to the robot.

Example:
    python scripts/alicia_real_teleop_gui.py --port COM3 --execute
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kite.robot.alicia import (  # noqa: E402
    AliciaSdkClient,
    Workspace,
    clamp_action10,
    load_config,
    matrix_to_rot6d,
    yaw_matrix,
)
from scripts.alicia_teleop_collect import (  # noqa: E402
    BACK,
    DPAD_LEFT,
    DPAD_RIGHT,
    LB,
    RB,
    START,
    A,
    B,
    GamepadReader,
    GamepadState,
    X,
    Y,
    _load_tasks,
)
from scripts.gamepad_overlay import draw_gamepad  # noqa: E402

FRAME_W, FRAME_H = 224, 224
DISPLAY_W, DISPLAY_H = 480, 360


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alicia-D 真机遥操作采集 GUI")
    parser.add_argument("--config", default=None)
    parser.add_argument("--port", default=None, help="COMx；默认读配置")
    parser.add_argument("--front-camera", type=int, default=0)
    parser.add_argument("--wrist-camera", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("outputs/alicia_real_teleop"))
    parser.add_argument("--instruction", default=None)
    parser.add_argument(
        "--task-file", type=Path, default=REPO_ROOT / "configs" / "teleop_tasks.yaml"
    )
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--speed-mps", type=float, default=0.04)
    parser.add_argument("--yaw-rps", type=float, default=0.35)
    parser.add_argument("--speed-deg-s", type=float, default=8.0)
    parser.add_argument("--deadzone", type=float, default=0.15)
    parser.add_argument("--frame-every", type=int, default=2)
    parser.add_argument("--execute", action="store_true", help="真正下发动作")
    return parser.parse_args()


class RealCamera:
    def __init__(self, index: int, name: str) -> None:
        self.index = index
        self.name = name
        self.capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.capture.isOpened():
            raise RuntimeError(f"无法打开 {name} 相机 index={index}")

    def read(self) -> np.ndarray:
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError(f"{self.name} 相机读取失败")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        self.capture.release()


class RealRecorder:
    def __init__(self, root: Path, frame_every: int) -> None:
        self.episode_dir = _episode_dir(root)
        self.frame_every = max(1, frame_every)
        self.actions: list[np.ndarray] = []
        self.proprio: list[np.ndarray] = []
        self.frames: list[int] = []
        (self.episode_dir / "obs").mkdir(parents=True, exist_ok=True)

    def record(
        self, action10: np.ndarray, proprio: np.ndarray, front: np.ndarray, wrist: np.ndarray
    ) -> None:
        index = len(self.actions)
        self.actions.append(np.asarray(action10, dtype=np.float32))
        self.proprio.append(np.asarray(proprio, dtype=np.float32))
        if index % self.frame_every == 0:
            Image.fromarray(front).save(
                self.episode_dir / "obs" / f"{index:04d}_front.jpg", quality=90
            )
            Image.fromarray(wrist).save(
                self.episode_dir / "obs" / f"{index:04d}_wrist.jpg", quality=90
            )
            self.frames.append(index)

    def save(self, meta: dict) -> None:
        np.save(self.episode_dir / "action.npy", np.stack(self.actions))
        np.save(self.episode_dir / "proprio.npy", np.stack(self.proprio))
        meta = dict(meta)
        meta.update(
            {
                "episode_id": self.episode_dir.name,
                "frames": self.frames,
                "num_frames": len(self.actions),
                "fps": 20,
                "action_layout": "[ee_xyz(3), rot6d(6), grip(1)]",
                "rot6d": "interleaved",
                "units": {"length": "m", "angle": "rad", "gripper": "0_1_closed_is_1"},
                "renderer": "real_camera",
                "depth_unit": "none",
                "camera_intrinsics": {
                    "front": {"width": FRAME_W, "height": FRAME_H, "fovy_deg": 60},
                    "wrist": {"width": FRAME_W, "height": FRAME_H, "fovy_deg": 60},
                },
                "camera_extrinsics": {"front": "fixed", "wrist": "tool"},
                "split": "train",
                "source": "real_robot",
                "success": "manual",
            }
        )
        (self.episode_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def discard(self) -> None:
        shutil.rmtree(self.episode_dir, ignore_errors=True)


def _episode_dir(root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = root / stamp
    suffix = 0
    while path.exists():
        suffix += 1
        path = root / f"{stamp}-{suffix}"
    return path


class RealTeleopApp:
    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.args = args
        self.config = load_config(args.config)
        self.workspace = Workspace.from_config(self.config)
        self.tasks = _load_tasks(args.task_file, args.instruction)
        self.task_index = min(max(0, args.task_index), len(self.tasks) - 1)
        self.gamepad = GamepadReader(0)
        self.prev_buttons = 0
        self.recorder: RealRecorder | None = None
        self.armed = True
        self.grip = 0.0
        self.saved = 0
        self.cancelled = 0
        self.last_input = 0.0
        self.running = True

        self.client = AliciaSdkClient(config_path=args.config, port=args.port, auto_connect=False)
        self.client.connect()
        self.observation = self.client.read()
        self.target_pos = self.observation.position.copy()
        self.target_rot = self.observation.rotation.copy()
        self.grip = self.observation.gripper_norm
        self.front_camera = RealCamera(args.front_camera, "front")
        self.wrist_camera = RealCamera(args.wrist_camera, "wrist")

        root.title("Alicia-D 真机遥操作采集")
        root.geometry("1120x700")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("n", lambda _: self.next_task(1))
        root.bind("p", lambda _: self.next_task(-1))
        root.bind("t", lambda _: self.finish())

        left = tk.Frame(root)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.front_label = tk.Label(left, bg="#101216")
        self.front_label.pack(anchor="w")
        self.wrist_label = tk.Label(left, bg="#101216")
        self.wrist_label.pack(anchor="w", pady=(6, 0))

        right = tk.Frame(root, width=400)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=8, pady=8)
        self.status = tk.StringVar()
        self.task_text = tk.StringVar()
        self.frames_text = tk.StringVar()
        tk.Label(right, textvariable=self.status, justify=tk.LEFT, anchor="w").pack(fill=tk.X)
        tk.Label(
            right, textvariable=self.task_text, justify=tk.LEFT, anchor="w", fg="#1565c0"
        ).pack(fill=tk.X, pady=4)
        tk.Label(right, textvariable=self.frames_text, justify=tk.LEFT, anchor="w").pack(fill=tk.X)
        self.gamepad_label = tk.Label(right, bg="#101216")
        self.gamepad_label.pack(pady=8)
        guide = (
            "使用引导\n"
            "1. 确认急停可用、工作空间无人。\n"
            "2. 先不加 --execute 只读检查，再重启执行。\n"
            "3. 左摇杆平移，右摇杆 Z/yaw，RT/LT 夹爪。\n"
            "4. 首次输入自动开始记录；A/Start 完成并询问保存。\n"
            "5. B 丢弃；LB 保持；RB 目标回到当前 TCP。\n"
            "6. D-pad 左右切换指令标签；关闭窗口会丢弃未完成记录。"
        )
        tk.Label(right, text=guide, justify=tk.LEFT, anchor="w", wraplength=380).pack(
            fill=tk.X, pady=8
        )
        buttons = tk.Frame(right)
        buttons.pack(fill=tk.X, pady=4)
        tk.Button(buttons, text="完成并保存", command=self.finish).pack(fill=tk.X, pady=2)
        tk.Button(buttons, text="丢弃", command=self.cancel).pack(fill=tk.X, pady=2)
        tk.Button(buttons, text="保持", command=self.client.hold).pack(fill=tk.X, pady=2)
        tk.Button(buttons, text="目标回当前", command=self.recenter).pack(fill=tk.X, pady=2)
        if not args.execute:
            tk.Label(
                right,
                text="READ-ONLY：未传 --execute，不会向机器人下发动作",
                fg="#b00020",
                wraplength=380,
            ).pack(fill=tk.X, pady=6)
        self._photo_front = None
        self._photo_wrist = None
        self._photo_pad = None
        self.tick()

    @property
    def current_task(self) -> dict[str, str]:
        return self.tasks[self.task_index]

    def next_task(self, delta: int) -> None:
        self.task_index = (self.task_index + delta) % len(self.tasks)
        task = self.current_task
        print(f"TASK {task['id']}: {task['zh']} / {task['en']}", flush=True)

    def _active(self, pad: GamepadState | None) -> bool:
        if pad is None:
            return False
        return (
            max(abs(pad.lx), abs(pad.ly), abs(pad.rx), abs(pad.ry), pad.lt, pad.rt)
            > self.args.deadzone
        )

    def start(self) -> None:
        if self.recorder is not None:
            return
        self.recorder = RealRecorder(self.args.out, self.args.frame_every)
        self.armed = False
        self.last_input = time.monotonic()
        task = self.current_task
        print(f"REC start {self.recorder.episode_dir} | {task['en']}", flush=True)

    def _prompt(self, recorder: RealRecorder) -> bool:
        return bool(
            messagebox.askyesno(
                "示教完成",
                f"保存本次示教？\n\n{len(recorder.actions)} 帧",
                parent=self.root,
            )
        )

    def finish(self) -> None:
        if self.recorder is None:
            return
        recorder = self.recorder
        self.recorder = None
        if len(recorder.actions) < 5:
            recorder.discard()
            self.cancelled += 1
            return
        if self._prompt(recorder):
            task = self.current_task
            recorder.save(
                {
                    "port": self.args.port or self.config["robot"]["sdk"]["serial_port"],
                    "instruction": task["en"],
                    "instruction_zh": task.get("zh", task["en"]),
                    "instruction_en": task["en"],
                    "task_id": task.get("id", "custom"),
                    "task_index": self.task_index,
                    "controller": 0,
                    "grasp_assist": False,
                }
            )
            self.saved += 1
            print(f"SAVE {recorder.episode_dir}", flush=True)
        else:
            recorder.discard()
            self.cancelled += 1

    def cancel(self) -> None:
        if self.recorder is not None:
            self.recorder.discard()
            self.recorder = None
            self.cancelled += 1

    def recenter(self) -> None:
        self.target_pos = self.observation.position.copy()
        self.target_rot = self.observation.rotation.copy()

    def _handle_buttons(self, pad: GamepadState) -> None:
        pressed = pad.buttons & ~self.prev_buttons
        self.prev_buttons = pad.buttons
        if pressed & (A | START):
            self.finish()
        if pressed & B:
            self.cancel()
        if pressed & X:
            self.grip = 0.0
        if pressed & Y:
            self.grip = 1.0
        if pressed & DPAD_RIGHT:
            self.next_task(1)
        if pressed & DPAD_LEFT:
            self.next_task(-1)
        if pressed & LB:
            self.client.hold()
            self.recenter()
        if pressed & RB:
            self.recenter()
        if pressed & BACK:
            self.cancel()
            self.recenter()

    def tick(self) -> None:
        if not self.running:
            return
        try:
            pad = self.gamepad.read()
            active = False
            if pad is not None:
                self._handle_buttons(pad)
                active = self._active(pad)
                if pad.rt > pad.lt and pad.rt > 0.1:
                    self.grip = 1.0
                elif pad.lt > pad.rt and pad.lt > 0.1:
                    self.grip = 0.0
                if active:
                    dt = 1.0 / 20.0
                    self.target_pos += (
                        np.array([-pad.ly, -pad.lx, -pad.ry]) * self.args.speed_mps * dt
                    )
                    self.target_rot = yaw_matrix(-pad.rx * self.args.yaw_rps * dt) @ self.target_rot
                    self.target_pos, _ = self.workspace.clamp(self.target_pos)
            if not active:
                self.armed = True
            if self.recorder is None and active and self.armed and self.args.execute:
                self.start()
            if active:
                self.last_input = time.monotonic()
            front_frame = self.front_camera.read()
            wrist_frame = self.wrist_camera.read()
            action10 = np.concatenate(
                [self.target_pos, matrix_to_rot6d(self.target_rot), [self.grip]]
            )
            if self.args.execute:
                clamped = clamp_action10(
                    action10,
                    previous_position=self.observation.position,
                    previous_rotation=self.observation.rotation,
                    config=self.config,
                )
                self.client.send_action10(
                    clamped.action,
                    speed_deg_s=self.args.speed_deg_s,
                    execute=True,
                    previous=self.observation,
                )
                self.observation = self.client.read()
                if self.recorder is not None:
                    self.recorder.record(
                        clamped.action,
                        self.observation.proprio,
                        front_frame,
                        wrist_frame,
                    )
            self._update_gui(pad, front_frame, wrist_frame)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Alicia teleop", str(exc), parent=self.root)
            self.close()
            return
        self.root.after(50, self.tick)

    def _update_gui(self, pad: GamepadState | None, front: np.ndarray, wrist: np.ndarray) -> None:
        self._photo_front = ImageTk.PhotoImage(
            Image.fromarray(front).resize((DISPLAY_W, DISPLAY_H))
        )
        self._photo_wrist = ImageTk.PhotoImage(
            Image.fromarray(wrist).resize((DISPLAY_W, DISPLAY_H))
        )
        self.front_label.configure(image=self._photo_front)
        self.wrist_label.configure(image=self._photo_wrist)
        self._photo_pad = ImageTk.PhotoImage(Image.fromarray(draw_gamepad(pad)))
        self.gamepad_label.configure(image=self._photo_pad)
        task = self.current_task
        state = "REC" if self.recorder is not None else "IDLE"
        self.status.set(
            f"robot {'CONNECTED' if self.client.connected else 'OFFLINE'} | "
            f"{state} | {'EXECUTE' if self.args.execute else 'READ-ONLY'}\n"
            f"tcp {np.round(self.observation.position, 3)} | "
            f"grip {self.grip:.2f}"
        )
        self.task_text.set(f"task[{self.task_index}] {task['id']}: {task['zh']}")
        self.frames_text.set(
            f"frames {len(self.recorder.actions) if self.recorder else 0} | "
            f"saved {self.saved} | cancelled {self.cancelled}"
        )

    def close(self) -> None:
        if not self.running:
            return
        self.running = False
        self.cancel()
        try:
            self.client.hold()
        except Exception:
            pass
        self.client.close()
        self.front_camera.close()
        self.wrist_camera.close()
        self.root.destroy()


def main() -> int:
    args = parse_args()
    if not args.out.is_absolute():
        args.out = REPO_ROOT / args.out
    args.out.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    try:
        RealTeleopApp(root, args)
    except Exception as exc:  # noqa: BLE001
        root.withdraw()
        messagebox.showerror("Alicia teleop", str(exc), parent=root)
        root.destroy()
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
