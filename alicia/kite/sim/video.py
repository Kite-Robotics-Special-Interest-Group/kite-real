"""MuJoCo 双视角演示视频记录器。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

__author__ = "muzirin <lshl0309@outlook.com>"
__email__ = "lshl0309@outlook.com"
WATERMARK = "Kite-M50-Alicia-domain19:muzirin:lshl0309@outlook.com"


class VideoRecorder:
    """把 front/wrist 画面与 HUD 写入 MP4。"""

    def __init__(self, path: str | Path, fps: int = 20) -> None:
        self.path = Path(path)
        self.fps = int(fps)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer: cv2.VideoWriter | None = None
        self.frame_count = 0

    def _compose(self, front: np.ndarray, wrist: np.ndarray, hud: Mapping[str, Any]) -> np.ndarray:
        """拼接双视角并绘制状态栏。"""
        if front.shape != wrist.shape:
            raise ValueError(f"front/wrist 形状不一致: {front.shape} != {wrist.shape}")
        height, width = front.shape[:2]
        canvas = np.concatenate((front, wrist), axis=1)
        hud_height = 118
        panel = np.full((hud_height, width * 2, 3), 24, dtype=np.uint8)
        lines = [
            f"Author: {__author__}",
            f"M50 Alicia-D | domain={hud.get('domain', 19)} | {hud.get('mode', 'M50')}",
            f"infer={hud.get('infer_ms', 0.0):.1f}ms | "
            f"cmd={hud.get('gripper_command', 0.0):.2f} "
            f"actual={hud.get('gripper_actual', 0.0):.2f} "
            f"attached={hud.get('cube_attached', False)}",
            f"cube_z={hud.get('cube_z', float('nan')):.3f} | step={hud.get('step', 0)}",
        ]
        if hud.get("grasp_assist", False):
            lines.append("GRASP ASSIST: attachment enabled, not physical grasp")
        for index, line in enumerate(lines):
            cv2.putText(
                panel,
                line,
                (10, 22 + index * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
        return np.concatenate((canvas, panel), axis=0)

    def write(self, front: np.ndarray, wrist: np.ndarray, hud: Mapping[str, Any]) -> None:
        """写入一帧。"""
        frame = self._compose(front, wrist, hud)
        if self._writer is None:
            height, width = frame.shape[:2]
            self._writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (width, height),
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"无法创建视频文件: {self.path}")
        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.frame_count += 1

    def close(self) -> None:
        """释放视频写入器。"""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> VideoRecorder:
        """进入上下文。"""
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """退出上下文并释放资源。"""
        self.close()
