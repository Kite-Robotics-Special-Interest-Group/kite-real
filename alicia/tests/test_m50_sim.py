"""M50 MuJoCo runner 的夹爪与吸附语义测试。"""

from __future__ import annotations

import numpy as np
from scripts.alicia_m50_sim import _apply_grasp_assist


class FakeEnv:
    """记录吸附状态的假环境。"""

    def __init__(self, actual: float, distance: float = 0.02) -> None:
        self.actual = actual
        self.distance = distance
        self.cube_attached = False
        self.attach_calls = 0
        self.detach_calls = 0

    def gripper_norm(self) -> float:
        """返回实际夹爪归一化值。"""
        return self.actual

    def cube_position(self) -> np.ndarray:
        """返回方块位置。"""
        return np.array([self.distance, 0.0, 0.30])

    def eef_pose(self):
        """返回 TCP 位姿。"""
        return np.array([0.0, 0.0, 0.30]), np.eye(3)

    def attach_cube(self) -> None:
        """记录吸附。"""
        self.cube_attached = True
        self.attach_calls += 1

    def detach_cube(self) -> None:
        """记录释放。"""
        self.cube_attached = False
        self.detach_calls += 1


def test_grasp_assist_waits_for_actual_closed_fingers():
    """指令闭合但实际指距未闭合时不得吸附。"""
    env = FakeEnv(actual=0.4)
    action = np.zeros(10)
    action[9] = 1.0
    _apply_grasp_assist(env, action, enabled=True)
    assert not env.cube_attached
    env.actual = 0.85
    _apply_grasp_assist(env, action, enabled=True)
    assert env.cube_attached
    assert env.attach_calls == 1


def test_grasp_assist_disabled_never_attaches():
    """关闭 assist 时只能执行真实物理。"""
    env = FakeEnv(actual=1.0)
    action = np.zeros(10)
    action[9] = 1.0
    _apply_grasp_assist(env, action, enabled=False)
    assert not env.cube_attached
    assert env.attach_calls == 0


def test_grasp_assist_detaches_on_open_command():
    """张开指令必须释放演示吸附。"""
    env = FakeEnv(actual=1.0)
    env.cube_attached = True
    action = np.zeros(10)
    action[9] = 0.0
    _apply_grasp_assist(env, action, enabled=True)
    assert not env.cube_attached
    assert env.detach_calls == 1


def test_grasp_assist_requires_cube_near_tcp():
    """方块远离 TCP 时即使夹爪闭合也不能吸附。"""
    env = FakeEnv(actual=1.0, distance=0.20)
    action = np.zeros(10)
    action[9] = 1.0
    _apply_grasp_assist(env, action, enabled=True)
    assert not env.cube_attached
