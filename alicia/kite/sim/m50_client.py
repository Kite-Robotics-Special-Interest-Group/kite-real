"""Host 侧 M50 HTTP 推理客户端。"""

from __future__ import annotations

import base64
import json
import urllib.request
from typing import Any

import numpy as np

__author__ = "muzirin <lshl0309@outlook.com>"
__email__ = "lshl0309@outlook.com"
WATERMARK = "Kite-M50-Alicia-domain19:muzirin:lshl0309@outlook.com"


def encode_array(array: np.ndarray) -> dict[str, Any]:
    """把 numpy 数组编码为 JSON/base64。"""
    array = np.ascontiguousarray(array)
    return {
        "shape": list(array.shape),
        "dtype": array.dtype.name,
        "data": base64.b64encode(array.tobytes()).decode("ascii"),
    }


def decode_array(payload: dict[str, Any]) -> np.ndarray:
    """解码 M50 返回的数组。"""
    shape = tuple(int(value) for value in payload["shape"])
    dtype = np.dtype(payload["dtype"])
    raw = base64.b64decode(payload["data"], validate=True)
    expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if len(raw) != expected:
        raise ValueError(f"array 数据长度不符: {len(raw)} != {expected}")
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()


class M50Client:
    """与 scripts/serve_xvla_m50.py 对应的 Host 客户端。"""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """发送 JSON 请求。"""
        data = None
        headers = {"Content-Type": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.load(response)

    def health(self) -> dict[str, Any]:
        """读取板端服务与模型契约。"""
        return self._request("/health")

    def act(
        self,
        input_ids: np.ndarray,
        pixel_values: np.ndarray,
        proprio: np.ndarray,
        *,
        request_id: str,
        seed: int,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """请求一次完整动作推理。"""
        payload = {
            "request_id": request_id,
            "seed": int(seed),
            "arrays": {
                "input_ids": encode_array(input_ids),
                "pixel_values": encode_array(pixel_values),
                "proprio": encode_array(proprio),
            },
        }
        result = self._request("/act", payload)
        action = decode_array(result["action"])
        if action.shape == (1, 30, 20):
            action = action[0]
        if action.shape != (30, 20) or action.dtype != np.float32:
            raise ValueError(f"M50 action 契约不符: {action.shape} {action.dtype}")
        if not np.isfinite(action).all():
            raise ValueError("M50 action 含 NaN/Inf")
        return action, result
