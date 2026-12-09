"""Host M50 客户端测试。"""

from __future__ import annotations

import numpy as np
import pytest
from kite.sim.m50_client import M50Client, decode_array, encode_array


def test_array_codec_roundtrip():
    """数组编解码保持 shape、dtype 和数值。"""
    array = np.arange(600, dtype=np.float32).reshape(1, 30, 20)[..., :10]
    decoded = decode_array(encode_array(array))
    assert decoded.shape == array.shape
    assert decoded.dtype == array.dtype
    np.testing.assert_array_equal(decoded, array)


def test_act_decodes_valid_action(monkeypatch):
    """客户端应返回 float32 动作与板端元数据。"""
    action = np.zeros((1, 30, 20), dtype=np.float32)
    action[..., [9, 19]] = 0.5
    response = {
        "action": encode_array(action),
        "timings_ms": {"total_ms": 12.0},
        "model_sha256": {"encoder": "sha"},
    }
    client = M50Client()
    monkeypatch.setattr(client, "_request", lambda path, payload=None: response)
    decoded, metadata = client.act(
        np.zeros((1, 50), dtype=np.int32),
        np.zeros((1, 2, 3, 224, 224), dtype=np.float16),
        np.zeros((1, 20), dtype=np.float16),
        request_id="req",
        seed=1,
    )
    assert decoded.shape == (30, 20)
    assert metadata["timings_ms"]["total_ms"] == 12.0


def test_act_rejects_wrong_shape(monkeypatch):
    """错误动作形状必须报错。"""
    client = M50Client()
    monkeypatch.setattr(
        client,
        "_request",
        lambda path, payload=None: {"action": encode_array(np.zeros((1, 20), dtype=np.float32))},
    )
    with pytest.raises(ValueError, match="契约不符"):
        client.act(
            np.zeros((1, 50), dtype=np.int32),
            np.zeros((1, 2, 3, 224, 224), dtype=np.float16),
            np.zeros((1, 20), dtype=np.float16),
            request_id="req",
            seed=1,
        )
