"""Tests for templates.utils.aggregation — fedavg aggregation of numpy and torch states."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from templates.utils.aggregation import fedavg_aggregate_numpy, fedavg_aggregate_torch
from templates.utils.serialization import (
    deserialize_numpy_state,
    deserialize_torch_state,
    serialize_numpy_state,
    serialize_torch_state,
)


def _torch_bytes(state: dict[str, torch.Tensor]) -> bytes:
    return serialize_torch_state(state)


def _numpy_bytes(state: dict, key: str = "lora_w") -> bytes:
    return serialize_numpy_state(state, key=key)


def test_fedavg_aggregate_torch_basic_mean() -> None:
    s1 = {"w": torch.tensor([1.0, 3.0]), "b": torch.tensor([2.0])}
    s2 = {"w": torch.tensor([3.0, 5.0]), "b": torch.tensor([4.0])}

    out = fedavg_aggregate_torch([_torch_bytes(s1), _torch_bytes(s2)])
    restored = deserialize_torch_state(out)

    assert torch.allclose(restored["w"], torch.tensor([2.0, 4.0]))
    assert torch.allclose(restored["b"], torch.tensor([3.0]))


def test_fedavg_aggregate_torch_preserves_dtype() -> None:
    s1 = {"w": torch.tensor([1.0, 3.0], dtype=torch.float16)}
    s2 = {"w": torch.tensor([3.0, 5.0], dtype=torch.float16)}

    out = fedavg_aggregate_torch([_torch_bytes(s1), _torch_bytes(s2)])
    restored = deserialize_torch_state(out)

    assert restored["w"].dtype == torch.float16


def test_fedavg_aggregate_torch_drops_non_common_keys() -> None:
    s1 = {"common": torch.tensor([1.0]), "only_a": torch.tensor([10.0])}
    s2 = {"common": torch.tensor([3.0]), "only_b": torch.tensor([20.0])}

    out = fedavg_aggregate_torch([_torch_bytes(s1), _torch_bytes(s2)])
    restored = deserialize_torch_state(out)

    assert set(restored.keys()) == {"common"}
    assert torch.allclose(restored["common"], torch.tensor([2.0]))


def test_fedavg_aggregate_torch_ignores_invalid_client_payloads() -> None:
    valid = {"w": torch.tensor([2.0])}
    out = fedavg_aggregate_torch([_torch_bytes(valid), b"bad", _torch_bytes(valid)])
    restored = deserialize_torch_state(out)
    assert torch.allclose(restored["w"], torch.tensor([2.0]))


def test_fedavg_aggregate_torch_raises_without_valid_payloads() -> None:
    with pytest.raises(ValueError, match="No valid parameters"):
        fedavg_aggregate_torch([b"bad"])


def test_fedavg_aggregate_torch_raises_without_common_keys() -> None:
    s1 = {"a": torch.tensor([1.0])}
    s2 = {"b": torch.tensor([2.0])}
    with pytest.raises(ValueError, match="No common parameter keys"):
        fedavg_aggregate_torch([_torch_bytes(s1), _torch_bytes(s2)])


def test_fedavg_aggregate_numpy_basic_mean() -> None:
    s1 = {
        "x": np.array([1.0, 3.0], dtype=np.float32),
        "nested": {"y": np.array([2.0], dtype=np.float32)},
        "scalar": 1.0,
    }
    s2 = {
        "x": np.array([3.0, 5.0], dtype=np.float32),
        "nested": {"y": np.array([4.0], dtype=np.float32)},
        "scalar": 3.0,
    }

    out = fedavg_aggregate_numpy([_numpy_bytes(s1), _numpy_bytes(s2)])
    restored = deserialize_numpy_state(out)

    np.testing.assert_allclose(restored["x"], np.array([2.0, 4.0], dtype=np.float32))
    np.testing.assert_allclose(restored["nested"]["y"], np.array([3.0], dtype=np.float32))
    assert restored["scalar"] == 2.0


def test_fedavg_aggregate_numpy_skips_inconsistent_keys() -> None:
    s1 = {"x": np.array([1.0], dtype=np.float32)}
    s2 = {"y": np.array([99.0], dtype=np.float32)}  # inconsistent and should be skipped
    s3 = {"x": np.array([3.0], dtype=np.float32)}

    out = fedavg_aggregate_numpy([_numpy_bytes(s1), _numpy_bytes(s2), _numpy_bytes(s3)])
    restored = deserialize_numpy_state(out)

    np.testing.assert_allclose(restored["x"], np.array([2.0], dtype=np.float32))


def test_fedavg_aggregate_numpy_raises_without_valid_payloads() -> None:
    with pytest.raises(ValueError, match="No valid MLX parameters"):
        fedavg_aggregate_numpy([b"bad"])
