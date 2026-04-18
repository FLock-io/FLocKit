"""Tests for templates.utils.serialization — torch and numpy state serialization."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from templates.utils.serialization import (
    deserialize_numpy_state,
    deserialize_torch_state,
    serialize_numpy_state,
    serialize_torch_state,
)


def test_torch_state_roundtrip() -> None:
    state = {
        "w": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "b": torch.tensor([0.5]),
    }
    blob = serialize_torch_state(state)
    restored = deserialize_torch_state(blob, device="cpu")

    assert set(restored.keys()) == {"w", "b"}
    assert torch.equal(restored["w"], state["w"])
    assert torch.equal(restored["b"], state["b"])


def test_torch_deserialize_invalid_bytes_raises() -> None:
    with pytest.raises((RuntimeError, pickle.UnpicklingError, OSError)):
        deserialize_torch_state(b"not-a-torch-state")


def test_numpy_state_roundtrip_nested_dict() -> None:
    state = {
        "l1": np.array([1.0, 2.0], dtype=np.float32),
        "nested": {"l2": np.array([3.0], dtype=np.float32)},
        "scalar": 4.0,
    }
    blob = serialize_numpy_state(state, key="weights")
    restored = deserialize_numpy_state(blob, key="weights")

    np.testing.assert_allclose(restored["l1"], state["l1"])
    np.testing.assert_allclose(restored["nested"]["l2"], state["nested"]["l2"])
    assert restored["scalar"] == 4.0


def test_numpy_deserialize_missing_key_raises() -> None:
    blob = serialize_numpy_state({"x": np.array([1])}, key="right_key")
    with pytest.raises(KeyError):
        deserialize_numpy_state(blob, key="wrong_key")
