"""
serialization.py - Utilities for serialising and deserialising model parameters.

Centralises the ``io.BytesIO`` + ``torch.save`` / ``torch.load`` pattern
that was previously duplicated across every template, and provides a NumPy
variant used by MLX-based templates. Safe loading (``weights_only=True``
for torch, ``allow_pickle=False`` for numpy) is enforced by default;
unsafe legacy paths are gated behind ``FLOCKIT_ALLOW_UNSAFE_DESERIALIZATION``.

Key Functions:
    serialize_torch_state   - State dict -> bytes.
    deserialize_torch_state - Bytes -> state dict (with device mapping).
    serialize_numpy_state   - NumPy dict -> bytes (npz format).
    deserialize_numpy_state - Bytes -> NumPy dict.

Environment:
    FLOCKIT_ALLOW_UNSAFE_DESERIALIZATION - Opt-in flag enabling legacy
        unsafe deserialisation paths. Only set in trusted environments.

Dependencies:
    torch   - PyTorch tensors / serialisation.
    numpy   - Required only for MLX / NumPy paths.
"""

from __future__ import annotations

import io
import os
from typing import Any

import torch

from flockit_logger import get_logger

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Internal helpers
# -----------------------------------------------------------------------------

def _allow_unsafe_deserialization() -> bool:
    """
    Return whether unsafe legacy deserialisation is explicitly enabled.

    This is intentionally opt-in because unsafe loaders can execute arbitrary
    code when fed untrusted payloads.
    """
    raw = os.getenv("FLOCKIT_ALLOW_UNSAFE_DESERIALIZATION", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


# -----------------------------------------------------------------------------
# PyTorch serialisation
# -----------------------------------------------------------------------------

def serialize_torch_state(state_dict: dict[str, torch.Tensor]) -> bytes:
    """
    Serialise a PyTorch state dict into a ``bytes`` object.

    Args:
        state_dict: Mapping of parameter names to tensors (e.g. from
            ``model.state_dict()``).

    Returns:
        The serialised state dict as raw bytes.
    """
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    result = buffer.getvalue()
    logger.debug(f"Serialized torch state: {len(state_dict)} keys, {len(result)} bytes")
    return result


def deserialize_torch_state(
    data: bytes,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """
    Deserialise bytes into a PyTorch state dict.

    Args:
        data: Raw bytes previously produced by :func:`serialize_torch_state`
            or equivalent ``torch.save`` call.
        device: Target device for all loaded tensors (e.g. ``"cpu"``,
            ``"cuda:0"``).

    Returns:
        The restored state dict with tensors mapped to *device*.

    Raises:
        RuntimeError: If the bytes cannot be deserialised.
    """
    logger.debug(f"Deserializing torch state: {len(data)} bytes, device={device}")
    try:
        buffer = io.BytesIO(data)
        try:
            state = torch.load(buffer, map_location=device, weights_only=True)
        except TypeError as exc:
            if not _allow_unsafe_deserialization():
                raise RuntimeError(
                    "Safe torch deserialization requires a PyTorch version that supports "
                    "`weights_only=True`. Upgrade PyTorch or set "
                    "FLOCKIT_ALLOW_UNSAFE_DESERIALIZATION=1 to allow legacy unsafe loading."
                ) from exc
            logger.warning(
                "Using unsafe legacy torch.load deserialization because "
                "FLOCKIT_ALLOW_UNSAFE_DESERIALIZATION is enabled."
            )
            buffer.seek(0)
            state = torch.load(buffer, map_location=device)
        if not isinstance(state, dict):
            raise RuntimeError(f"Expected deserialized torch state to be dict, got {type(state)}")
        logger.debug(f"Deserialized torch state: {len(state)} keys")
        return state
    except Exception as exc:
        logger.error(f"Failed to deserialize torch state ({len(data)} bytes, device={device}): {exc}")
        raise


# -----------------------------------------------------------------------------
# NumPy / MLX variants
# -----------------------------------------------------------------------------

_NESTED_PATH_SEP = "\x1f"  # Unit Separator — avoids collisions with real keys.


def _flatten_state_dict(state_dict: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """
    Recursively flatten a nested dict into a single-level dict.

    Nested keys are joined with ``_NESTED_PATH_SEP`` so that the original
    hierarchy can be reconstructed during deserialisation without relying on
    pickle.  Leaf values must be scalars or NumPy-compatible arrays.

    Args:
        state_dict: Possibly-nested mapping to flatten.
        prefix: Internal accumulator for the current path.

    Returns:
        A flat dict whose keys preserve the nested structure.
    """
    flat: dict[str, Any] = {}
    for name, value in state_dict.items():
        path = f"{prefix}{_NESTED_PATH_SEP}{name}" if prefix else str(name)
        if isinstance(value, dict):
            flat.update(_flatten_state_dict(value, prefix=path))
        else:
            flat[path] = value
    return flat


def _unflatten_state_dict(flat: dict[str, Any]) -> dict[str, Any]:
    """Inverse of :func:`_flatten_state_dict`."""
    result: dict[str, Any] = {}
    for flat_key, value in flat.items():
        parts = flat_key.split(_NESTED_PATH_SEP)
        cursor = result
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return result


def serialize_numpy_state(state_dict: dict[str, Any], key: str = "lora_w") -> bytes:
    """
    Serialise a dictionary of NumPy arrays into ``.npz`` bytes.

    This is used by MLX-based templates that store LoRA weights as NumPy
    arrays inside an npz archive.  Nested dictionaries are supported via
    transparent key-flattening so the archive can be loaded safely with
    ``allow_pickle=False``.

    Args:
        state_dict: Mapping of parameter names to NumPy arrays or scalars.
            Nested dicts (one or more levels deep) are allowed.
        key: The archive key under which the dict is stored.

    Returns:
        Raw bytes of the npz archive.
    """
    import numpy as np

    flat_state = _flatten_state_dict(state_dict)
    keys = list(flat_state.keys())
    payload: dict[str, Any] = {
        f"{key}__keys": np.asarray(keys, dtype=np.str_),
    }
    for idx, name in enumerate(keys):
        payload[f"{key}__v_{idx}"] = np.asarray(flat_state[name])

    buffer = io.BytesIO()
    np.savez(buffer, **payload)
    result = buffer.getvalue()
    logger.debug(
        f"Serialized numpy state: key='{key}', {len(flat_state)} flat entries "
        f"(from {len(state_dict)} top-level), {len(result)} bytes"
    )
    return result


def deserialize_numpy_state(
    data: bytes,
    key: str = "lora_w",
) -> dict[str, Any]:
    """
    Deserialise ``.npz`` bytes into a dictionary of NumPy arrays.

    Args:
        data: Raw bytes previously produced by :func:`serialize_numpy_state`.
        key: The archive key to extract.

    Returns:
        The dictionary stored under *key*.  If the value is a 0-d ndarray
        wrapping a dict, it is unwrapped automatically.
    """
    import numpy as np

    logger.debug(f"Deserializing numpy state: {len(data)} bytes, key='{key}'")
    try:
        buffer = io.BytesIO(data)
        try:
            loaded = np.load(buffer, allow_pickle=False)
        except ValueError as exc:
            # Legacy payloads may require pickle; keep this strictly opt-in.
            if not _allow_unsafe_deserialization():
                raise RuntimeError(
                    "Safe numpy deserialization failed. If you must load legacy payloads, "
                    "set FLOCKIT_ALLOW_UNSAFE_DESERIALIZATION=1 in a trusted environment."
                ) from exc
            logger.warning(
                "Using unsafe legacy numpy deserialization because "
                "FLOCKIT_ALLOW_UNSAFE_DESERIALIZATION is enabled."
            )
            buffer.seek(0)
            loaded_unsafe = np.load(buffer, allow_pickle=True)
            result = loaded_unsafe[key]
            if isinstance(result, np.ndarray) and result.ndim == 0:
                result = result.item()
            if not isinstance(result, dict):
                raise RuntimeError(f"Expected deserialized numpy state to be dict, got {type(result)}")
            logger.debug(f"Deserialized legacy numpy state: {len(result)} entries")
            return result

        # Preferred safe format: separate key list + indexed values.
        keys_field = f"{key}__keys"
        if keys_field in loaded.files:
            names = loaded[keys_field].tolist()
            if not isinstance(names, list):
                raise RuntimeError("Invalid numpy state payload: key list is not an array")
            flat: dict[str, Any] = {}
            for idx, name in enumerate(names):
                value_field = f"{key}__v_{idx}"
                if value_field not in loaded.files:
                    raise RuntimeError(
                        f"Invalid numpy state payload: missing value field '{value_field}'"
                    )
                value = loaded[value_field]
                # Unwrap 0-d arrays to preserve scalar semantics from serialisation.
                if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype != object:
                    value = value.item()
                flat[str(name)] = value
            # Reconstruct any nested dict structure introduced during serialisation.
            result = _unflatten_state_dict(flat) if any(
                _NESTED_PATH_SEP in k for k in flat
            ) else flat
            logger.debug(f"Deserialized numpy state: {len(result)} top-level entries")
            return result

        # Legacy format required pickle. Keep it opt-in only.
        if key in loaded.files:
            raise RuntimeError(
                "Legacy numpy payload format detected. Safe loading is enforced by default. "
                "Set FLOCKIT_ALLOW_UNSAFE_DESERIALIZATION=1 only in trusted environments "
                "to load legacy payloads."
            )

        raise KeyError(f"Numpy state key '{key}' not found in payload")
    except Exception as exc:
        logger.error(f"Failed to deserialize numpy state ({len(data)} bytes, key='{key}'): {exc}")
        raise
