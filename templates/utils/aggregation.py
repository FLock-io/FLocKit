"""
aggregation.py - Federated aggregation strategies for FLocKit templates.

Provides reusable implementations of federated aggregation algorithms. The
primary strategy is FedAvg (Federated Averaging), which computes the
element-wise mean of model parameters from multiple clients. Both the
PyTorch and NumPy / MLX paths iterate keys in sorted order for
deterministic output and remain robust when a subset of clients sends
invalid or inconsistent payloads.

Key Functions:
    fedavg_aggregate_torch  - FedAvg for PyTorch state dicts.
    fedavg_aggregate_numpy  - FedAvg for NumPy / MLX parameter dicts.

Dependencies:
    torch                          - Tensor operations and serialisation.
    numpy                          - Required by the NumPy / MLX path.
    templates.utils.serialization  - Bytes <-> state dict helpers.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import torch

from flockit_logger import get_logger

from .serialization import (
    deserialize_numpy_state,
    deserialize_torch_state,
    serialize_numpy_state,
    serialize_torch_state,
)

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Internal helpers
# -----------------------------------------------------------------------------

def _normalise_weights(weights: Sequence[float] | None, n: int) -> list[float]:
    """
    Normalise client weights for FedAvg.

    Args:
        weights: Optional per-client weights. When ``None`` or all zero, all
            clients are given equal weight (plain arithmetic mean).
        n: Number of clients whose weights need to be produced.

    Returns:
        A list of ``n`` non-negative floats that sum to 1.

    Raises:
        ValueError: If *weights* length differs from *n* or contains negatives.
    """
    if weights is None:
        return [1.0 / n] * n
    weights = list(weights)
    if len(weights) != n:
        raise ValueError(
            f"weights length {len(weights)} does not match number of clients {n}"
        )
    if any(w < 0 for w in weights):
        raise ValueError("FedAvg weights must be non-negative")
    total = float(sum(weights))
    if total <= 0:
        return [1.0 / n] * n
    return [float(w) / total for w in weights]


def _format_key_preview(keys: Iterable[str], max_items: int = 10) -> str:
    """Return a deterministic, truncated preview string for *keys*."""
    ordered = sorted(keys)
    preview = ordered[:max_items]
    suffix = "..." if len(ordered) > max_items else ""
    return f"{preview}{suffix}"


# -----------------------------------------------------------------------------
# PyTorch FedAvg
# -----------------------------------------------------------------------------

def fedavg_aggregate_torch(
    parameters_list: list[bytes],
    device: str | torch.device = "cpu",
    weights: Sequence[float] | None = None,
) -> bytes:
    """
    Aggregate client parameters using Federated Averaging (FedAvg).

    Steps:
        1. Deserialise each client's bytes into a state dict.
        2. Identify the common set of parameter keys across all clients.
        3. Compute the (optionally weighted) element-wise mean for each common key.
        4. Serialise the averaged state dict and return it.

    The averaging is performed incrementally in fp32 to reduce peak memory
    compared to stacking tensors, and the result is cast back to the first
    client's original dtype so downstream consumers see the same tensor types
    they sent.

    Args:
        parameters_list: Serialised state dicts from participating clients.
        device: Device on which to load and average the tensors.
        weights: Optional per-client weights (e.g. number of training samples).
            When omitted, all clients are weighted equally (vanilla FedAvg).

    Returns:
        Serialised aggregated state dict.

    Raises:
        ValueError: If no valid parameters can be loaded or there are no
            common keys across clients.
    """
    if not parameters_list:
        raise ValueError("No parameters to aggregate")

    # --- Deserialise ---
    valid_states: list[dict[str, torch.Tensor]] = []
    valid_indices: list[int] = []
    for idx, raw in enumerate(parameters_list):
        try:
            state = deserialize_torch_state(raw, device=device)
            valid_states.append(state)
            valid_indices.append(idx)
        except Exception as exc:
            logger.error(f"Failed to load parameters from client {idx}: {exc}")

    if not valid_states:
        raise ValueError("No valid parameters to aggregate")

    # --- Find common keys (deterministic ordering) ---
    all_keys = set().union(*(state.keys() for state in valid_states))
    common_keys_set = set(valid_states[0].keys()).intersection(*(state.keys() for state in valid_states[1:]))
    dropped_keys = all_keys - common_keys_set
    if dropped_keys:
        logger.warning(
            f"Dropped {len(dropped_keys)} non-common keys during torch aggregation: "
            f"{_format_key_preview(dropped_keys)}"
        )
    if not common_keys_set:
        raise ValueError("No common parameter keys across clients")

    common_keys = sorted(common_keys_set)
    n_clients = len(valid_states)

    # --- Normalise weights (restricted to clients that produced valid states) ---
    if weights is not None and len(weights) == len(parameters_list):
        subset_weights: list[float] | None = [float(weights[i]) for i in valid_indices]
    else:
        subset_weights = None
    norm_weights = _normalise_weights(subset_weights, n_clients)

    logger.info(
        f"Aggregating {len(common_keys)} parameter keys from "
        f"{n_clients} client(s) using FedAvg (weighted={weights is not None})"
    )

    # --- Memory-efficient incremental weighted average ---
    averaged: dict[str, torch.Tensor] = {}
    for key in common_keys:
        averaged[key] = valid_states[0][key].detach().to(torch.float32) * norm_weights[0]

    for i in range(1, n_clients):
        weight = norm_weights[i]
        if weight == 0.0:
            continue
        for key in common_keys:
            averaged[key].add_(valid_states[i][key].detach().to(torch.float32), alpha=weight)

    # Cast back to the first client's dtype per key to preserve downstream contracts.
    for key in common_keys:
        original_dtype = valid_states[0][key].dtype
        if averaged[key].dtype != original_dtype:
            averaged[key] = averaged[key].to(original_dtype)

    return serialize_torch_state(averaged)


# -----------------------------------------------------------------------------
# NumPy / MLX FedAvg
# -----------------------------------------------------------------------------

def fedavg_aggregate_numpy(
    parameters_list: list[bytes],
    key: str = "lora_w",
    weights: Sequence[float] | None = None,
) -> bytes:
    """
    Aggregate client parameters stored as NumPy arrays (e.g. MLX LoRA weights).

    Args:
        parameters_list: Serialised npz archives from participating clients.
        key: The npz archive key under which the parameter dict is stored.
        weights: Optional per-client weights.  When omitted, all clients are
            weighted equally.

    Returns:
        Serialised aggregated npz archive.

    Raises:
        ValueError: If no valid parameters can be loaded.
    """
    if not parameters_list:
        raise ValueError("No parameters to aggregate")

    valid_states: list[dict[str, Any]] = []
    valid_indices: list[int] = []
    for idx, raw in enumerate(parameters_list):
        try:
            state = deserialize_numpy_state(raw, key=key)
            valid_states.append(state)
            valid_indices.append(idx)
        except Exception as exc:
            logger.error(f"Failed to load MLX parameters from client {idx}: {exc}")

    if not valid_states:
        raise ValueError("No valid MLX parameters to aggregate")

    # Verify consistent keys: skip any client whose schema differs from the reference.
    reference_keys = set(valid_states[0].keys())
    consistent_states: list[dict[str, Any]] = []
    consistent_indices: list[int] = []
    for state, original_idx in zip(valid_states, valid_indices):
        if set(state.keys()) == reference_keys:
            consistent_states.append(state)
            consistent_indices.append(original_idx)
    skipped = len(valid_states) - len(consistent_states)
    if skipped:
        logger.warning(
            f"Skipped {skipped} client(s) with inconsistent parameter keys during numpy aggregation"
        )
    if not consistent_states:
        raise ValueError("No consistent parameter sets available for aggregation")

    n_clients = len(consistent_states)
    logger.info(
        f"Aggregating MLX parameters ({len(reference_keys)} keys) from {n_clients} client(s) using FedAvg "
        f"(weighted={weights is not None})"
    )

    if weights is not None and len(weights) == len(parameters_list):
        subset_weights: list[float] | None = [float(weights[i]) for i in consistent_indices]
    else:
        subset_weights = None
    norm_weights = _normalise_weights(subset_weights, n_clients)

    def _average_recursive(template: Any, all_values: list[Any]) -> Any:
        """Recursively average nested dicts / arrays using the shared weight vector."""
        if isinstance(template, dict):
            return {
                k: _average_recursive(template[k], [v[k] for v in all_values])
                for k in sorted(template.keys())
            }
        # NumPy/array: vectorised weighted mean (faster and numerically stable)
        if hasattr(template, "shape") and hasattr(all_values[0], "shape"):
            stacked = np.stack([np.asarray(v) for v in all_values]).astype(np.float32, copy=False)
            weights_arr = np.asarray(norm_weights, dtype=np.float32).reshape(
                (-1,) + (1,) * (stacked.ndim - 1)
            )
            weighted_mean = (stacked * weights_arr).sum(axis=0)
            return weighted_mean.astype(template.dtype, copy=False)
        # Scalar values fall back to a Python-level weighted mean.
        return float(sum(w * float(v) for w, v in zip(norm_weights, all_values)))

    averaged = {
        k: _average_recursive(
            consistent_states[0][k],
            [s[k] for s in consistent_states],
        )
        for k in sorted(reference_keys)
    }

    return serialize_numpy_state(averaged, key=key)
