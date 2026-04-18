"""
mlx_backend.py - MLX backend for the glucose prediction template.

Provides lightweight MLX implementations of the three glucose-prediction
architectures (``glucose_lstm``, ``glucose_lstm_attention``, ``nnpg``) and
all training-loop helpers needed to keep the inner loop on MLX when
running on Apple Silicon. Degrades gracefully on non-MLX hosts:
``MLX_BACKEND_AVAILABLE`` is ``False`` and ``ensure_mlx_backend_available``
raises a clear error if anything tries to use the backend anyway.

Key Classes:
    MLXGlucoseLSTM               - Bidirectional LSTM ported to MLX.
    MLXGlucoseLSTMAttention      - Bi-LSTM with simple trainable attention pooling.
    MLXNNPG                      - Feed-forward NNPG baseline in MLX.

Key Functions:
    ensure_mlx_backend_available - Raise if MLX is not importable.
    create_mlx_glucose_model     - Factory dispatching on model name.
    create_mlx_optimizer         - Build an MLX optimizer from a name string.
    create_mse_loss_and_grad_fn  - MSE value-and-grad function.
    maybe_clip_grads             - Optional gradient clipping.
    flatten_mlx_parameters       - Flatten parameters to a NumPy dict.
    load_mlx_weights             - Restore flattened weights into a model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from flockit_logger import get_logger

logger = get_logger(__name__)

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as mlx_optimizers
    from mlx.utils import tree_flatten

    MLX_BACKEND_AVAILABLE = True
except Exception as exc:  # pragma: no cover - exercised in non-MLX environments
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    mlx_optimizers = None  # type: ignore[assignment]
    tree_flatten = None  # type: ignore[assignment]
    MLX_BACKEND_AVAILABLE = False
    _MLX_IMPORT_ERROR = exc
else:
    _MLX_IMPORT_ERROR = None


_MLXModuleBase = nn.Module if MLX_BACKEND_AVAILABLE else object


class _BidirectionalLSTMBase(_MLXModuleBase):
    """Shared building block for lightweight sequence models in MLX."""

    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.forward_lstm = nn.LSTM(input_size, self.hidden_size)
        self.backward_lstm = nn.LSTM(input_size, self.hidden_size)

    def _encode_bidirectional(self, x):
        # x: [batch, time, features]
        h_fwd, _ = self.forward_lstm(x)
        h_bwd_rev, _ = self.backward_lstm(x[:, ::-1, :])
        h_bwd = h_bwd_rev[:, ::-1, :]
        return h_fwd, h_bwd


class MLXGlucoseLSTM(_BidirectionalLSTMBase):
    """MLX approximation of the original GlucoseLSTM architecture."""

    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__(input_size=input_size, hidden_size=hidden_size)
        self.fc1 = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, max(1, self.hidden_size // 2))
        self.fc3 = nn.Linear(max(1, self.hidden_size // 2), 1)

    def __call__(self, x):
        h_fwd, h_bwd = self._encode_bidirectional(x)
        features = mx.concatenate([h_fwd[:, -1, :], h_bwd[:, 0, :]], axis=-1)
        out = nn.relu(self.fc1(features))
        out = nn.relu(self.fc2(out))
        return self.fc3(out)


class MLXGlucoseLSTMAttention(_BidirectionalLSTMBase):
    """MLX sequence model with simple trainable attention pooling."""

    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__(input_size=input_size, hidden_size=hidden_size)
        fused_dim = self.hidden_size * 2
        self.attn_score = nn.Linear(fused_dim, 1, bias=False)
        self.fc1 = nn.Linear(fused_dim, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, max(1, self.hidden_size // 2))
        self.fc3 = nn.Linear(max(1, self.hidden_size // 2), 1)

    def __call__(self, x):
        h_fwd, h_bwd = self._encode_bidirectional(x)
        seq = mx.concatenate([h_fwd, h_bwd], axis=-1)
        scores = self.attn_score(seq).squeeze(-1)
        weights = mx.softmax(scores, axis=1)
        context = (seq * mx.expand_dims(weights, axis=-1)).sum(axis=1)
        out = nn.relu(self.fc1(context))
        out = nn.relu(self.fc2(out))
        return self.fc3(out)


class MLXNNPG(_MLXModuleBase):
    """MLX version of the NNPG feed-forward baseline."""

    def __init__(self, input_size: int):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 32)
        self.fc2 = nn.Linear(32, 8)
        self.fc3 = nn.Linear(8, 1)

    def __call__(self, x):
        flattened = x.reshape((x.shape[0], -1))
        out = nn.relu(self.fc1(flattened))
        out = nn.relu(self.fc2(out))
        return self.fc3(out)


def ensure_mlx_backend_available() -> None:
    """Raise a clear error when MLX backend utilities are unavailable."""
    if not MLX_BACKEND_AVAILABLE:
        raise RuntimeError(f"MLX backend unavailable: {_MLX_IMPORT_ERROR}")


def create_mlx_glucose_model(model_name: str, input_size: int):
    """Factory for MLX glucose models."""
    ensure_mlx_backend_available()
    name = str(model_name).strip().lower()

    if name in {"glucose_lstm", "lstm"}:
        return MLXGlucoseLSTM(input_size=input_size)
    if name == "glucose_lstm_attention":
        return MLXGlucoseLSTMAttention(input_size=input_size)
    if name == "nnpg":
        return MLXNNPG(input_size=input_size)

    raise ValueError(
        f"Unknown model name '{model_name}'. Available: "
        "['glucose_lstm', 'lstm', 'glucose_lstm_attention', 'nnpg']"
    )


def create_mlx_optimizer(name: str, learning_rate: float, weight_decay: float = 0.0):
    """Create MLX optimizer from config name."""
    ensure_mlx_backend_available()
    normalized = str(name or "adamw").strip().lower()

    if normalized == "adam":
        return mlx_optimizers.Adam(learning_rate=learning_rate)
    if normalized == "sgd":
        return mlx_optimizers.SGD(learning_rate=learning_rate)
    if normalized == "adafactor":
        adafactor_cls = getattr(mlx_optimizers, "Adafactor", None)
        if adafactor_cls is not None:
            return adafactor_cls(learning_rate=learning_rate)
        logger.warning("MLX Adafactor unavailable; falling back to AdamW")
        return mlx_optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    return mlx_optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)


def create_mse_loss_and_grad_fn(model):
    """Create MLX MSE loss+grad function for a model."""
    ensure_mlx_backend_available()

    def loss_fn(local_model, inputs, targets):
        preds = local_model(inputs).astype(mx.float32)
        y = targets.astype(mx.float32)
        return nn.losses.mse_loss(preds, y, reduction="mean")

    return nn.value_and_grad(model, loss_fn)


def maybe_clip_grads(grads, max_norm: float | None):
    """Apply gradient clipping if configured and available."""
    ensure_mlx_backend_available()
    if max_norm is None or max_norm <= 0:
        return grads

    clip_fn = getattr(mlx_optimizers, "clip_grad_norm", None)
    if clip_fn is None:
        logger.warning("MLX clip_grad_norm unavailable; skipping gradient clipping")
        return grads
    clipped_grads, _ = clip_fn(grads, float(max_norm))
    return clipped_grads


def flatten_mlx_parameters(model, *, only_trainable: bool = False) -> dict[Any, np.ndarray]:
    """Flatten MLX model parameters into a NumPy-serializable dict."""
    ensure_mlx_backend_available()
    source = model.trainable_parameters() if only_trainable else model.parameters()
    flat = dict(tree_flatten(source))
    return {k: np.array(v) for k, v in flat.items()}


def load_mlx_weights(model, weights: dict[Any, Any]) -> None:
    """Load flattened MLX weights into model."""
    ensure_mlx_backend_available()
    converted = []
    for k, v in weights.items():
        converted.append((k, mx.array(v) if isinstance(v, np.ndarray) else v))
    model.load_weights(converted)
