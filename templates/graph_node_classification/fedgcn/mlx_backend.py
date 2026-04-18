"""
mlx_backend.py - MLX backend for the FedGCN template.

Implements a lightweight 2-layer GCN directly in MLX (no PyTorch interop in
the inner loop) along with helper functions for cross-entropy training,
optional gradient clipping, evaluation, and parameter serialisation. The
module degrades gracefully on non-MLX hosts: ``MLX_BACKEND_AVAILABLE`` is
``False`` and ``ensure_mlx_backend_available()`` raises a clear error.

Key Classes:
    MLXGraphConvolutionLayer            - ``A @ (X W + b)`` graph conv layer.
    MLXSimpleGCN                        - 2-layer GCN with dropout / activation.

Key Functions:
    ensure_mlx_backend_available        - Raise if MLX is not importable.
    create_mlx_gcn_model                - Factory for ``MLXSimpleGCN``.
    create_mlx_optimizer                - Build an MLX optimizer from a name.
    create_cross_entropy_loss_and_grad_fn - Build cross-entropy value-and-grad fn.
    maybe_clip_grads                    - Optional gradient clipping (no-op if unset).
    flatten_mlx_parameters              - Flatten parameters to a NumPy dict.
    load_mlx_weights                    - Restore flattened weights into a model.
    evaluate_metrics                    - Return ``(loss, accuracy)`` for a mask.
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


class MLXGraphConvolutionLayer(_MLXModuleBase):
    """Basic graph convolution in MLX: A(XW + b)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features, bias=bias)

    def __call__(self, input_features, adjacency):
        return adjacency @ self.proj(input_features)


class MLXSimpleGCN(_MLXModuleBase):
    """Two-layer GCN implemented using MLX ops."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.5,
        activation: str = "relu",
        use_bias: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = 2
        self.dropout = float(dropout)

        self.gc1 = MLXGraphConvolutionLayer(num_features, self.hidden_dim, bias=use_bias)
        self.gc2 = MLXGraphConvolutionLayer(self.hidden_dim, num_classes, bias=use_bias)
        self.dropout_layer = nn.Dropout(p=self.dropout)

        self._activation_name = str(activation).strip().lower()
        if self._activation_name not in {"relu", "tanh", "sigmoid"}:
            raise ValueError(
                f"Unsupported activation '{activation}'. Choose from ['relu', 'tanh', 'sigmoid']"
            )

    def _activate(self, x):
        if self._activation_name == "tanh":
            return mx.tanh(x)
        if self._activation_name == "sigmoid":
            return mx.sigmoid(x)
        return nn.relu(x)

    def __call__(self, features, adjacency):
        x = self.gc1(features, adjacency)
        x = self._activate(x)
        x = self.dropout_layer(x)
        return self.gc2(x, adjacency)


def ensure_mlx_backend_available() -> None:
    if not MLX_BACKEND_AVAILABLE:
        raise RuntimeError(f"MLX backend unavailable: {_MLX_IMPORT_ERROR}")


def create_mlx_gcn_model(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float = 0.5,
    activation: str = "relu",
    use_bias: bool = True,
):
    ensure_mlx_backend_available()
    return MLXSimpleGCN(
        num_features=input_dim,
        hidden_dim=hidden_dim,
        num_classes=output_dim,
        dropout=dropout,
        activation=activation,
        use_bias=use_bias,
    )


def create_mlx_optimizer(name: str, learning_rate: float, weight_decay: float = 0.0):
    ensure_mlx_backend_available()
    normalized = str(name or "adam").strip().lower()

    if normalized == "sgd":
        return mlx_optimizers.SGD(learning_rate=learning_rate)
    if normalized == "adamw":
        return mlx_optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    if normalized == "adafactor":
        adafactor_cls = getattr(mlx_optimizers, "Adafactor", None)
        if adafactor_cls is not None:
            return adafactor_cls(learning_rate=learning_rate)
        logger.warning("MLX Adafactor unavailable; falling back to Adam")
    return mlx_optimizers.Adam(learning_rate=learning_rate)


def create_cross_entropy_loss_and_grad_fn(model):
    ensure_mlx_backend_available()

    def loss_fn(local_model, features, adjacency, labels, train_mask):
        logits = local_model(features, adjacency)
        train_logits = logits[train_mask]
        train_labels = labels[train_mask]
        loss = nn.losses.cross_entropy(train_logits, train_labels)
        return mx.mean(loss)

    return nn.value_and_grad(model, loss_fn)


def maybe_clip_grads(grads, max_norm: float | None):
    ensure_mlx_backend_available()
    if max_norm is None or max_norm <= 0:
        return grads

    clip_fn = getattr(mlx_optimizers, "clip_grad_norm", None)
    if clip_fn is None:
        return grads
    clipped_grads, _ = clip_fn(grads, float(max_norm))
    return clipped_grads


def flatten_mlx_parameters(model, *, only_trainable: bool = False) -> dict[Any, np.ndarray]:
    ensure_mlx_backend_available()
    source = model.trainable_parameters() if only_trainable else model.parameters()
    flat = dict(tree_flatten(source))
    return {k: np.array(v) for k, v in flat.items()}


def load_mlx_weights(model, weights: dict[Any, Any]) -> None:
    ensure_mlx_backend_available()
    converted = []
    for k, v in weights.items():
        converted.append((k, mx.array(v) if isinstance(v, np.ndarray) else v))
    model.load_weights(converted)


def evaluate_metrics(model, features, adjacency, labels, mask) -> tuple[float, float]:
    """Return (loss, accuracy) for the selected node mask."""
    ensure_mlx_backend_available()
    logits = model(features, adjacency)
    masked_logits = logits[mask]
    masked_labels = labels[mask]

    if masked_labels.shape[0] == 0:
        return float("inf"), 0.0

    loss = nn.losses.cross_entropy(masked_logits, masked_labels)
    avg_loss = float(mx.mean(loss).item())

    pred = mx.argmax(masked_logits, axis=1)
    acc = float(mx.mean((pred == masked_labels).astype(mx.float32)).item())
    return avg_loss, acc
