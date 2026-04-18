"""
mlx_backend.py - MLX backend utilities for the ASR template.

Provides a lightweight native MLX training path for speech-to-text tasks when
running on Apple Silicon with ``mlx`` installed. The module gracefully no-ops
on non-MLX platforms: ``MLX_BACKEND_AVAILABLE`` is ``False`` and
``ensure_mlx_backend_available()`` raises a clear error if anything tries to
use the backend anyway.

Key Classes:
    MLXASRModel                  - Compact LSTM-based MLX sequence model.

Key Functions:
    ensure_mlx_backend_available - Raise if MLX is not importable.
    create_mlx_asr_model         - Factory for ``MLXASRModel``.
    create_mlx_optimizer         - Build an MLX optimizer from a name string.
    create_seq_loss_and_grad_fn  - Build the cross-entropy value-and-grad fn.
    mlx_train_step               - Single training step (with optional grad clip).
    mlx_eval_batch               - Evaluation step returning loss + generated ids.
    generate_transcription_ids   - Greedy decoding with consecutive-token dedup.
    flatten_mlx_parameters       - Flatten parameters into a NumPy-serialisable dict.
    load_mlx_weights             - Load flattened NumPy weights back into a model.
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
except Exception as exc:  # pragma: no cover - exercised on non-MLX hosts
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    mlx_optimizers = None  # type: ignore[assignment]
    tree_flatten = None  # type: ignore[assignment]
    MLX_BACKEND_AVAILABLE = False
    _MLX_IMPORT_ERROR = exc
else:
    _MLX_IMPORT_ERROR = None


_MLXModuleBase = nn.Module if MLX_BACKEND_AVAILABLE else object


class MLXASRModel(_MLXModuleBase):
    """A compact sequence model for ASR training in MLX."""

    def __init__(self, vocab_size: int, input_dim: int = 80, hidden_dim: int = 256):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)

        self.input_proj = nn.Linear(self.input_dim, self.hidden_dim)
        self.encoder = nn.LSTM(self.hidden_dim, self.hidden_dim)
        self.classifier = nn.Linear(self.hidden_dim, self.vocab_size)

    def __call__(self, input_features):
        # Whisper features come as [batch, mel_bins, time]. Convert to [batch, time, mel_bins].
        x = mx.transpose(input_features, (0, 2, 1))
        x = nn.relu(self.input_proj(x))
        h, _ = self.encoder(x)
        return self.classifier(h)


def ensure_mlx_backend_available() -> None:
    if not MLX_BACKEND_AVAILABLE:
        raise RuntimeError(f"MLX backend unavailable: {_MLX_IMPORT_ERROR}")


def create_mlx_asr_model(vocab_size: int, input_dim: int = 80, hidden_dim: int = 256):
    ensure_mlx_backend_available()
    return MLXASRModel(vocab_size=vocab_size, input_dim=input_dim, hidden_dim=hidden_dim)


def create_mlx_optimizer(name: str, learning_rate: float, weight_decay: float = 0.0):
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


def _to_mx_float(tensor) -> Any:
    return mx.array(tensor.detach().cpu().numpy().astype(np.float32, copy=False))


def _to_mx_int(tensor) -> Any:
    return mx.array(tensor.detach().cpu().numpy().astype(np.int32, copy=False))


def _compute_seq_loss(model, input_features, labels):
    logits = model(input_features).astype(mx.float32)  # [B, T, V]

    seq_len = int(min(logits.shape[1], labels.shape[1]))
    if seq_len <= 0:
        zero = mx.array(0.0, dtype=mx.float32)
        return zero, mx.array(0, dtype=mx.int32)

    aligned_logits = logits[:, :seq_len, :]
    aligned_labels = labels[:, :seq_len]

    valid_mask = aligned_labels >= 0
    safe_labels = mx.where(valid_mask, aligned_labels, mx.zeros_like(aligned_labels))

    ce = nn.losses.cross_entropy(aligned_logits, safe_labels)
    ce = ce * valid_mask.astype(mx.float32)
    ntoks = valid_mask.sum()
    ntoks_safe = mx.maximum(ntoks, 1)
    loss = ce.sum() / ntoks_safe
    return loss, ntoks


def create_seq_loss_and_grad_fn(model):
    ensure_mlx_backend_available()

    def loss_fn(local_model, input_features, labels):
        return _compute_seq_loss(local_model, input_features, labels)

    return nn.value_and_grad(model, loss_fn)


def mlx_train_step(
    model,
    loss_and_grad_fn,
    optimizer,
    input_features,
    labels,
    grad_clip_norm: float | None = None,
):
    ensure_mlx_backend_available()
    x = _to_mx_float(input_features)
    y = _to_mx_int(labels)

    (loss, ntoks), grads = loss_and_grad_fn(model, x, y)

    if grad_clip_norm is not None and grad_clip_norm > 0:
        clip_fn = getattr(mlx_optimizers, "clip_grad_norm", None)
        if clip_fn is not None:
            grads, _ = clip_fn(grads, float(grad_clip_norm))

    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss, ntoks)
    return loss, grads, ntoks


def generate_transcription_ids(model, input_features, max_new_tokens: int = 128) -> list[list[int]]:
    ensure_mlx_backend_available()
    x = _to_mx_float(input_features)
    logits = model(x)
    token_ids = mx.argmax(logits, axis=-1)
    token_ids_np = np.array(token_ids)

    generated: list[list[int]] = []
    max_tokens = max(1, int(max_new_tokens))
    for row in token_ids_np:
        compact: list[int] = []
        prev = None
        for tid in row.tolist():
            tid_int = int(tid)
            if prev is not None and tid_int == prev:
                continue
            prev = tid_int
            compact.append(tid_int)
            if len(compact) >= max_tokens:
                break
        if not compact:
            compact = [0]
        generated.append(compact)
    return generated


def mlx_eval_batch(model, input_features, labels, max_new_tokens: int = 128):
    ensure_mlx_backend_available()
    x = _to_mx_float(input_features)
    y = _to_mx_int(labels)

    loss, ntoks = _compute_seq_loss(model, x, y)
    generated = generate_transcription_ids(model, input_features, max_new_tokens=max_new_tokens)
    return loss, ntoks, generated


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
