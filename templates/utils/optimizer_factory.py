"""
optimizer_factory.py - Factory for creating PyTorch optimizers.

Provides a single entry point, ``create_optimizer``, that maps a
configuration string (``"adam"``, ``"adamw"``, ``"sgd"``) to the
corresponding ``torch.optim`` class. Centralising this mapping removes the
duplicated ``if/elif/else`` blocks that previously appeared in multiple
templates and makes adding a new optimiser a one-line change.

Key Function:
    create_optimizer - Instantiate a PyTorch optimizer from a config name.

Dependencies:
    torch   - Optimiser implementations.
"""

from __future__ import annotations

import torch.nn as nn
import torch.optim as optim

from flockit_logger import get_logger

logger = get_logger(__name__)

# Registry of supported optimizer names -> classes.
_OPTIMIZER_MAP: dict[str, type[optim.Optimizer]] = {
    "adam": optim.Adam,
    "adamw": optim.AdamW,
    "sgd": optim.SGD,
}


def create_optimizer(
    model: nn.Module,
    name: str,
    lr: float,
    weight_decay: float = 0.0,
    *,
    only_trainable: bool = True,
    momentum: float = 0.9,
) -> optim.Optimizer:
    """
    Create a PyTorch optimizer from a config-friendly name string.

    Args:
        model: The model whose parameters will be optimised.
        name: Optimizer name — one of ``"adam"``, ``"adamw"``, ``"sgd"``
            (case-insensitive).
        lr: Learning rate.
        weight_decay: L2 regularisation strength.
        only_trainable: If True (default), only parameters with
            ``requires_grad=True`` are included.
        momentum: Momentum factor — only used by SGD.

    Returns:
        A configured ``torch.optim.Optimizer`` instance.

    Raises:
        ValueError: If *name* is not a recognised optimizer.
    """
    normalised = name.strip().lower()

    if normalised not in _OPTIMIZER_MAP:
        supported = ", ".join(sorted(_OPTIMIZER_MAP))
        logger.error(f"Unsupported optimizer '{name}' requested. Supported: {supported}")
        raise ValueError(
            f"Unsupported optimizer '{name}'. Supported: {supported}"
        )

    param_list = (
        [p for p in model.parameters() if p.requires_grad]
        if only_trainable
        else list(model.parameters())
    )
    n_params = sum(p.numel() for p in param_list)

    cls = _OPTIMIZER_MAP[normalised]

    if normalised == "sgd":
        optimizer = cls(param_list, lr=lr, weight_decay=weight_decay, momentum=momentum)
    else:
        optimizer = cls(param_list, lr=lr, weight_decay=weight_decay)

    logger.info(
        f"Created optimizer '{normalised}': lr={lr}, wd={weight_decay}, "
        f"{len(param_list)} param groups, {n_params:,} trainable parameters"
    )
    return optimizer
