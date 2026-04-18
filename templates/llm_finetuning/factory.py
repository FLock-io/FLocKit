"""
factory.py - Trainer factory for the LLM fine-tuning template.

Selects the appropriate trainer backend (PyTorch or MLX) based on hardware
detection and user preference. ``MLXTrainer`` is imported lazily and is
always defined at module scope (as ``None`` when unavailable) so that
tests and callers can reliably monkey-patch / introspect it.

Public API:
    create_trainer              - Instantiate a Trainer or MLXTrainer.
    is_mlx_runtime_available    - Backward-compatible MLX runtime check.

Dependencies:
    torch                       - PyTorch trainer backend.
    templates.utils.device      - Shared Apple Silicon / MLX runtime probe.
"""

from __future__ import annotations

from typing import Any, Union

import torch

from flockit_logger import get_logger
from ..utils.device import is_mlx_runtime_available as _is_mlx_runtime_available
from .trainer import Trainer

logger = get_logger(__name__)

# Lazy import — MLX is only available on Apple Silicon.
# ``MLXTrainer`` is always defined at module scope (``None`` when unavailable)
# so that tests and callers can reliably monkey-patch / introspect it.
try:
    from .mlx_trainer import MLXTrainer  # type: ignore[attr-defined]
    MLX_AVAILABLE = True
except ImportError:
    MLXTrainer = None  # type: ignore[assignment]
    MLX_AVAILABLE = False


def is_mlx_runtime_available() -> bool:
    """
    Backward-compatible MLX runtime check for existing call-sites and tests.

    This wrapper intentionally keeps the previous public function name while
    delegating the actual environment probe to ``templates.utils.device``.

    Returns:
        bool: ``True`` only when both conditions hold:
            1. ``MLXTrainer`` was imported successfully in this module.
            2. The shared runtime detector confirms Apple Silicon + usable MLX.
    """
    return MLX_AVAILABLE and _is_mlx_runtime_available(require_apple_silicon=True)


def create_trainer(
    model: Union[torch.nn.Module, Any],
    local_train_dataset,
    output_dir: str,
    model_save_steps: int = 40,
    use_mlx: bool = False,
) -> Trainer:
    """
    Create the appropriate trainer for the current environment.

    Args:
        model: The model to be trained.
        local_train_dataset: Dataset for local training.
        output_dir: Directory for model outputs and checkpoints.
        model_save_steps: Interval (in steps) for saving checkpoints.
        use_mlx: Whether to prefer MLX acceleration (if available).

    Returns:
        A ``Trainer`` (PyTorch) or ``MLXTrainer`` instance.

    Selection logic:
        - If ``use_mlx`` is ``True`` and runtime checks pass, returns ``MLXTrainer``.
        - Otherwise falls back to the PyTorch ``Trainer``.

    Notes:
        The fallback path is intentionally explicit and logged so operators can
        quickly understand why MLX was not selected.
    """
    should_use_mlx = (
        use_mlx
        and is_mlx_runtime_available()
    )

    if should_use_mlx:
        logger.info("Using MLX Trainer")
        return MLXTrainer(
            model=model,
            train_dataset=local_train_dataset,
            output_dir=output_dir,
            model_save_steps=model_save_steps,
        )

    if use_mlx and not MLX_AVAILABLE:
        logger.warning("MLX requested but not available - falling back to PyTorch Trainer")
    elif use_mlx and not is_mlx_runtime_available():
        logger.warning(
            "MLX requested but runtime is unavailable (requires Apple Silicon + working mlx runtime); "
            "falling back to PyTorch Trainer"
        )

    logger.info("Using PyTorch Trainer")
    return Trainer(
        model=model,
        local_train_dataset=local_train_dataset,
        output_dir=output_dir,
        model_save_steps=model_save_steps,
    )
