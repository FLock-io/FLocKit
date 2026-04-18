"""
setup.py - Initialisation entry point for the ASR template.

Registered in the template registry as the factory for the ASR task. It
configures the HuggingFace ``datasets`` audio backend (best-effort across
``datasets`` versions), seeds the Python and PyTorch RNGs, then constructs
and returns an initialised ``FLockModelASR``.

Key Functions:
    automatic_speech_recognition_init - Build and return the ASR task model.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import torch

from flockit_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from .flock_model_asr import FLockModelASR


def automatic_speech_recognition_init(args) -> "FLockModelASR":
    """
    Initialise the Whisper-small ASR task model.

    Args:
        args: OmegaConf DictConfig with all configuration sections.

    Returns:
        An initialised ``FLockModelASR`` instance.
    """
    logger.info("Initialising Whisper-small ASR task model ...")

    try:
        import datasets

        common_args = args.common_args
        backend = str(common_args.datasets_audio_backend or "").strip()
        if backend:
            if hasattr(datasets, "set_audio_backend"):
                datasets.set_audio_backend(backend)
            elif hasattr(datasets, "config") and hasattr(datasets.config, "AUDIO_BACKEND"):
                datasets.config.AUDIO_BACKEND = backend
            elif hasattr(datasets, "config") and hasattr(datasets.config, "HF_DATASETS_AUDIO_BACKEND"):
                datasets.config.HF_DATASETS_AUDIO_BACKEND = backend
            else:
                logger.warning("Unable to set datasets audio backend - using default")
        else:
            logger.info("No audio backend configured - using datasets default")
    except Exception as exc:
        logger.error(f"Failed to configure datasets audio backend: {exc}")

    seed = int(args.common_args.random_seed)
    random.seed(seed)
    torch.manual_seed(seed)

    from .flock_model_asr import FLockModelASR

    task_model = FLockModelASR(args, verbose=True)
    logger.info("ASR task model initialised successfully")
    return task_model
