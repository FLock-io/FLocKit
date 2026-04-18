"""
output_manager.py - Centralized output path management for FLocKit.

Unified management of output directories (checkpoints, logs, dataset cache,
inference results, ...). All paths are derived from a configurable output
root (default: ``output``) so the codebase no longer scatters hardcoded
paths and so external systems can redirect every artefact by overriding
``tracking_args.output_root`` in the YAML config.

Key Functions:
    get_output_root         - Resolve the output root from config or default.
    get_checkpoint_dir      - Path for model checkpoints.
    get_datasets_cache_dir  - Path for extracted / cached dataset artefacts.
    get_inference_dir       - Path for inference output files.
"""

from __future__ import annotations

import os
from typing import Any

from constants import DEFAULT_OUTPUT_ROOT, REPO_ROOT
from flockit_logger import get_logger

logger = get_logger(__name__)


def get_output_root(config: Any | None = None) -> str:
    """
    Resolve the output root directory from config or default.

    Args:
        config: OmegaConf config. If provided and has tracking_args.output_root,
            that value is used. Otherwise uses DEFAULT_OUTPUT_ROOT.

    Returns:
        Absolute path to the output root directory.
    """
    root = DEFAULT_OUTPUT_ROOT
    if config is not None:
        try:
            if hasattr(config, "tracking_args") and hasattr(config.tracking_args, "output_root"):
                root = str(config.tracking_args.output_root).strip() or root
        except Exception as exc:
            logger.debug(f"Failed to resolve tracking_args.output_root from config: {exc}")
    if not os.path.isabs(root):
        root = os.path.join(REPO_ROOT, root)
    return os.path.abspath(root)


def get_checkpoint_dir(output_root: str | None = None, subdir: str = "") -> str:
    """
    Return the checkpoint directory path.

    Args:
        output_root: Base output root. If None, uses REPO_ROOT/DEFAULT_OUTPUT_ROOT.
        subdir: Optional subdirectory (e.g., "qwen-2.5-7b-instruct").

    Returns:
        Absolute path to the checkpoint directory.
    """
    if output_root is None:
        output_root = os.path.join(REPO_ROOT, DEFAULT_OUTPUT_ROOT)
    path = os.path.join(output_root, "checkpoints", subdir) if subdir else os.path.join(output_root, "checkpoints")
    return os.path.abspath(path)


def get_datasets_cache_dir(dataset_name: str, output_root: str | None = None) -> str:
    """
    Return the dataset cache extraction directory for a given dataset.

    Used when loading datasets from zip/HF that need to be extracted locally.

    Args:
        dataset_name: HuggingFace dataset ID (e.g., "malaysia-ai/sarawakmalay-whisper-format").
        output_root: Base output root. If None, uses REPO_ROOT/DEFAULT_OUTPUT_ROOT.

    Returns:
        Absolute path to the extracted cache directory.
    """
    if output_root is None:
        output_root = os.path.join(REPO_ROOT, DEFAULT_OUTPUT_ROOT)
    safe_name = dataset_name.replace("/", "__")
    path = os.path.join(output_root, "datasets_cache", safe_name, "extracted")
    return os.path.abspath(path)


def get_inference_dir(config: Any | None = None, subdir: str = "") -> str:
    """
    Return the inference output directory.

    Args:
        config: OmegaConf config for output_root. If None, uses default.
        subdir: Subdirectory for inference outputs (e.g., "asr_whisper_small_sarawakmalay_inference").

    Returns:
        Absolute path to the inference directory.
    """
    root = get_output_root(config)
    path = os.path.join(root, "inference", subdir) if subdir else os.path.join(root, "inference")
    return os.path.abspath(path)
