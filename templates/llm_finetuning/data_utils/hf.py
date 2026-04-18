"""
hf.py - HuggingFace Hub dataset URL parsing and loading helpers.

Lightweight utilities to detect HuggingFace dataset URLs, extract a
canonical ``owner/name`` identifier from a URL or shorthand, and load a
dataset split with optional config and feature schema.

Public API:
    looks_like_hf_dataset_url   - Detect HF dataset URLs.
    parse_hf_dataset_name       - Extract dataset name from URL or ID.
    load_hf_dataset             - Load a single dataset split from the Hub.
"""

from __future__ import annotations

import os
from typing import Optional

from datasets import Features, load_dataset
from flockit_logger import get_logger

logger = get_logger(__name__)


def looks_like_hf_dataset_url(value: Optional[str]) -> bool:
    return bool(value and value.startswith("https://huggingface.co/datasets/"))


def parse_hf_dataset_name(value: Optional[str]) -> Optional[str]:
    """
    Extract Hugging Face dataset name from either a dataset ID string or a full URL.
    Examples:
      - https://huggingface.co/datasets/owner/dataset -> owner/dataset
      - owner/dataset -> owner/dataset
    """
    if not value:
        return None

    if looks_like_hf_dataset_url(value):
        name_part = value.split("datasets/", 1)[-1].strip("/")
        parts = name_part.split("/")
        if len(parts) >= 2:
            return "/".join(parts[:2])
        return parts[0] if parts else None

    # If it's not a local file path and looks like `owner/dataset`, treat it as HF dataset id
    if ("/" in value and not os.path.exists(value)
            and not value.endswith(".json") and not value.endswith(".jsonl")):
        return value
    return None


def load_hf_dataset(
    dataset_name: str,
    dataset_config: Optional[str],
    split: str,
    features: Optional[Features] = None,
):
    """
    Load a dataset directly from Hugging Face Hub.
    """
    logger.info(f"Loading Hugging Face dataset: {dataset_name} (config={dataset_config or 'default'}, split={split})")
    if dataset_config:
        data = load_dataset(dataset_name, dataset_config, split=split, features=features)
    else:
        data = load_dataset(dataset_name, split=split, features=features)
    logger.info(f"Successfully loaded dataset with {len(data)} samples from Hugging Face")

    if len(data) > 0:
        sample = data[0]
        if isinstance(sample, dict):
            logger.info(f"Hugging Face dataset sample keys: {list(sample.keys())}")
        else:
            logger.info(f"Hugging Face dataset sample type: {type(sample)}")
    return data


