"""
data_utils - Dataset and data-prep utilities for LLM finetuning.

Centralises HuggingFace dataset URL parsing / loading, chat-dataset
normalisation, and prompt building plus tokenisation / label-masking.

Public API:
    ChatDatasetNormalizer       - Normalise heterogeneous chat datasets.
    DatasetLoader               - Robust HF / local dataset loader.
    build_prompt_and_full_text  - Build (prompt, full) text pair from a row.
    tokenize_and_build_labels   - Tokenise pair and build SFT labels.
    load_hf_dataset             - Load a dataset from HuggingFace Hub.
    looks_like_hf_dataset_url   - Detect HF dataset URLs.
    parse_hf_dataset_name       - Extract dataset name from URL or ID.
"""

from . import chat_normalizer as chat
from . import hf as hf
from . import loader as loader
from . import tokenization as tokenization

from .chat_normalizer import ChatDatasetNormalizer
from .hf import load_hf_dataset, looks_like_hf_dataset_url, parse_hf_dataset_name
from .loader import DatasetLoader
from .tokenization import build_prompt_and_full_text, tokenize_and_build_labels

__all__ = [
    # module namespaces
    "chat",
    "hf",
    "loader",
    "tokenization",
    # stable public symbols
    "ChatDatasetNormalizer",
    "DatasetLoader",
    "build_prompt_and_full_text",
    "load_hf_dataset",
    "looks_like_hf_dataset_url",
    "parse_hf_dataset_name",
    "tokenize_and_build_labels",
]


