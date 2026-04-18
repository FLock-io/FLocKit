"""
asr_helpers.py - Helper utilities for the ASR template.

Collection of dataset-loading and column-detection helpers used by the ASR
template. Covers HuggingFace dataset loading, train/test split fallback,
local JSON/JSONL discovery, indices-file parsing for client splits, and a
specialised loader for the ``malaysia-ai/sarawakmalay-whisper-format``
zip-based dataset layout.

Key Classes:
    EpochProgress                              - tqdm-based per-epoch progress wrapper.

Key Functions:
    _ensure_train_test_splits                  - Materialise train/test splits.
    _auto_pick_audio_column                    - Detect the audio column in an example.
    _auto_pick_text_column                     - Detect the text column in an example.
    _resolve_local_json_paths                  - Expand globs / dirs to JSON/JSONL paths.
    _read_indices_file                         - Parse a per-client indices file.
    _load_sarawakmalay_whisper_format_via_zip  - Load the Sarawak Malay zip dataset.
"""
from __future__ import annotations

import glob
import json
import os
import zipfile
from functools import partial
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

from constants import REPO_ROOT
from flockit_logger import get_logger
from templates.utils.output_manager import get_datasets_cache_dir

logger = get_logger(__name__)


class EpochProgress:
    def __init__(self, loader, *, num_epochs: int, desc_prefix: str = "train"):
        self.loader = loader
        self.num_epochs = int(num_epochs)
        self.desc_prefix = desc_prefix
        self._epoch = 0

    def __iter__(self):
        self._epoch += 1
        return iter(
            tqdm(
                self.loader,
                desc=f"{self.desc_prefix} epoch {self._epoch}/{self.num_epochs}",
                leave=False,
            )
        )

    def __len__(self):
        if hasattr(self.loader, "__len__"):
            return len(self.loader)
        raise TypeError("Loader has no length")


def _ensure_train_test_splits(
    ds: Dataset | DatasetDict,
    *,
    seed: int,
    test_size: float,
    train_split_name: str | None = None,
    test_split_name: str | None = None,
) -> tuple[Dataset, Dataset]:
    if isinstance(ds, DatasetDict):
        if train_split_name and test_split_name and train_split_name in ds and test_split_name in ds:
            return ds[train_split_name], ds[test_split_name]
        if "train" in ds and "test" in ds:
            return ds["train"], ds["test"]
        if "train" in ds:
            split = ds["train"].train_test_split(test_size=test_size, seed=seed)
            return split["train"], split["test"]
        first_key = list(ds.keys())[0]
        split = ds[first_key].train_test_split(test_size=test_size, seed=seed)
        return split["train"], split["test"]

    split2 = ds.train_test_split(test_size=test_size, seed=seed)
    return split2["train"], split2["test"]


def _auto_pick_audio_column(example: dict) -> str:
    for k, v in example.items():
        if isinstance(v, dict) and ("array" in v or "path" in v) and ("sampling_rate" in v or "sr" in v):
            return k
    if "audio" in example:
        return "audio"
    raise KeyError(f"Could not auto-detect audio column from keys={list(example.keys())}")


def _auto_pick_text_column(example: dict) -> str:
    for k in ("text", "sentence", "transcript", "transcription"):
        if k in example and isinstance(example[k], str):
            return k
    deny = {"id", "uuid", "path", "audio", "file", "file_name", "filename", "speaker_id"}
    for k, v in example.items():
        if k in deny:
            continue
        if isinstance(v, str) and v.strip():
            return k
    raise KeyError(f"Could not auto-detect text column from keys={list(example.keys())}")


def _resolve_audio_path(rel: str, extract_dir: str, file_index: dict[str, str]) -> str:
    """Resolve a relative audio path to an absolute path. Module-level for picklability."""
    rel = str(rel)
    p1 = os.path.join(extract_dir, rel)
    if os.path.exists(p1):
        return p1
    base = os.path.basename(rel)
    if base in file_index:
        return file_index[base]
    stem = os.path.splitext(base)[0]
    if stem in file_index:
        return file_index[stem]
    return rel


def _map_add_audio_column(
    ex: dict,
    extract_dir: str,
    file_index: dict[str, str],
    audio_filename_column: str,
) -> dict:
    """Map example to add resolved audio path. Module-level for picklability with num_proc."""
    return {"audio": _resolve_audio_path(ex[audio_filename_column], extract_dir, file_index)}


def _resolve_local_json_paths(dataset_path: str) -> list[str]:
    if os.path.isdir(dataset_path):
        return sorted(glob.glob(os.path.join(dataset_path, "*.jsonl"))) + sorted(
            glob.glob(os.path.join(dataset_path, "*.json"))
        )
    if any(ch in dataset_path for ch in ["*", "?", "["]):
        return sorted(glob.glob(dataset_path))
    return [dataset_path]


def _read_indices_file(path: str) -> list[int]:
    if not path:
        return []
    path = os.path.expanduser(os.path.expandvars(path))
    if not os.path.isabs(path) and not os.path.exists(path):
        parts = path.split(os.sep)
        if parts and parts[0] == "data":
            rel = path[len("data" + os.sep):] if path.startswith("data" + os.sep) else os.path.basename(path)
            cur = os.getcwd()
            # Walk up to 6 parent directories to locate the project-level "data/" folder.
            for _ in range(6):
                candidate = os.path.join(cur, "data", rel)
                if os.path.exists(candidate):
                    logger.info(f"Resolved indices path: {path} -> {candidate}")
                    path = candidate
                    break
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent
            if not os.path.exists(path):
                candidate = os.path.join(REPO_ROOT, "data", rel)
                if os.path.exists(candidate):
                    logger.info(f"Resolved indices path: {path} -> {candidate}")
                    path = candidate
    if not os.path.exists(path):
        raise FileNotFoundError(f"Indices file not found: {path}")

    rows: list[Any] = []
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for key in ("indices", "ids", "client_indices", "client_ids"):
                if key in data and isinstance(data[key], list):
                    rows = data[key]
                    break
        elif isinstance(data, list):
            rows = data
    else:
        with open(path, "r", encoding="utf-8") as f:
            rows = [ln.strip() for ln in f if ln.strip()]

    out: list[int] = []
    for x in rows:
        if isinstance(x, int):
            out.append(int(x))
            continue
        s = str(x).strip()
        if not s:
            continue
        if s.isdigit():
            out.append(int(s))
            continue
        raise ValueError(f"Non-integer id found in indices file: {s}")
    return out


def _load_sarawakmalay_whisper_format_via_zip(
    *,
    dataset_name: str,
    revision: str | None,
    sampling_rate: int,
    test_size: float,
    seed: int,
    indices: list[int] | None = None,
    max_train_samples=None,
    max_test_samples=None,
    json_filename: str = "dataset.json",
    audio_zip_filename: str = "sarawakmalay.zip",
    audio_filename_column: str = "audio_filename",
    text_column: str = "text",
):
    json_path = hf_hub_download(
        repo_id=dataset_name, repo_type="dataset", filename=json_filename, revision=revision
    )
    zip_path = hf_hub_download(
        repo_id=dataset_name, repo_type="dataset", filename=audio_zip_filename, revision=revision
    )

    extract_dir = get_datasets_cache_dir(dataset_name)
    os.makedirs(extract_dir, exist_ok=True)
    marker = os.path.join(extract_dir, f".extracted_{os.path.basename(zip_path)}")
    if not os.path.exists(marker):
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        with open(marker, "w", encoding="utf-8") as f:
            f.write("ok\n")

    file_index: dict[str, str] = {}
    for root, _dirs, files in os.walk(extract_dir):
        for fn in files:
            file_index[fn] = os.path.join(root, fn)
            stem = os.path.splitext(fn)[0]
            if stem not in file_index:
                file_index[stem] = os.path.join(root, fn)

    ds = load_dataset("json", data_files=json_path, split="train")
    cols = set(ds.column_names)
    if audio_filename_column not in cols:
        for cand in ("audio_filename", "audio", "path", "file", "filename"):
            if cand in cols:
                audio_filename_column = cand
                break
    if text_column not in cols:
        for cand in ("text", "sentence", "transcript", "transcription"):
            if cand in cols:
                text_column = cand
                break

    # Use parallel map for larger datasets; partial ensures picklability
    num_proc = min(4, os.cpu_count() or 1) if len(ds) > 500 else 0
    mapper = partial(
        _map_add_audio_column,
        extract_dir=extract_dir,
        file_index=file_index,
        audio_filename_column=audio_filename_column,
    )
    ds = ds.map(mapper, num_proc=num_proc, desc="Resolving audio paths")

    def _file_exists(ex):
        path = ex["audio"]
        return isinstance(path, str) and os.path.exists(path)

    before_len = len(ds)
    ds = ds.filter(_file_exists)
    after_len = len(ds)
    if after_len < before_len:
        logger.warning(f"Filtered out {before_len - after_len} samples with missing audio files.")

    if indices:
        max_idx = max(indices) if indices else -1
        logger.info(
            f"Selecting {len(indices)} rows from dataset size {len(ds)} (max_idx={max_idx})"
        )
        ds = ds.select(indices)

    if text_column != "text" and "text" not in ds.column_names:
        ds = ds.rename_column(text_column, "text")

    train_hf, test_hf = _ensure_train_test_splits(ds, seed=seed, test_size=test_size)

    if max_train_samples is not None:
        n = min(int(max_train_samples), len(train_hf))
        train_hf = train_hf.select(range(n))
    if max_test_samples is not None:
        n = min(int(max_test_samples), len(test_hf))
        test_hf = test_hf.select(range(n))

    return train_hf, test_hf
