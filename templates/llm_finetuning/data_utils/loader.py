"""
loader.py - Robust dataset loader for HuggingFace and local JSON/JSONL.

Loads datasets from HuggingFace Hub or local ``.json`` / ``.jsonl`` files
with conservative fallback handling for shard/schema mismatches. Supports
multiple downstream formats (QA, instruction-response, chat, text-only),
optional row filtering, and explicit index-based selection.

Key invariant:
    When a load failure looks chat-related (``messages`` /
    ``conversations`` columns), the loader refuses to retry with a flat
    union schema because that would destroy nested chat structures.

Key Class:
    DatasetLoader               - Configurable HF / local dataset loader.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional

from datasets import ClassLabel, Features, Value, concatenate_datasets, load_dataset


# -----------------------------------------------------------------------------
# Module-level helpers
# -----------------------------------------------------------------------------


def _is_retryable_schema_error(msg: str) -> bool:
    """
    HuggingFace Datasets common failure modes when shards/files have different columns/types.
    """
    msg = msg or ""
    return ("All the data files must have the same columns" in msg) or ("CastError" in msg)


def _looks_like_chat_error(msg: str) -> bool:
    """
    Heuristic: error text mentions nested chat columns, which we must NOT cast to a flat schema.
    """
    msg = (msg or "").lower()
    return ("messages" in msg) or ("conversations" in msg)


def _has_any_column(ds, cols: List[str]) -> bool:
    return hasattr(ds, "column_names") and any(c in getattr(ds, "column_names", []) for c in cols)


def _flat_union_features() -> Features:
    """
    Flat union schema fallback for inconsistent shards/files.
    IMPORTANT: Do not use this to cast nested chat columns like `messages`/`conversations`.
    """
    return Features(
        {
            "question": Value("string"),
            "answer": Value("string"),
            "question_ms": Value("string"),
            "answer_ms": Value("string"),
            "inputs": Value("string"),
            "targets": Value("string"),
            "instruction": Value("string"),
            "input": Value("string"),
            "output": Value("string"),
            "context": Value("string"),
            "response": Value("string"),
            "text": Value("string"),
            "system": Value("string"),
            "user": Value("string"),
            "assistant": Value("string"),
            "language": Value("string"),
            "language_code": Value("string"),
            "annotation_type": Value("string"),
            "user_id": Value("string"),
        }
    )


def _resolve_local_paths(dataset_path: str) -> List[str]:
    """
    dataset_path can be:
    - a file
    - a directory (we'll load *.jsonl + *.json)
    - a glob pattern
    """
    if os.path.isdir(dataset_path):
        return sorted(glob.glob(os.path.join(dataset_path, "*.jsonl"))) + sorted(
            glob.glob(os.path.join(dataset_path, "*.json"))
        )
    if any(ch in dataset_path for ch in ["*", "?", "["]):
        return sorted(glob.glob(dataset_path))
    return [dataset_path]


# -----------------------------------------------------------------------------
# DatasetLoader
# -----------------------------------------------------------------------------


class DatasetLoader:
    """
    Load datasets from Hugging Face or local json/jsonl with robust, conservative fallbacks.

    Key rule:
    - If an error looks chat-related (`messages`/`conversations`), do NOT retry with a flat union
      schema because it can destroy nested chat structures.
    """

    def __init__(
        self,
        logger,
        *,
        data_source: str = "huggingface",
        hf_dataset_name: Optional[str] = None,
        hf_dataset_config: Optional[str] = None,
        hf_dataset_split: str = "train",
        hf_data_files: Optional[Any] = None,
        prefer_ms_for_malay: bool = True,
        filter_column: Optional[str] = None,
        filter_value: Optional[str] = None,
        data_indices_path: Optional[str] = None,
    ):
        self.logger = logger
        self.data_source = data_source
        self.hf_dataset_name = hf_dataset_name
        self.hf_dataset_config = hf_dataset_config
        self.hf_dataset_split = hf_dataset_split or "train"
        # Optional HF data_files override (e.g., load only sarawak-*.jsonl from a dataset repo)
        # Accepts: str | list[str] | dict[str, str|list[str]]
        self.hf_data_files = hf_data_files
        self.prefer_ms_for_malay = prefer_ms_for_malay
        self.filter_column = str(filter_column or "").strip() or None
        self.filter_value = str(filter_value or "").strip() or None
        self.data_indices_path = str(data_indices_path or "").strip() or None
        self.union_features_flat = _flat_union_features()

    def _read_indices_file(self, path: str) -> List[int]:
        if not path:
            return []
        path = os.path.expanduser(os.path.expandvars(path))
        if not os.path.isabs(path) and not os.path.exists(path):
            parts = path.split(os.sep)
            if parts and parts[0] == "data":
                rel = path[len("data" + os.sep):] if path.startswith("data" + os.sep) else os.path.basename(path)
                cur = os.getcwd()
                for _ in range(6):
                    candidate = os.path.join(cur, "data", rel)
                    if os.path.exists(candidate):
                        self.logger.info(f"Resolved indices path: {path} -> {candidate}")
                        path = candidate
                        break
                    parent = os.path.dirname(cur)
                    if parent == cur:
                        break
                    cur = parent
                if not os.path.exists(path):
                    repo_root = os.path.abspath(
                        os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
                    )
                    candidate = os.path.join(repo_root, "data", rel)
                    if os.path.exists(candidate):
                        self.logger.info(f"Resolved indices path: {path} -> {candidate}")
                        path = candidate
        if not os.path.exists(path):
            raise FileNotFoundError(f"Indices file not found: {path}")
        rows: List[Any] = []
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

        out: List[int] = []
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

    def _apply_indices(self, data):
        if not self.data_indices_path:
            return data
        self.logger.info(f"Applying local indices from data_indices_path: {self.data_indices_path}")
        indices = self._read_indices_file(self.data_indices_path)
        if not indices:
            raise ValueError(f"No indices found in {self.data_indices_path}")
        if any(i < 0 for i in indices):
            raise ValueError(f"Negative indices found in {self.data_indices_path}")
        max_idx = max(indices) if indices else -1
        self.logger.info(f"Selecting {len(indices)} rows from dataset size {len(data)} (max_idx={max_idx})")
        size = len(data)
        if max_idx >= size:
            raise IndexError(
                f"Index {max_idx} out of range for dataset size {size}. "
                "Ensure ids were generated from the same HF dataset/split/data_files."
            )
        return data.select(indices)

    def _apply_optional_filter(self, data):
        """
        Optional row filtering driven by config.
        Example: filter_column="dialect", filter_value="Sarawak"
        """
        if not (self.filter_column and self.filter_value):
            return data

        col = self.filter_column
        val = self.filter_value
        if not _has_any_column(data, [col]):
            self.logger.warning(f"Requested dataset filter {col}=={val}, but column not found. Skipping filter.")
            return data

        # Handle HF ClassLabel columns (stored as int ids in rows).
        class_label: ClassLabel | None = None
        try:
            feat = getattr(getattr(data, "features", None), "get", lambda *_: None)(col)
            if isinstance(feat, ClassLabel):
                class_label = feat
        except Exception:
            class_label = None

        val_norm = str(val).strip()
        val_norm_l = val_norm.lower()

        before = len(data)

        def _match(row) -> bool:
            raw = row.get(col, None)
            if class_label is not None:
                try:
                    # raw is usually int id
                    raw = class_label.int2str(int(raw))
                except Exception:
                    pass
            s = str(raw or "").strip()
            # Case-insensitive match for robustness
            return s.lower() == val_norm_l

        data = data.filter(_match, desc=f"Filter {col}=={val_norm}")
        after = len(data)
        self.logger.info(f"Applied dataset filter {col}=={val}: {before} -> {after}")
        return data

    def _normalize_qa_columns(self, example: Dict[str, Any]) -> Dict[str, Any]:
        # Malay SFT: default prefer *_ms (can be adapted by language_code)
        if self.prefer_ms_for_malay:
            question = example.get("question_ms") or example.get("question") or ""
            answer = example.get("answer_ms") or example.get("answer") or ""
        else:
            question = example.get("question") or example.get("question_ms") or ""
            answer = example.get("answer") or example.get("answer_ms") or ""

        example["question"] = str(question or "").strip()
        example["answer"] = str(answer or "").strip()
        return example

    def _filter_nonempty_qa(self, example: Dict[str, Any]) -> bool:
        q = str(example.get("question") or "").strip()
        a = str(example.get("answer") or "").strip()
        return bool(q) and bool(a)

    def _normalize_malay_dialect_instructions(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize ``mesolitica/Malay-Dialect-Instructions``-style rows into the
        standard schema:

          - instruction: string
          - response: string

        STRICT: only the dialect-specific fields (``instruction_dialect`` /
        ``answer_dialect``) are used so training stays on dialect data and
        does not leak into standard Malay or English fallbacks.
        """
        instruction = example.get("instruction_dialect") or ""
        response = example.get("answer_dialect") or ""
        example["instruction"] = str(instruction or "").strip()
        example["response"] = str(response or "").strip()
        return example

    def _filter_nonempty_instruction(self, example: Dict[str, Any]) -> bool:
        ins = str(example.get("instruction") or "").strip()
        resp = str(example.get("response") or "").strip()
        return bool(ins) and bool(resp)

    def _load_hf(self, hf_name: str):
        # Try native schema first (preserves nested columns like messages/conversations)
        try:
            if self.hf_dataset_config:
                return load_dataset(
                    hf_name,
                    self.hf_dataset_config,
                    split=self.hf_dataset_split,
                    data_files=self.hf_data_files,
                )
            return load_dataset(hf_name, split=self.hf_dataset_split, data_files=self.hf_data_files)
        except Exception as e:
            msg = str(e)
            if not _is_retryable_schema_error(msg):
                raise

            if _looks_like_chat_error(msg):
                self.logger.error("HF load failed and looks chat(messages/conversations)-related; refusing flat cast.")
                raise

            self.logger.warning(f"HF load failed (schema mismatch). Retrying with flat union schema. Error: {e}")
            if self.hf_dataset_config:
                return load_dataset(
                    hf_name,
                    self.hf_dataset_config,
                    split=self.hf_dataset_split,
                    data_files=self.hf_data_files,
                    features=self.union_features_flat,
                )
            return load_dataset(
                hf_name,
                split=self.hf_dataset_split,
                data_files=self.hf_data_files,
                features=self.union_features_flat,
            )

    def _load_local_json(self, dataset_path: str):
        paths = _resolve_local_paths(dataset_path)

        if not paths:
            raise FileNotFoundError(f"No json/jsonl files found for: {dataset_path}")

        try:
            return load_dataset("json", data_files=paths, split="train")
        except Exception as e:
            msg = str(e)
            if not _is_retryable_schema_error(msg):
                raise

            if _looks_like_chat_error(msg):
                self.logger.error("Local load failed and looks chat(messages/conversations)-related; refusing flat cast.")
                raise

            self.logger.warning(f"Local load failed (schema mismatch). Loading per-file + concat. Error: {e}")
            shards = []
            for p in paths:
                shard = load_dataset("json", data_files=p, split="train", features=self.union_features_flat)
                shards.append(shard)
            return concatenate_datasets(shards)

    def _postprocess(self, data):
        # Apply optional dataset-level filtering first (e.g., dialect subset)
        data = self._apply_optional_filter(data)

        # Dialect-instruction datasets (mesolitica/Malay-Dialect-Instructions)
        if _has_any_column(
            data,
            ["dialect", "instruction_dialect", "answer_dialect", "instruction_ms", "answer_ms", "instruction", "answer"],
        ) and _has_any_column(data, ["dialect"]):
            # Only trigger this normalization if the dialect dataset-specific fields exist.
            if _has_any_column(data, ["instruction_dialect", "answer_dialect", "instruction_ms", "answer_ms"]):
                self.logger.info("Detected Malay dialect instruction dataset. Normalizing to instruction/response.")

                # Log 5 samples before normalization for debugging (Sarawak task)
                num_to_log = min(5, len(data))
                self.logger.info(f"LLM Sarawak dialect dataset samples (first {num_to_log}):")
                for i in range(num_to_log):
                    sample = data[i]
                    instruction_dialect = str(sample.get("instruction_dialect", ""))[:100]
                    dialect = str(sample.get("dialect", "N/A"))
                    self.logger.info(f"  [{i+1}] dialect={dialect} instruction_dialect='{instruction_dialect}...'")

                data = data.map(self._normalize_malay_dialect_instructions, desc="Normalize dialect instruction columns")
                data = data.filter(self._filter_nonempty_instruction, desc="Filter empty instruction/response rows")
                return data

        # Normalize/filter flat datasets
        if _has_any_column(data, ["question", "answer", "question_ms", "answer_ms"]):
            self.logger.info("Detected QA-style dataset. Normalizing columns and filtering empty rows.")
            data = data.map(self._normalize_qa_columns, desc="Normalize question/answer columns")
            data = data.filter(self._filter_nonempty_qa, desc="Filter empty QA rows")
            return data

        if _has_any_column(data, ["inputs", "targets"]):
            self.logger.info("Detected Aya-style dataset (inputs/targets). Filtering empty rows.")
            return data.filter(
                lambda x: bool(str(x.get("inputs") or "").strip()) and bool(str(x.get("targets") or "").strip()),
                desc="Filter empty inputs/targets rows",
            )

        # Chat datasets: keep native structure (tokenization handles it later)
        if _has_any_column(data, ["messages", "conversations"]):
            self.logger.info("Detected chat-style dataset (messages/conversations). Keeping native columns.")
            return data

        self.logger.warning(f"Unknown dataset schema. Columns: {getattr(data, 'column_names', None)}")
        return data

    def load(self, dataset_path: str, *, hf_name: Optional[str] = None):
        """
        Load and lightly normalize/filter dataset, but do NOT tokenize here.
        """
        if self.data_source == "huggingface":
            name = hf_name or self.hf_dataset_name or dataset_path
            if not name:
                raise ValueError("data_source='huggingface' but hf_dataset_name/dataset_path is empty")
            data = self._load_hf(name)
            data = self._apply_indices(data)
            return self._postprocess(data)

        if self.data_source == "local":
            if not dataset_path:
                raise ValueError("data_source='local' but dataset_path is empty")
            data = self._load_local_json(dataset_path)
            data = self._apply_indices(data)
            return self._postprocess(data)

        raise ValueError(f"Unsupported data_source: {self.data_source}")
