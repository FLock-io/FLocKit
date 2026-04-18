"""
Prepare client-partitioned JSONL files from the Hugging Face dataset:
  mesolitica/Malay-Dialect-Instructions

Behavior matches the current project intent:
  - Use Sarawak-only data files (sarawak-malaysia*.jsonl) by default
  - STRICT: finetuning text comes ONLY from instruction_dialect + answer_dialect
  - Output per-client JSONL files + meta.json

Default split mode is IID. Non-IID is supported via shard-based splitting (e.g. by length).

Example usage (IID, Sarawak-only default files):
  python scripts/prepare_llm_malay_dialect_sarawak_clients.py \
    --num_clients 4 \
    --out_dir ./data_splits/sarawak_iid \
    --mode iid

Example usage (non-IID, shard by length):
  python scripts/prepare_llm_malay_dialect_sarawak_clients.py \
    --num_clients 4 \
    --out_dir ./data_splits/sarawak_noniid_len \
    --mode non_iid \
    --non_iid_shard_key length \
    --non_iid_shards_per_client 2

Example usage (override data_files explicitly):
  python scripts/prepare_llm_malay_dialect_sarawak_clients.py \
    --num_clients 4 \
    --out_dir ./data_splits/sarawak_custom_files \
    --data_files sarawak-malaysia.jsonl,sarawak-malaysia-code.jsonl

Example usage (HF + ids selection in training config):
  # After split, use client_0000_ids.json to select rows from HF dataset.
  # Set data_source: huggingface and data_indices_path in your LLM config.
  data_indices_path: "data_splits/sarawak_iid/client_0000_ids.json"

Notes:
  - Rows missing instruction_dialect or answer_dialect are dropped (strict dialect-only finetuning).
  - The output JSONL rows are normalized to:
      {"instruction": "...", "response": "...", "dialect": "...", "source_file": "..."}
  - It also writes client_XXXX_ids.json files for HF-source id filtering.
  - Keep dataset_config/data_files/split consistent with training config.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Sequence

# Bootstrap: ensure project root is on path for imports
_script_dir = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_script_dir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from flockit_logger import get_logger

logger = get_logger(__name__)

try:
    from datasets import Dataset, concatenate_datasets, load_dataset
except ModuleNotFoundError as e:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: `datasets`.\n"
        "Install with: `pip install datasets`\n"
        f"Original error: {e}"
    )


DEFAULT_DATASET = "mesolitica/Malay-Dialect-Instructions"
DEFAULT_DATA_FILES = ["sarawak-malaysia.jsonl", "sarawak-malaysia-code.jsonl"]


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _as_dict(row: Any) -> Dict[str, Any]:
    if isinstance(row, dict):
        return row
    try:
        return dict(row)
    except Exception:
        return {"_raw": str(row)}


def _row_length(row: Dict[str, Any]) -> int:
    s = f"{row.get('instruction_dialect','')}\n{row.get('answer_dialect','')}"
    return len(str(s))


def _split_iid(n: int, num_clients: int, seed: int) -> List[List[int]]:
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    return [idx[i::num_clients] for i in range(num_clients)]


def _get_sort_key(row: Dict[str, Any], key: str) -> str:
    if key == "length":
        return f"{_row_length(row):012d}"
    return str(row.get(key, "") or "")


def _split_non_iid_shards(
    rows: Sequence[Dict[str, Any]],
    num_clients: int,
    *,
    seed: int,
    shard_key: str,
    shards_per_client: int,
) -> List[List[int]]:
    n = len(rows)
    if n == 0:
        return [[] for _ in range(num_clients)]
    shards_total = max(1, int(num_clients) * max(1, int(shards_per_client)))
    shard_size = max(1, math.ceil(n / shards_total))

    sorted_idx = sorted(range(n), key=lambda i: _get_sort_key(rows[i], shard_key))
    shards: List[List[int]] = []
    for s in range(shards_total):
        start = s * shard_size
        end = min(n, (s + 1) * shard_size)
        if start >= n:
            break
        shards.append(sorted_idx[start:end])

    rng = random.Random(seed)
    rng.shuffle(shards)

    parts: List[List[int]] = [[] for _ in range(num_clients)]
    for j, shard in enumerate(shards):
        parts[j % num_clients].extend(shard)
    for p in parts:
        p.sort()
    return parts


def _write_client_jsonl(out_dir: str, cid: int, rows: Sequence[Dict[str, Any]]) -> str:
    path = os.path.join(out_dir, f"client_{cid:04d}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _read_json_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        first = ""
        while True:
            ch = f.read(1)
            if not ch:
                break
            if not ch.isspace():
                first = ch
                break
        f.seek(0)
        if first == "[":
            data = json.load(f)
            if isinstance(data, list):
                rows.extend([_as_dict(x) for x in data])
            else:
                rows.append(_as_dict(data))
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(_as_dict(json.loads(line)))
    return rows


def _load_local_files_simple(local_files: List[str], ext: str):
    if ext == ".parquet":
        shards = [Dataset.from_parquet(p) for p in local_files]
    else:
        try:
            shards = [Dataset.from_json(p) for p in local_files]
        except Exception:
            rows: List[Dict[str, Any]] = []
            for p in local_files:
                rows.extend(_read_json_rows(p))
            return Dataset.from_list(rows)
    return concatenate_datasets(shards) if len(shards) > 1 else shards[0]


def _load_hf_dataset_with_fallback(dataset: str, split: str, *, config: str | None, data_files: list[str]):
    try:
        if config:
            return load_dataset(dataset, config, split=split, data_files=data_files)
        return load_dataset(dataset, split=split, data_files=data_files)
    except ValueError as e:
        msg = str(e)
        if "Invalid pattern" not in msg or "**" not in msg:
            raise

        try:
            from huggingface_hub import list_repo_files, hf_hub_download
        except Exception:
            raise

        files = list_repo_files(dataset, repo_type="dataset")
        candidates = [f for f in files if f.endswith((".parquet", ".jsonl", ".json"))]
        if not candidates:
            raise

        if any(f.endswith(".parquet") for f in candidates):
            ext = ".parquet"
            builder = "parquet"
        elif any(f.endswith(".jsonl") for f in candidates):
            ext = ".jsonl"
            builder = "json"
        else:
            ext = ".json"
            builder = "json"

        candidates = [f for f in candidates if f.endswith(ext)]
        split_lower = str(split or "").lower()
        if split_lower and split_lower != "train":
            filtered = [
                f
                for f in candidates
                if f"/{split_lower}" in f.lower()
                or f"_{split_lower}" in f.lower()
                or f"{split_lower}." in f.lower()
            ]
            if filtered:
                candidates = filtered
            else:
                logger.warning(f"Fallback loader only supports split='train'; using all {ext} files.")

        try:
            hf_paths = [f"hf://datasets/{dataset}/{p}" for p in candidates]
            return load_dataset(builder, data_files=hf_paths, split="train")
        except Exception:
            local_files = [
                hf_hub_download(repo_id=dataset, repo_type="dataset", filename=p) for p in candidates
            ]
            try:
                return load_dataset(builder, data_files=local_files, split="train")
            except NotImplementedError:
                return _load_local_files_simple(local_files, ext)


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare client-split JSONL files for Sarawak Malay dialect instructions.")
    p.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="HF dataset name")
    p.add_argument("--dataset_config", type=str, default="", help="HF dataset config (optional)")
    p.add_argument("--split", type=str, default="train", help="HF split name (default: train)")
    p.add_argument(
        "--data_files",
        type=str,
        default=",".join(DEFAULT_DATA_FILES),
        help="Comma-separated HF data_files (default: Sarawak-only files).",
    )
    p.add_argument("--num_clients", type=int, required=True, help="Number of clients")
    p.add_argument("--out_dir", type=str, required=True, help="Output folder")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--mode", type=str, default="iid", choices=["iid", "non_iid"], help="Split mode")
    p.add_argument("--non_iid_shard_key", type=str, default="length", help="Non-IID: sort key (default: length)")
    p.add_argument("--non_iid_shards_per_client", type=int, default=2, help="Non-IID: shards per client (default: 2)")
    p.add_argument(
        "--also_filter_dialect_equals",
        type=str,
        default="Sarawak",
        help="If column `dialect` exists, optionally filter to dialect==VALUE (default: Sarawak). Set empty to disable.",
    )

    args = p.parse_args()
    if args.num_clients <= 0:
        raise SystemExit("--num_clients must be > 0")

    out_dir = os.path.abspath(args.out_dir)
    _ensure_dir(out_dir)

    data_files = [s.strip() for s in str(args.data_files or "").split(",") if s.strip()]
    if not data_files:
        raise SystemExit("--data_files is empty; provide at least one jsonl filename")

    ds = _load_hf_dataset_with_fallback(
        args.dataset,
        args.split,
        config=str(args.dataset_config or "").strip() or None,
        data_files=data_files,
    )
    rows_raw = [(_as_dict(ds[i]), i) for i in range(len(ds))]

    # Optional filter by dialect label (if present).
    dial = str(args.also_filter_dialect_equals or "").strip()
    if dial and rows_raw and ("dialect" in rows_raw[0][0]):
        rows_raw = [
            (r, idx)
            for r, idx in rows_raw
            if str(r.get("dialect") or "").strip().lower() == dial.lower()
        ]

    # STRICT: keep only dialect columns and normalize into instruction/response
    rows: List[Dict[str, Any]] = []
    kept_raw_indices: List[int] = []
    dropped = 0
    for r, raw_idx in rows_raw:
        ins = str(r.get("instruction_dialect") or "").strip()
        ans = str(r.get("answer_dialect") or "").strip()
        if not ins or not ans:
            dropped += 1
            continue
        rows.append(
            {
                "instruction": ins,
                "response": ans,
                # keep provenance for debugging/repro
                "dialect": r.get("dialect"),
                "source_file": r.get("file") or r.get("source_file"),
            }
        )
        kept_raw_indices.append(int(raw_idx))

    if args.mode == "iid":
        parts = _split_iid(len(rows), args.num_clients, args.seed)
    else:
        parts = _split_non_iid_shards(
            rows,
            args.num_clients,
            seed=args.seed,
            shard_key=str(args.non_iid_shard_key or "length"),
            shards_per_client=int(args.non_iid_shards_per_client),
        )

    client_paths: List[str] = []
    client_id_paths: List[str] = []
    for cid, idxs in enumerate(parts):
        client_rows = [rows[i] for i in idxs]
        client_paths.append(_write_client_jsonl(out_dir, cid, client_rows))
        raw_ids = [kept_raw_indices[i] for i in idxs]
        id_path = os.path.join(out_dir, f"client_{cid:04d}_ids.json")
        with open(id_path, "w", encoding="utf-8") as f:
            json.dump(raw_ids, f, ensure_ascii=False)
        client_id_paths.append(id_path)

    meta = {
        "dataset": args.dataset,
        "dataset_config": str(args.dataset_config or "").strip() or None,
        "split": args.split,
        "data_files": data_files,
        "dialect_filter": dial if dial else None,
        "num_clients": args.num_clients,
        "mode": args.mode,
        "seed": args.seed,
        "client_file_pattern": "client_{cid:04d}.jsonl",
        "client_id_padding": 4,
        "client_id_type": "index",
        "client_id_split": args.split,
        "non_iid_shard_key": args.non_iid_shard_key if args.mode == "non_iid" else None,
        "non_iid_shards_per_client": args.non_iid_shards_per_client if args.mode == "non_iid" else None,
        "num_rows_raw": len(rows_raw),
        "num_rows_kept": len(rows),
        "num_rows_dropped_missing_dialect_cols": dropped,
        "rows_per_client": [len(x) for x in parts],
        "client_files": [os.path.basename(pth) for pth in client_paths],
        "client_id_files": [os.path.basename(pth) for pth in client_id_paths],
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"Wrote {args.num_clients} client files to: {out_dir}")
    logger.info(f"meta.json: {os.path.join(out_dir, 'meta.json')}")
    if dropped:
        logger.info(f"Dropped {dropped} rows missing instruction_dialect/answer_dialect")


if __name__ == "__main__":
    main()
