"""
Prepare client-partitioned ID files for the ASR dataset:
  malaysia-ai/sarawakmalay-whisper-format

This script writes ONLY indices (ids) for HF loading.
Note: ids are generated after filtering rows with missing audio files,
matching the training loader behavior.

Outputs:
  - client_0000_ids.json ... client_{N-1}_ids.json
  - meta.json

Example usage (IID):
  python scripts/prepare_asr_sarawakmalay_whisper_format_client_ids.py \
    --num_clients 4 \
    --out_dir ./data_splits/asr_sarawak_iid \
    --mode iid

Example usage (non-IID, shard by transcript length):
  python scripts/prepare_asr_sarawakmalay_whisper_format_client_ids.py \
    --num_clients 4 \
    --out_dir ./data_splits/asr_sarawak_noniid_len \
    --mode non_iid \
    --non_iid_shard_key length \
    --non_iid_shards_per_client 2

Example usage (HF + ids selection in ASR config):
  # Set data_source: huggingface and data_indices_path in your ASR config.
  data_indices_path: "data_splits/asr_sarawak_iid/client_0000_ids.json"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import zipfile
from typing import Any, Dict, List, Sequence

# Bootstrap: ensure project root is on path for imports
_script_dir = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_script_dir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from templates.utils.output_manager import get_datasets_cache_dir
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


DEFAULT_DATASET = "malaysia-ai/sarawakmalay-whisper-format"
DEFAULT_JSON_FILENAME = "dataset.json"
DEFAULT_AUDIO_ZIP_FILENAME = "sarawakmalay.zip"
DEFAULT_AUDIO_FILENAME_COLUMN = "audio_filename"


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _as_dict(row: Any) -> Dict[str, Any]:
    if isinstance(row, dict):
        return row
    try:
        return dict(row)
    except Exception:
        return {"_raw": str(row)}


def _row_length(row: Dict[str, Any], text_column: str | None) -> int:
    if text_column:
        s = str(row.get(text_column) or "")
        return len(s)
    for k in ("text", "sentence", "transcript", "transcription"):
        if k in row:
            return len(str(row.get(k) or ""))
    return len(str(row))


def _split_iid(n: int, num_clients: int, seed: int) -> List[List[int]]:
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    return [idx[i::num_clients] for i in range(num_clients)]


def _get_sort_key(row: Dict[str, Any], key: str, text_column: str | None) -> str:
    if key == "length":
        return f"{_row_length(row, text_column):012d}"
    return str(row.get(key, "") or "")


def _split_non_iid_shards(
    rows: Sequence[Dict[str, Any]],
    num_clients: int,
    *,
    seed: int,
    shard_key: str,
    shards_per_client: int,
    text_column: str | None,
) -> List[List[int]]:
    n = len(rows)
    if n == 0:
        return [[] for _ in range(num_clients)]
    shards_total = max(1, int(num_clients) * max(1, int(shards_per_client)))
    shard_size = max(1, math.ceil(n / shards_total))

    sorted_idx = sorted(range(n), key=lambda i: _get_sort_key(rows[i], shard_key, text_column))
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
            return load_dataset(dataset, config, split=split, data_files=data_files or None)
        return load_dataset(dataset, split=split, data_files=data_files or None)
    except ValueError as e:
        msg = str(e)
        if "Invalid pattern" not in msg or "**" not in msg:
            raise

        try:
            from huggingface_hub import hf_hub_download, list_repo_files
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


def _load_sarawak_dataset(
    dataset: str,
    split: str,
    *,
    config: str | None,
    data_files: list[str],
    revision: str | None,
    json_filename: str,
):
    if dataset == DEFAULT_DATASET:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as e:
            raise RuntimeError(
                "Missing dependency: `huggingface_hub`. "
                "Install with: `pip install huggingface_hub`"
            ) from e

        json_path = hf_hub_download(
            repo_id=dataset, repo_type="dataset", filename=json_filename, revision=revision or None
        )
        zip_path = hf_hub_download(
            repo_id=dataset,
            repo_type="dataset",
            filename=DEFAULT_AUDIO_ZIP_FILENAME,
            revision=revision or None,
        )

        extract_dir = get_datasets_cache_dir(dataset)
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
        audio_filename_column = DEFAULT_AUDIO_FILENAME_COLUMN
        if audio_filename_column not in cols:
            for cand in ("audio_filename", "audio", "path", "file", "filename"):
                if cand in cols:
                    audio_filename_column = cand
                    break

        def resolve_audio(rel: str) -> str:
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

        ds = ds.map(lambda ex: {"_audio_path": resolve_audio(ex[audio_filename_column])})

        def _file_exists(ex):
            path = ex.get("_audio_path")
            return isinstance(path, str) and os.path.exists(path)

        before = len(ds)
        ds = ds.filter(_file_exists)
        after = len(ds)
        if after < before:
            logger.warning(f"Filtered out {before - after} samples with missing audio files.")
        ds = ds.remove_columns("_audio_path")
        return ds

    try:
        return _load_hf_dataset_with_fallback(dataset, split, config=config, data_files=data_files)
    except Exception as e:
        logger.warning(f"HF load failed; falling back to {json_filename}. Error={e}")
        try:
            from huggingface_hub import hf_hub_download
        except Exception as e2:
            raise RuntimeError(
                "Fallback requires huggingface_hub. Please install it or fix the HF dataset load."
            ) from e2

        json_path = hf_hub_download(
            repo_id=dataset, repo_type="dataset", filename=json_filename, revision=revision or None
        )
        return load_dataset("json", data_files=json_path, split="train")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Prepare client id splits for malaysia-ai/sarawakmalay-whisper-format."
    )
    p.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="HF dataset name")
    p.add_argument("--dataset_config", type=str, default="", help="HF dataset config (optional)")
    p.add_argument("--dataset_revision", type=str, default="", help="HF dataset revision (optional)")
    p.add_argument(
        "--dataset_json_filename",
        type=str,
        default=DEFAULT_JSON_FILENAME,
        help="Fallback dataset JSON filename (default: dataset.json)",
    )
    p.add_argument("--split", type=str, default="train", help="HF split name (default: train)")
    p.add_argument(
        "--data_files",
        type=str,
        default="",
        help="Comma-separated HF data_files override (optional)",
    )
    p.add_argument("--num_clients", type=int, required=True, help="Number of clients")
    p.add_argument("--out_dir", type=str, required=True, help="Output folder")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--mode", type=str, default="iid", choices=["iid", "non_iid"], help="Split mode")
    p.add_argument(
        "--non_iid_shard_key",
        type=str,
        default="length",
        help="Non-IID: sort key. Use 'length' or a dataset column name.",
    )
    p.add_argument(
        "--non_iid_shards_per_client",
        type=int,
        default=2,
        help="Non-IID: number of shards per client (default: 2).",
    )
    p.add_argument(
        "--text_column",
        type=str,
        default="text",
        help="Text column for length-based sharding (default: text).",
    )

    args = p.parse_args()
    if args.num_clients <= 0:
        raise SystemExit("--num_clients must be > 0")

    out_dir = os.path.abspath(args.out_dir)
    _ensure_dir(out_dir)

    data_files = [s.strip() for s in str(args.data_files or "").split(",") if s.strip()]
    ds = _load_sarawak_dataset(
        args.dataset,
        args.split,
        config=str(args.dataset_config or "").strip() or None,
        data_files=data_files,
        revision=str(args.dataset_revision or "").strip() or None,
        json_filename=str(args.dataset_json_filename or DEFAULT_JSON_FILENAME),
    )
    rows = [_as_dict(ds[i]) for i in range(len(ds))]

    text_column = str(args.text_column or "").strip() or None
    if args.mode == "iid":
        parts = _split_iid(len(rows), args.num_clients, args.seed)
    else:
        parts = _split_non_iid_shards(
            rows,
            args.num_clients,
            seed=args.seed,
            shard_key=str(args.non_iid_shard_key or "length"),
            shards_per_client=int(args.non_iid_shards_per_client),
            text_column=text_column,
        )

    client_id_paths: List[str] = []
    for cid, idxs in enumerate(parts):
        id_path = os.path.join(out_dir, f"client_{cid:04d}_ids.json")
        with open(id_path, "w", encoding="utf-8") as f:
            json.dump(list(idxs), f, ensure_ascii=False)
        client_id_paths.append(id_path)

    meta = {
        "dataset": args.dataset,
        "dataset_config": str(args.dataset_config or "").strip() or None,
        "dataset_revision": str(args.dataset_revision or "").strip() or None,
        "dataset_json_filename": str(args.dataset_json_filename or DEFAULT_JSON_FILENAME),
        "split": args.split,
        "data_files": data_files or None,
        "num_clients": args.num_clients,
        "mode": args.mode,
        "seed": args.seed,
        "client_id_type": "index",
        "client_id_split": args.split,
        "client_id_padding": 4,
        "client_id_files": [os.path.basename(pth) for pth in client_id_paths],
        "non_iid_shard_key": args.non_iid_shard_key if args.mode == "non_iid" else None,
        "non_iid_shards_per_client": args.non_iid_shards_per_client if args.mode == "non_iid" else None,
        "text_column": text_column,
        "num_rows_total": len(rows),
        "rows_per_client": [len(x) for x in parts],
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"Wrote {args.num_clients} client id files to: {out_dir}")
    logger.info(f"meta.json: {os.path.join(out_dir, 'meta.json')}")


if __name__ == "__main__":
    main()
