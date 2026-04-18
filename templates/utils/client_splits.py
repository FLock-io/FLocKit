"""
client_splits.py - Helpers for per-client dataset path resolution.

Utilities for parsing client IDs from environment variables or explicit
arguments and for resolving per-client dataset paths used in cross-silo
federated learning. Supports direct path templates (``client_{client_id}``
placeholders), ``meta.json`` index files, and the default
``client_NNNN.jsonl`` naming convention.

Public API:
    parse_client_id           - Parse an integer client ID from arbitrary input.
    get_client_id             - Resolve a client ID from explicit value or env.
    resolve_client_split_path - Build a dataset path for a specific client.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any


# -----------------------------------------------------------------------------
# Client ID parsing
# -----------------------------------------------------------------------------

def parse_client_id(value: Any) -> int | None:
    """Parse an integer client ID from *value*, returning ``None`` on failure."""
    if value is None:
        return None
    if isinstance(value, int):
        return int(value)
    s = str(value).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    m = re.search(r"(\d+)", s)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def get_client_id(*, explicit: Any = None, env_name: str | None = None) -> int | None:
    """Resolve a client ID from an explicit value or an environment variable."""
    cid = parse_client_id(explicit)
    if cid is not None:
        return cid
    if env_name is None:
        return None
    env_name = str(env_name).strip()
    if not env_name:
        return None
    env_val = os.environ.get(env_name, "")
    return parse_client_id(env_val)


# -----------------------------------------------------------------------------
# Split path resolution
# -----------------------------------------------------------------------------

def resolve_client_split_path(
    dataset_path: str,
    *,
    client_id: int | None,
    meta_filename: str = "meta.json",
) -> str:
    """
    Resolve the dataset file path for a specific client split.

    Supports:
    - Direct path templates such as ``client_{client_id_padded}.jsonl``
    - Directory layouts containing ``meta.json``
    - Default ``client_0000.jsonl`` naming under split directories
    """
    if not dataset_path:
        return dataset_path
    if client_id is None:
        return dataset_path
    if client_id < 0:
        raise ValueError(f"client_id must be non-negative, got: {client_id}")

    # Allow string formatting like ".../client_{client_id_padded}.jsonl".
    if "{client_id" in dataset_path:
        return dataset_path.format(
            client_id=client_id,
            client_id_padded=f"{client_id:04d}",
            cid=client_id,
        )

    if os.path.isfile(dataset_path):
        if os.path.basename(dataset_path) == meta_filename:
            split_dir = os.path.dirname(dataset_path)
            return _resolve_from_meta(split_dir, dataset_path, client_id)
        return dataset_path

    if os.path.isdir(dataset_path):
        meta_path = os.path.join(dataset_path, meta_filename)
        if os.path.exists(meta_path):
            return _resolve_from_meta(dataset_path, meta_path, client_id)
        candidate = os.path.join(dataset_path, f"client_{client_id:04d}.jsonl")
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        f"Unable to locate client split for client_id={client_id} under: {dataset_path}"
    )


def _resolve_from_meta(split_dir: str, meta_path: str, client_id: int) -> str:
    """
    Look up the client file path from a ``meta.json`` index (0-based).

    Resolution order:
        1. ``client_files`` - explicit list of filenames indexed by client_id.
        2. ``client_file_pattern`` (or legacy ``client_file_template``) -
           format string supporting ``client_id``, ``client_id_padded`` and
           ``cid`` placeholders.

    Existence of the resulting file is intentionally *not* verified here so
    that callers can decide how to handle missing files (e.g. download on
    demand).  Use ``os.path.exists`` at the call site if strict validation
    is required.

    Args:
        split_dir: Directory containing the meta file and client splits.
        meta_path: Path to the ``meta.json`` describing the layout.
        client_id: 0-based index of the client whose file we want to locate.

    Returns:
        Absolute path to the client's dataset file.

    Raises:
        KeyError: If the meta file does not contain a usable mapping.
    """
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f) or {}

    client_files = meta.get("client_files")
    if isinstance(client_files, list) and 0 <= client_id < len(client_files):
        return os.path.join(split_dir, str(client_files[client_id]))

    pattern = meta.get("client_file_pattern") or meta.get("client_file_template")
    if pattern:
        name = str(pattern).format(
            client_id=client_id,
            client_id_padded=f"{client_id:04d}",
            cid=client_id,
        )
        return os.path.join(split_dir, name)

    raise KeyError(
        "meta.json is missing client_files or client_file_pattern; "
        f"cannot resolve client_id={client_id}"
    )
