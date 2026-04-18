"""Tests for templates.utils.client_splits — client ID parsing and split path resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from templates.utils.client_splits import (
    _resolve_from_meta,
    get_client_id,
    parse_client_id,
    resolve_client_split_path,
)


def test_parse_client_id_various_inputs() -> None:
    assert parse_client_id(None) is None
    assert parse_client_id(12) == 12
    assert parse_client_id(" 34 ") == 34
    assert parse_client_id("client-005") == 5
    assert parse_client_id("") is None
    assert parse_client_id("abc") is None


def test_get_client_id_prefers_explicit_and_falls_back_to_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLIENT_ID_ENV", "node-007")
    assert get_client_id(explicit="3", env_name="CLIENT_ID_ENV") == 3
    assert get_client_id(explicit=None, env_name="CLIENT_ID_ENV") == 7
    assert get_client_id(explicit=None, env_name=None) is None


def test_resolve_client_split_path_with_template_string() -> None:
    path = "splits/client_{client_id_padded}.jsonl"
    assert resolve_client_split_path(path, client_id=12).endswith("client_0012.jsonl")


def test_resolve_client_split_path_returns_existing_non_meta_file(tmp_path: Path) -> None:
    data_file = tmp_path / "data.jsonl"
    data_file.write_text("{}\n", encoding="utf-8")

    resolved = resolve_client_split_path(str(data_file), client_id=2)
    assert resolved == str(data_file)


def test_resolve_client_split_path_from_meta_file(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    meta = split_dir / "meta.json"
    meta.write_text(json.dumps({"client_files": ["c0.jsonl", "c1.jsonl"]}), encoding="utf-8")

    resolved = resolve_client_split_path(str(meta), client_id=1)
    assert resolved == str(split_dir / "c1.jsonl")


def test_resolve_client_split_path_from_meta_pattern(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "meta.json").write_text(
        json.dumps({"client_file_pattern": "client_{client_id_padded}.jsonl"}),
        encoding="utf-8",
    )

    resolved = resolve_client_split_path(str(split_dir), client_id=9)
    assert resolved == str(split_dir / "client_0009.jsonl")


def test_resolve_client_split_path_from_directory_candidate(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    candidate = split_dir / "client_0003.jsonl"
    candidate.write_text("{}\n", encoding="utf-8")

    resolved = resolve_client_split_path(str(split_dir), client_id=3)
    assert resolved == str(candidate)


def test_resolve_client_split_path_raises_when_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Unable to locate client split"):
        resolve_client_split_path(str(tmp_path / "missing"), client_id=1)


def test_resolve_from_meta_raises_when_missing_required_fields(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    meta = split_dir / "meta.json"
    meta.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")

    with pytest.raises(KeyError, match="missing client_files or client_file_pattern"):
        _resolve_from_meta(str(split_dir), str(meta), client_id=0)
