"""Tests for file_operations — platform detection and file utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tarfile

import pytest

from templates.utils import file_operations


@dataclass
class _Member:
    size: int


def test_detect_platform_mapping(monkeypatch) -> None:
    monkeypatch.setattr(file_operations.platform, "system", lambda: "Linux")
    assert file_operations.detect_platform() == "linux"

    monkeypatch.setattr(file_operations.platform, "system", lambda: "Darwin")
    assert file_operations.detect_platform() == "macos"

    monkeypatch.setattr(file_operations.platform, "system", lambda: "Windows")
    assert file_operations.detect_platform() == "windows"

    monkeypatch.setattr(file_operations.platform, "system", lambda: "Plan9")
    assert file_operations.detect_platform() == "unknown"


def test_get_member_size() -> None:
    total = file_operations.get_member_size([_Member(5), _Member(7), _Member(8)])
    assert total == 20


def test_get_file_size_human_readable(tmp_path: Path) -> None:
    kb = tmp_path / "kb.bin"
    kb.write_bytes(b"a" * 1024)
    assert file_operations.get_file_size(str(kb)).endswith("KB")

    mb = tmp_path / "mb.bin"
    mb.write_bytes(b"a" * (2 * 1024 * 1024))
    assert file_operations.get_file_size(str(mb)).endswith("MB")


def test_install_pigz_disabled_for_security() -> None:
    with pytest.raises(RuntimeError, match="Automatic pigz installation is disabled"):
        file_operations.install_pigz()


def test_safe_member_path(tmp_path: Path) -> None:
    base = str(tmp_path / "extract")
    assert file_operations._is_safe_member_path(base, "sub/file.txt") is True
    assert file_operations._is_safe_member_path(base, "../escape.txt") is False


def test_compress_directory_without_root_dir_flattens_archive(tmp_path: Path) -> None:
    project_dir = tmp_path / "FLocKit"
    project_dir.mkdir()
    (project_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")
    nested_dir = project_dir / "templates"
    nested_dir.mkdir()
    (nested_dir / "sample.txt").write_text("data\n", encoding="utf-8")

    archive_path = tmp_path / "model.tar.gz"
    file_operations.compress_directory(
        str(archive_path),
        target_directory=str(project_dir),
        include_root_dir=False,
    )

    with tarfile.open(archive_path, "r:gz") as tar_ref:
        names = tar_ref.getnames()

    assert "main.py" in names
    assert "templates" in names
    assert "templates/sample.txt" in names
    assert all(not name.startswith("FLocKit/") for name in names)
