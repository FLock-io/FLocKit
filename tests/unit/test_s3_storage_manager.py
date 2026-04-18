"""Tests for s3_storage_manager — S3 upload and download operations."""

from __future__ import annotations

from pathlib import Path

import pytest

from templates.utils import s3_storage_manager as s3m


class DummyProgress:
    def __init__(self, *_args, **_kwargs) -> None:
        self.calls = []

    def __call__(self, bytes_amount):
        self.calls.append(bytes_amount)


class FakeS3Client:
    def __init__(self) -> None:
        self.uploaded = []
        self.downloaded = []

    def upload_fileobj(self, fileobj, bucket, key, Callback=None, Config=None):
        data = fileobj.read()
        if Callback:
            Callback(len(data))
        self.uploaded.append((bucket, key, data, Config is not None))

    def head_object(self, Bucket, Key):
        return {"ContentLength": 4}

    def download_fileobj(self, bucket, key, fileobj, Callback=None):
        payload = b"data"
        fileobj.write(payload)
        if Callback:
            Callback(len(payload))
        self.downloaded.append((bucket, key, payload))


def test_hash_and_generate_file_name_in_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s3m.boto3, "client", lambda _name: FakeS3Client())
    manager = s3m.S3StorageManager("bucket")

    assert manager.hash_bytes(b"abc") == manager.hash_bytes(b"abc")
    assert manager.hash_bytes(b"abc") != manager.hash_bytes(b"xyz")

    f = tmp_path / "blob.bin"
    f.write_bytes(b"hello")
    assert manager.generate_file_name_in_hash(str(f)) == manager.hash_bytes(b"hello")


def test_upload_file_and_download_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = FakeS3Client()
    monkeypatch.setattr(s3m.boto3, "client", lambda _name: fake_client)
    monkeypatch.setattr(s3m, "ProgressPercentage", DummyProgress)

    manager = s3m.S3StorageManager("bucket-a")

    src = tmp_path / "source.bin"
    src.write_bytes(b"payload")

    manager.upload_file(str(src), "hash1")
    assert fake_client.uploaded
    bucket, key, data, has_config = fake_client.uploaded[0]
    assert bucket == "bucket-a"
    assert key == "hash1"
    assert data == b"payload"
    assert has_config is True

    target_dir = tmp_path / "downloads"
    target_dir.mkdir()
    manager.download_file("hash2", str(target_dir))

    downloaded_file = target_dir / "hash2"
    assert downloaded_file.read_bytes() == b"data"
    assert fake_client.downloaded[0][:2] == ("bucket-a", "hash2")
