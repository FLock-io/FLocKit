"""
s3_storage_manager.py - AWS S3 upload and download manager.

Provides the ``S3StorageManager`` class for uploading and downloading model
artefacts to and from AWS S3, with progress tracking and multipart transfer
support. Object keys are SHA-256 content hashes so writes are idempotent
and downloads can be verified independently of the bucket.

Key Class:
    S3StorageManager    - Manages S3 transfers with progress callbacks.

Dependencies:
    boto3   - AWS S3 client and transfer config.
    tqdm    - Progress bar for transfers.
"""

from __future__ import annotations

import hashlib
import os
import threading

import boto3
from boto3.s3.transfer import TransferConfig
from tqdm import tqdm

from flockit_logger import get_logger

logger = get_logger(__name__)

S3_MODEL_IMAGES_BUCKET = "flock-fl-image"


def _safe_download_path(directory_path: str, object_key: str) -> str:
    """
    Build a safe local file path for an object download.

    The local output name must be a plain filename (no path separators) to
    prevent path traversal outside the target directory.
    """
    key = str(object_key or "").strip()
    filename = os.path.basename(key)
    if not filename or filename in {".", ".."} or filename != key:
        raise ValueError(f"Invalid object key for local download path: {object_key!r}")
    return os.path.join(directory_path, filename)


class ProgressPercentage(object):
    """Thread-safe callback that drives a tqdm progress bar during S3 transfers."""

    def __init__(self, filename, size: float, action: str):
        self._filename = filename
        self._size = size
        self._seen_so_far = 0
        self._lock = threading.Lock()
        action_desc = "Uploading" if action == "upload" else "Downloading"
        self._progress_bar = tqdm(total=self._size, unit='B', unit_scale=True, desc=f"{action_desc} {filename}")

    def __call__(self, bytes_amount):
        with self._lock:
            self._seen_so_far += bytes_amount
            self._progress_bar.update(bytes_amount)

    def __del__(self):
        self._progress_bar.close()


class S3StorageManager:
    """Manage upload/download of model artefacts to/from an AWS S3 bucket."""

    def __init__(self, images_bucket_name: str) -> None:
        self.client = boto3.client("s3")
        self.images_bucket_name = images_bucket_name
        logger.info(f"S3StorageManager initialised for bucket '{images_bucket_name}'")

    def hash_bytes(self, data: bytes) -> str:
        """Return the SHA-256 hex digest of *data*."""
        return hashlib.sha256(data).hexdigest()

    def generate_file_name_in_hash(self, filepath: str) -> str:
        """Return the SHA-256 hex digest of a file's contents."""
        with open(filepath, "rb") as f:
            return self.hash_bytes(f.read())

    def upload_file(self, file_path: str, _hash: str) -> None:
        """Upload a local file to S3 using *_hash* as the object key."""
        file_size = os.path.getsize(file_path)
        logger.info(f"Uploading '{file_path}' ({file_size / (1024**2):.2f} MB) to s3://{self.images_bucket_name}/{_hash}")
        try:
            config = TransferConfig(use_threads=True)
            with open(file_path, 'rb') as file:
                self.client.upload_fileobj(
                    file,
                    self.images_bucket_name,
                    _hash,
                    Callback=ProgressPercentage(file_path, os.path.getsize(file_path), "upload"),
                    Config=config
                )
            logger.success(f"{file_path} file uploaded successfully")
        except Exception as e:
            logger.error(f"Upload failed to S3, error: {e}")
            raise

    def download_file(self, _hash: str, directory_path: str) -> None:
        """Download the object keyed by *_hash* into *directory_path*."""
        os.makedirs(directory_path, exist_ok=True)
        file_path = _safe_download_path(directory_path, _hash)
        logger.info(f"Downloading s3://{self.images_bucket_name}/{_hash} to '{file_path}'")
        try:
            response = self.client.head_object(Bucket=self.images_bucket_name, Key=_hash)
            size = response['ContentLength']

            with open(file_path, 'wb') as file:
                self.client.download_fileobj(
                    self.images_bucket_name,
                    _hash,
                    file,
                    Callback=ProgressPercentage(file_path, size, "download")
                )
            logger.success(f"{file_path} file downloaded successfully")
        except Exception as e:
            logger.error(f"Download failed from S3, error: {e}")
            raise
