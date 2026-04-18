"""
nami_cloud_manager.py - NAMI Cloud (S3-compatible) storage manager.

Provides the ``NAMICloudStorageManager`` class for uploading and downloading
model artefacts to and from the NAMI Cloud object-storage service, which
exposes an S3-compatible API. Credentials are sourced from explicit
arguments or ``NAMI_*`` environment variables; ``boto3`` is imported
lazily so the rest of FLocKit can run without it installed.

Key Class:
    NAMICloudStorageManager - Manages NAMI Cloud transfers.

Environment:
    NAMI_ACCESS_KEY - Access key for NAMI Cloud (required).
    NAMI_SECRET_KEY - Secret key for NAMI Cloud (required).
    NAMI_BUCKET     - Optional bucket name override (default: fl-walrus-poc).

Dependencies:
    boto3   - S3 client (optional, imported lazily).
    tqdm    - Progress bar for transfers.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
import typing

from tqdm import tqdm

from flockit_logger import get_logger

logger = get_logger(__name__)

# Dynamically import boto3 (only when needed)
try:
    import boto3
    from boto3.s3.transfer import TransferConfig
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False


def _safe_download_path(directory_path: str, object_key: str) -> str:
    """
    Build a safe local path for downloaded objects.

    Only plain filenames are accepted for local writes to prevent path traversal.
    """
    key = str(object_key or "").strip()
    filename = os.path.basename(key)
    if not filename or filename in {".", ".."} or filename != key:
        raise ValueError(f"Invalid object key for local download path: {object_key!r}")
    return os.path.join(directory_path, filename)


class ProgressPercentage(object):
    """Progress callback for file upload/download operations"""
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


class NAMICloudStorageManager:
    """
    NAMI Cloud storage manager using Direct S3-compatible API.

    Uses Direct S3 API with access key + secret key.
    Environment variables required:
    - NAMI_ACCESS_KEY: Access key for NAMI Cloud
    - NAMI_SECRET_KEY: Secret key for NAMI Cloud
    - NAMI_BUCKET (optional): Bucket name, defaults to "fl-walrus-poc"
    """

    NAMI_CLOUD_BUCKET = "fl-walrus-poc"
    NAMI_CLOUD_ENDPOINT = "https://storage.nami.cloud"

    def __init__(self,
                 bucket_name: str = None,
                 endpoint_url: str = None,
                 access_key: str = None,
                 secret_key: str = None) -> None:
        """
        Initialize NAMI Cloud storage manager.

        Args:
            bucket_name: The bucket name in NAMI Cloud (defaults to NAMI_CLOUD_BUCKET or NAMI_BUCKET env var)
            endpoint_url: NAMI Cloud endpoint URL (defaults to NAMI_CLOUD_ENDPOINT)
            access_key: Access key (reads from NAMI_ACCESS_KEY environment variable if not provided)
            secret_key: Secret key (reads from NAMI_SECRET_KEY environment variable if not provided)

        Raises:
            ValueError: If required credentials are missing
            ImportError: If boto3 is not installed
            RuntimeError: If S3 client initialization fails
        """
        # NAMI Cloud rejects requests with the default boto3 SHA256 trailers,
        # so checksums must be sent only when the API actually requires them.
        os.environ["AWS_REQUEST_CHECKSUM_CALCULATION"] = "when_required"
        os.environ["AWS_RESPONSE_CHECKSUM_VALIDATION"] = "when_required"

        self.access_key = (access_key or os.getenv("NAMI_ACCESS_KEY", "")).strip()
        self.secret_key = (secret_key or os.getenv("NAMI_SECRET_KEY", "")).strip()
        self.bucket_name = (bucket_name or os.getenv("NAMI_BUCKET", "") or self.NAMI_CLOUD_BUCKET).strip()
        self.endpoint_url = (endpoint_url or self.NAMI_CLOUD_ENDPOINT).strip()

        # Validate configuration — surface *all* missing fields at once so
        # operators do not have to iterate through errors one by one.
        if not all([self.access_key, self.secret_key, self.bucket_name]):
            missing: list[str] = []
            if not self.access_key:
                missing.append("NAMI_ACCESS_KEY")
            if not self.secret_key:
                missing.append("NAMI_SECRET_KEY")
            if not self.bucket_name:
                missing.append("NAMI_BUCKET")
            raise ValueError(f"Missing NAMI Cloud configuration: {', '.join(missing)}")

        if not HAS_BOTO3:
            raise ImportError("boto3 is required for NAMI Cloud storage. Install it with: pip install boto3")

        try:
            self.client = boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
            )
            logger.info(f"NAMI Cloud initialized: bucket={self.bucket_name}, endpoint={self.endpoint_url}")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize NAMI Cloud S3 client: {e}")

    def hash_bytes(self, data: bytes) -> str:
        """
        Generate SHA256 hash of the data

        Args:
            data: Bytes data to hash

        Returns:
            str: Hexadecimal hash string
        """
        return hashlib.sha256(data).hexdigest()

    def generate_file_name_in_hash(self, filepath: str) -> str:
        """
        Generate hash-based filename from file content

        Args:
            filepath: Path to the file

        Returns:
            str: SHA256 hash of file content
        """
        with open(filepath, "rb") as f:
            return self.hash_bytes(f.read())

    # -------------------------------------------------------------------------
    # Upload / download
    # -------------------------------------------------------------------------

    def upload_parameters(self, parameters: bytes) -> str:
        """
        Upload bytes to NAMI Cloud using S3-compatible API.
        Returns the deterministic content hash used as key.

        Args:
            parameters: Bytes data to upload

        Returns:
            str: Content hash of uploaded data
        """
        content_hash = self.hash_bytes(parameters)
        logger.info(f"Uploading to NAMI Cloud: {content_hash}")

        try:
            with io.BytesIO(parameters) as data_io:
                response = self.client.put_object(
                    Bucket=self.bucket_name,
                    Key=content_hash,
                    Body=data_io,
                    ContentType="application/octet-stream",
                )

            logger.info(f"Successfully uploaded to NAMI bucket {self.bucket_name}")
            logger.debug(f"Upload response: {response}")
            return content_hash
        except Exception as e:
            logger.error(f"Upload failed to NAMI Cloud: {e}")
            raise

    def download_parameters(self, content_hash: str) -> bytes:
        """
        Download bytes by content hash from NAMI Cloud using S3-compatible API.

        Args:
            content_hash: Hash of the content to download

        Returns:
            bytes: Downloaded data

        Raises:
            FileNotFoundError: If the key doesn't exist
        """
        logger.info(f"Downloading from NAMI Cloud: {content_hash}")

        try:
            response = self.client.get_object(Bucket=self.bucket_name, Key=content_hash)
            data = response['Body'].read()

            logger.info(f"Successfully downloaded from NAMI bucket {self.bucket_name}")
            return data
        except Exception as e:
            if "NoSuchKey" in str(e):
                logger.warning(f"Key {content_hash} not found in NAMI Cloud bucket {self.bucket_name}")
                logger.info("This may be normal if the model hasn't been uploaded yet")
                raise FileNotFoundError(f"Model with hash {content_hash} not found in NAMI Cloud")
            else:
                logger.error(f"Failed to download from NAMI Cloud: {e}")
                raise

    def download_multiple_parameters(self, hashes: list[str]) -> list[bytes]:
        """
        Download multiple parameter sets from NAMI Cloud

        Args:
            hashes: List of content hashes to download

        Returns:
            list[bytes]: List of downloaded data
        """
        return [self.download_parameters(h) for h in hashes]

    def download_model_image(self, _hash: str, fileobj: typing.BinaryIO) -> None:
        """
        Download model image from NAMI Cloud and verify hash.

        Args:
            _hash: Hash of the model image
            fileobj: Binary file object to write to

        Raises:
            ValueError: If hash verification fails
        """
        logger.info(f"Downloading model image from NAMI Cloud: {_hash}")

        try:
            response = self.client.get_object(Bucket=self.bucket_name, Key=_hash)
            content = response['Body'].read()
            fileobj.write(content)

            # Verify the hash of the downloaded content directly
            sha256_hash = hashlib.sha256(content).hexdigest()
            if sha256_hash != _hash:
                raise ValueError(f"Model image SHA256 hash mismatch: {sha256_hash} != {_hash}")

            logger.info("Successfully downloaded and verified model image from NAMI Cloud")
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Failed to download model image: {e}")
            raise

    # -------------------------------------------------------------------------
    # Auxiliary helpers
    # -------------------------------------------------------------------------

    def download_url(self, key: str) -> str:
        """
        Generate download URL for a file in NAMI Cloud

        Args:
            key: Object key (usually the hash)

        Returns:
            str: Download URL
        """
        return f"{self.endpoint_url}/{self.bucket_name}/{key}"

    def download_bytes(self, key: str) -> bytes:
        """
        Download file content as bytes (alias for download_parameters)

        Args:
            key: Object key to download

        Returns:
            bytes: File content
        """
        return self.download_parameters(key)

    def download_fileobj(self, key: str, fileobj: typing.BinaryIO) -> None:
        """
        Download file directly to a file object

        Args:
            key: Object key to download
            fileobj: Binary file object to write to
        """
        try:
            response = self.client.get_object(Bucket=self.bucket_name, Key=key)
            fileobj.write(response['Body'].read())
            logger.success(f"Downloaded {key} to file object successfully")
        except Exception as e:
            logger.error(f"Failed to download fileobj from NAMI Cloud: key={key}, error={e}")
            raise

    def upload_file(self, file_path: str, _hash: str = None) -> str:
        """
        Upload file to NAMI Cloud

        Args:
            file_path: Local file path
            _hash: File hash value, used as object key (auto-generated if not provided)

        Returns:
            str: The hash key of uploaded file
        """
        if _hash is None:
            _hash = self.generate_file_name_in_hash(file_path)

        logger.info(f"Uploading file to NAMI Cloud: {file_path} -> {_hash}")

        try:
            config = TransferConfig(use_threads=True)
            with open(file_path, 'rb') as file:
                self.client.upload_fileobj(
                    file,
                    self.bucket_name,
                    _hash,
                    Callback=ProgressPercentage(file_path, os.path.getsize(file_path), "upload"),
                    Config=config
                )
            logger.success(f"{file_path} uploaded successfully to NAMI Cloud")
            return _hash
        except Exception as e:
            logger.error(f"Upload failed to NAMI Cloud: {e}")
            raise

    def upload_bytes(self, data: bytes) -> str:
        """
        Upload bytes data to NAMI Cloud (alias for upload_parameters)

        Args:
            data: Bytes data to upload

        Returns:
            str: Hash of the uploaded data
        """
        return self.upload_parameters(data)

    def download_file(self, _hash: str, directory_path: str) -> None:
        """
        Download file from NAMI Cloud to local directory

        Args:
            _hash: File hash value
            directory_path: Download directory path
        """
        os.makedirs(directory_path, exist_ok=True)
        file_path = _safe_download_path(directory_path, _hash)

        try:
            response = self.client.head_object(Bucket=self.bucket_name, Key=_hash)
            size = response['ContentLength']

            logger.info(f"Downloading file from NAMI Cloud: {_hash}")
            with open(file_path, 'wb') as file:
                self.client.download_fileobj(
                    self.bucket_name,
                    _hash,
                    file,
                    Callback=ProgressPercentage(file_path, size, "download")
                )
            logger.success(f"{file_path} downloaded successfully from NAMI Cloud")
        except Exception as e:
            if "NoSuchKey" in str(e) or "404" in str(e):
                logger.error(f"File not found in NAMI Cloud: {_hash}")
                raise FileNotFoundError(f"File with hash {_hash} not found in NAMI Cloud")
            else:
                logger.error(f"Download failed from NAMI Cloud: {e}")
                raise

    def download_multiple_files(self, _hashes: list[str], directory_path: str) -> None:
        """
        Download multiple files from NAMI Cloud

        Args:
            _hashes: List of file hashes to download
            directory_path: Directory to save downloaded files
        """
        logger.info(f"Downloading {len(_hashes)} files from NAMI Cloud")
        for _hash in _hashes:
            self.download_file(_hash, directory_path)

    def verify_file_hash(self, file_path: str, expected_hash: str) -> bool:
        """
        Verify if file hash matches expected hash

        Args:
            file_path: Path to the file
            expected_hash: Expected SHA256 hash

        Returns:
            bool: True if hash matches, False otherwise
        """
        with open(file_path, 'rb') as f:
            actual_hash = self.hash_bytes(f.read())

        if actual_hash != expected_hash:
            logger.error(f"Hash mismatch: {actual_hash} != {expected_hash}")
            return False

        logger.info(f"Hash verified successfully: {actual_hash}")
        return True

    def file_exists(self, key: str) -> bool:
        """
        Check if a file exists in NAMI Cloud

        Args:
            key: Object key to check

        Returns:
            bool: True if file exists, False otherwise
        """
        try:
            self.client.head_object(Bucket=self.bucket_name, Key=key)
            return True
        except Exception:
            return False
