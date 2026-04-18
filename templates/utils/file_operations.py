"""
file_operations.py - File compression and extraction utilities.

Provides platform-aware compression and extraction for common archive
formats (zip, tar, tar.gz, rar). Used by the build-and-upload pipeline and
by templates that need to package or unpack model artefacts. ``pigz`` is
preferred when available for faster compression; the implementation falls
back to the Python standard library ``tarfile`` so the function works on
hosts without external tooling. Archive members are validated against
path-traversal before being extracted.

Key Functions:
    detect_platform     - Return the current OS identifier.
    check_pigz_installed - Check whether ``pigz`` is on PATH.
    compress_directory  - Compress a directory into a tar.gz archive.
    extract_file        - Detect archive type by MIME and extract safely.
    get_file_size       - Format a file size as a human-readable string.

Dependencies:
    tqdm        - Progress bar for extraction.
    rarfile     - Optional, enables ``.rar`` extraction.
"""

from __future__ import annotations

import mimetypes
import os
import platform
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

try:
    import rarfile
except ImportError:
    rarfile = None
    # Logged after logger is available (below)

from flockit_logger import get_logger
from tqdm import tqdm

logger = get_logger(__name__)

if rarfile is None:
    logger.debug("Optional 'rarfile' package not installed; .rar extraction will not be available")


# -----------------------------------------------------------------------------
# Platform detection and pigz helpers
# -----------------------------------------------------------------------------

def detect_platform():
    """
    Detect the current operating system platform.

    Returns:
        str: Platform identifier ('linux', 'macos', 'windows', 'unknown')
    """
    system = platform.system().lower()
    if system == 'linux':
        return 'linux'
    elif system == 'darwin':
        return 'macos'
    elif system == 'windows':
        return 'windows'
    else:
        return 'unknown'

def check_pigz_installed():
    """
    Check if pigz is already installed on the system.

    Returns:
        bool: True if installed, False if not installed
    """
    pigz_path = shutil.which("pigz")
    if pigz_path:
        logger.debug(f"pigz found at: {pigz_path}")
        return True
    logger.debug("pigz is not installed")
    return False

def install_pigz():
    """
    Backward-compatible stub. Runtime package installation is intentionally
    disabled for security and operational predictability.
    """
    raise RuntimeError(
        "Automatic pigz installation is disabled. "
        "Please install pigz via your OS package manager before running compression."
    )

def ensure_pigz_available():
    """
    Ensure pigz is available in the current runtime environment.
    """
    if not check_pigz_installed():
        raise RuntimeError(
            "pigz is not installed in this environment. "
            "Automatic installation is disabled; install pigz manually."
        )
    logger.debug("pigz is available")


# -----------------------------------------------------------------------------
# Compression
# -----------------------------------------------------------------------------

def compress_directory(output_file_path: str, target_directory=".", include_root_dir: bool = True):
    """
    Compress directory using pigz for efficient compression.

    Args:
        output_file_path: Output file path for compressed archive
        target_directory: Directory to compress, defaults to current directory
        include_root_dir: When True, archive contains the target directory name as
            the top-level entry. When False, archive contains the target
            directory contents directly at the archive root.
    """
    output_abs_path = os.path.abspath(output_file_path)
    target_abs_path = os.path.abspath(target_directory)
    target_parent = os.path.dirname(target_abs_path)
    target_name = os.path.basename(target_abs_path)

    if not os.path.isdir(target_abs_path):
        raise FileNotFoundError(f"Target directory does not exist: {target_abs_path}")

    os.makedirs(os.path.dirname(output_abs_path) or ".", exist_ok=True)
    pigz_available = check_pigz_installed() and detect_platform() != "windows"

    if pigz_available:
        try:
            logger.info(f"Compressing directory '{target_abs_path}' with pigz...")
            if include_root_dir:
                subprocess.run(
                    [
                        "tar",
                        "-C",
                        target_parent,
                        "--use-compress-program=pigz",
                        "-cf",
                        output_abs_path,
                        target_name,
                    ],
                    check=True,
                )
            else:
                subprocess.run(
                    [
                        "tar",
                        "-C",
                        target_abs_path,
                        "--use-compress-program=pigz",
                        "-cf",
                        output_abs_path,
                        ".",
                    ],
                    check=True,
                )
            logger.success(f"Directory compressed successfully to {output_abs_path}")
            return
        except subprocess.CalledProcessError as exc:
            logger.warning(f"Compression with pigz failed; falling back to tarfile gzip. Error: {exc}")
    else:
        logger.info("pigz not available; using standard tarfile gzip compression.")

    # Fallback to Python tarfile compression (safe, shell-free).
    try:
        with tarfile.open(output_abs_path, "w:gz") as tar_ref:
            if include_root_dir:
                tar_ref.add(target_abs_path, arcname=target_name)
            else:
                for child in sorted(Path(target_abs_path).iterdir(), key=lambda p: p.name):
                    tar_ref.add(str(child), arcname=child.name)
        logger.success("Directory compressed successfully with standard tar")
    except Exception as tar_error:
        logger.error(f"Standard tar compression failed: {tar_error}")
        raise


# -----------------------------------------------------------------------------
# Extraction
# -----------------------------------------------------------------------------

def get_member_size(members) -> int:
    """Sum the uncompressed sizes of archive *members*."""
    total = 0
    for member in members:
        if hasattr(member, "size"):
            total += int(member.size)
        elif hasattr(member, "file_size"):
            total += int(member.file_size)
    return total

def extract_with_progress(archive, members, extract_to: str, total_size: int, progress_prefix: str = "Extracting") -> None:
    """Extract *members* from *archive* with a byte-level tqdm progress bar."""
    with tqdm(total=total_size, desc=progress_prefix, unit='B', unit_scale=True, unit_divisor=1024) as pbar:
        for member in members:
            _safe_extract_member(archive, member, extract_to)
            if hasattr(member, "size"):
                pbar.update(int(member.size))
            elif hasattr(member, "file_size"):
                pbar.update(int(member.file_size))

def extract_with_progress_in_files(archive, members, extract_to: str, progress_prefix: str = "Extracting") -> None:
    """Extract *members* from *archive* with a file-count tqdm progress bar."""
    total_files = len(members)
    with tqdm(total=total_files, desc=progress_prefix, unit='file') as pbar:
        for member in members:
            _safe_extract_member(archive, member, extract_to)
            pbar.update(1)


def _member_name(member) -> str:
    if hasattr(member, "name"):
        return str(member.name)
    if hasattr(member, "filename"):
        return str(member.filename)
    return str(member)


def _is_safe_member_path(base_dir: str, member_name: str) -> bool:
    base_abs = os.path.abspath(base_dir)
    target_abs = os.path.abspath(os.path.join(base_abs, member_name))
    return target_abs == base_abs or target_abs.startswith(base_abs + os.sep)


def _safe_extract_member(archive, member, extract_to: str) -> None:
    """Extract a single member after verifying its path stays inside *extract_to*."""
    member_name = _member_name(member)
    if not _is_safe_member_path(extract_to, member_name):
        raise RuntimeError(f"Unsafe archive member path detected: {member_name}")
    if isinstance(member, tarfile.TarInfo) and (member.issym() or member.islnk()):
        link_target = str(member.linkname or "")
        if not _is_safe_member_path(extract_to, link_target):
            raise RuntimeError(
                f"Unsafe tar link target detected: member={member_name}, target={link_target}"
            )
    archive.extract(member, path=extract_to)

def extract_file(file_path: str, extract_to: str, final_directory_path: str) -> None:
    """Detect archive type by MIME and extract to *extract_to*, skipping if *final_directory_path* exists."""
    extract_to_abs = os.path.abspath(extract_to)
    final_directory_abs_path = os.path.join(extract_to, final_directory_path)

    if os.path.exists(final_directory_abs_path):
        logger.warning(f"Target directory in absolute path '{final_directory_abs_path}' already exists. Skipping extraction.")
        return

    mime_type, _ = mimetypes.guess_type(file_path)

    if mime_type in ['application/x-tar', 'application/gzip', 'application/x-gzip']:
        with tarfile.open(file_path, 'r:*') as tar_ref:
            members = tar_ref.getmembers()
            total_size = get_member_size(members)
            extract_with_progress(tar_ref, members, extract_to, total_size, "Extracting TAR/GZ")
    elif mime_type in ['application/zip']:
        with zipfile.ZipFile(file_path, 'r') as zip_ref:
            members = zip_ref.infolist()
            total_size = get_member_size(members)
            extract_with_progress(zip_ref, members, extract_to, total_size, "Extracting ZIP")
    elif mime_type in ['application/x-rar'] and rarfile:
        with rarfile.RarFile(file_path) as rar_ref:
            members = rar_ref.infolist()
            total_size = get_member_size(members)
            extract_with_progress(rar_ref, members, extract_to, total_size, "Extracting RAR")
    else:
        logger.warning(
            f"Unsupported or unrecognised MIME type '{mime_type}' - "
            f"falling back to tar extraction (install 'rarfile' for RAR support)"
        )
        try:
            with tarfile.open(file_path, 'r:*') as tar_ref:
                members = tar_ref.getmembers()
                total_size = get_member_size(members)
                extract_with_progress(tar_ref, members, extract_to, total_size, "Extracting TAR/GZ")
        except tarfile.ReadError as exc:
            raise ValueError(
                f"Unsupported archive format for file '{file_path}'. "
                "Only tar/tar.gz/zip/(rar with rarfile installed) are supported."
            ) from exc

    logger.info(f"Extracted {file_path} to absolute path: {extract_to_abs}")


# -----------------------------------------------------------------------------
# Size helpers
# -----------------------------------------------------------------------------

def get_file_size(file_path):
    """Calculate the file size and return it in a human-readable format."""
    file_size_bytes = os.path.getsize(file_path)

    file_size_kb = file_size_bytes / 1024

    if file_size_kb < 1024:
        return f"{file_size_kb:.2f} KB"
    elif file_size_kb < 1024 * 1024:
        return f"{file_size_kb / 1024:.2f} MB"
    else:
        return f"{file_size_kb / (1024 * 1024):.2f} GB"
