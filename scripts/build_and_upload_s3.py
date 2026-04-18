#!/usr/bin/env python3
"""
build_and_upload_s3.py - Build and upload the FLocKit project to cloud storage.

Packages the entire FLocKit project root (not the caller's current working
directory) into a tar.gz, derives a deterministic content hash for the
filename, and uploads it to S3 or NAMI Cloud so the FLock client can pull
it down by hash. The script is the canonical "publish a model bundle"
entry point used by both operators and CI.

Key Functions:
    build_and_upload    - Main pipeline (compress → hash → upload).
    parse_arguments     - CLI parsing (``--storage``, ``--source-dir``).
    main                - Script entry point with banner + summary output.

Usage:
    python scripts/build_and_upload_s3.py --storage s3
    python scripts/build_and_upload_s3.py --storage nami --source-dir /path/to/repo
"""

from __future__ import annotations

import argparse
import os
import platform as _platform
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flockit_logger import get_logger, log_duration
from templates.utils.file_operations import compress_directory, get_file_size
from templates.utils.nami_cloud_manager import NAMICloudStorageManager
from templates.utils.s3_storage_manager import S3StorageManager, S3_MODEL_IMAGES_BUCKET

logger = get_logger(__name__)

REQUIRED_ROOT_ENTRIES = (
    "main.py",
    "templates",
    "bootstrap.py",
    "pyproject.toml",
)


@dataclass(frozen=True)
class UploadResult:
    """Outcome of a successful build-and-upload run.

    Returned by :func:`build_and_upload` so callers can render their own
    summary without having to re-stat the archive (which is removed by
    the cleanup step before this function returns).
    """

    hash_code: str
    archive_size: str
    storage_label: str

# -----------------------------------------------------------------------------
# Presentation helpers
# -----------------------------------------------------------------------------
#
# Banners and the final summary are written directly to stderr via ``print``
# so they render without the loguru ``timestamp | level | module:`` prefix.
# Every other progress line goes through the project logger so file sinks
# and log aggregators still capture it.

_BANNER_WIDTH = 79
_BRAND = "FLocKit · FLock.io"


def _render_title_banner(*, storage_label: str, source_dir: Path, bucket: str | None) -> None:
    """Print the start-up banner that frames the run with key context."""
    bar = "═" * _BANNER_WIDTH

    def _row(key: str, value: str) -> str:
        line = f"  {key:<10}{value}"
        if len(line) >= _BANNER_WIDTH:
            return line
        return line + " " * (_BANNER_WIDTH - len(line))

    title = "  FLocKit  ·  build & upload"
    runtime = f"{_platform.system()} {_platform.machine()}  ·  Python {_platform.python_version()}"
    rows = [
        _row("product:",  "FLock.io · FLocKit model bundler"),
        _row("storage:",  storage_label),
    ]
    if bucket:
        rows.append(_row("bucket:", bucket))
    rows.append(_row("source:", str(source_dir)))
    rows.append(_row("host:",    runtime))

    print(bar, file=sys.stderr)
    print(title.ljust(_BANNER_WIDTH), file=sys.stderr)
    for row in rows:
        print(row, file=sys.stderr)
    print(bar, file=sys.stderr, flush=True)


def _render_summary_banner(*, hash_code: str, archive_size: str, storage_label: str, total_seconds: float) -> None:
    """Print the success banner. The hash is the operator's deliverable so we
    print it on its own line, padded, to make copy-paste from the terminal
    trivial."""
    bar = "─" * _BANNER_WIDTH
    print("", file=sys.stderr)
    print(bar, file=sys.stderr)
    print(f"  ✓ Build & upload completed  ·  {storage_label}".ljust(_BANNER_WIDTH), file=sys.stderr)
    print(bar, file=sys.stderr)
    print(f"  hash:      {hash_code}".ljust(_BANNER_WIDTH), file=sys.stderr)
    print(f"  archive:   {archive_size}".ljust(_BANNER_WIDTH), file=sys.stderr)
    print(f"  duration:  {total_seconds:.2f}s".ljust(_BANNER_WIDTH), file=sys.stderr)
    print(bar, file=sys.stderr)
    print(f"  Pass --hash {hash_code} to the FLock client to pull this bundle.".ljust(_BANNER_WIDTH), file=sys.stderr)
    print(bar, file=sys.stderr, flush=True)


def _render_failure_banner(*, error: str, total_seconds: float | None) -> None:
    """Print the failure banner mirroring the success layout for consistency."""
    bar = "─" * _BANNER_WIDTH
    print("", file=sys.stderr)
    print(bar, file=sys.stderr)
    print(f"  ✗ Build & upload failed  ·  {_BRAND}".ljust(_BANNER_WIDTH), file=sys.stderr)
    print(bar, file=sys.stderr)
    # Truncate long error messages to keep the banner readable; the full
    # exception (with traceback) is already on the loguru ERROR sink above.
    short_error = error if len(error) <= _BANNER_WIDTH - 12 else error[: _BANNER_WIDTH - 15] + "..."
    print(f"  error:     {short_error}".ljust(_BANNER_WIDTH), file=sys.stderr)
    if total_seconds is not None:
        print(f"  duration:  {total_seconds:.2f}s".ljust(_BANNER_WIDTH), file=sys.stderr)
    print(bar, file=sys.stderr, flush=True)


# -----------------------------------------------------------------------------
# Project-root resolution and archive validation
# -----------------------------------------------------------------------------

def _resolve_project_root(source_dir: Optional[str] = None) -> Path:
    """
    Resolve and validate the FLocKit project root to package.

    Args:
        source_dir: Optional override path. Defaults to this script's repo root.

    Returns:
        Validated project root path.
    """
    project_root = Path(source_dir).expanduser().resolve() if source_dir else PROJECT_ROOT

    missing = [name for name in REQUIRED_ROOT_ENTRIES if not (project_root / name).exists()]
    if missing:
        raise ValueError(
            f"Invalid FLocKit project root: {project_root}. Missing required entries: {missing}"
        )
    return project_root


def _validate_archive_layout(archive_path: Path) -> None:
    """
    Ensure the archive contains the project contents at the archive root.

    Raises:
        ValueError: If required files are missing or the archive is wrapped
            under an extra top-level directory.
    """
    with tarfile.open(archive_path, "r:gz") as tar_ref:
        raw_names = tar_ref.getnames()

    normalized_names = []
    for name in raw_names:
        normalized = str(Path(name))
        if normalized == ".":
            continue
        normalized_names.append(normalized)

    missing = [
        name
        for name in REQUIRED_ROOT_ENTRIES
        if name not in normalized_names
        and not any(member.startswith(f"{name}/") for member in normalized_names)
    ]
    if missing:
        raise ValueError(
            f"Archive validation failed for {archive_path}: missing root entries {missing}"
        )

    wrapped_prefixes = {"FLocKit/", f"{PROJECT_ROOT.name}/"}
    if any(
        any(name.startswith(prefix) for prefix in wrapped_prefixes)
        for name in normalized_names
    ):
        raise ValueError(
            "Archive validation failed: project files are wrapped under an extra "
            "top-level directory. Expected archive root to start at main.py/templates/..."
        )


# -----------------------------------------------------------------------------
# Pipeline
# -----------------------------------------------------------------------------

def build_and_upload(
    storage_type: str = "s3",
    source_dir: Optional[str] = None,
) -> UploadResult:
    """
    Build and upload the FLocKit project root to cloud storage.

    Pipeline:
        1. Compress the project root into a tar.gz (no parent wrap).
        2. Validate archive layout (defence against future packaging regressions).
        3. Hash the archive for a deterministic, content-addressed filename.
        4. Upload to the requested backend (``s3`` or ``nami``).

    Args:
        storage_type: ``"s3"`` (default) or ``"nami"``.
        source_dir: Optional override for the FLocKit project root. Defaults
            to the repository root containing this script.

    Returns:
        :class:`UploadResult` with ``hash_code`` (deterministic filename to
        pass to the FLock client), ``archive_size`` (human-readable), and
        ``storage_label`` (``"S3"`` or ``"NAMI Cloud"``).

    Raises:
        ValueError: Invalid project root or archive layout.
        Exception: Any failure during compression / hashing / upload is
            re-raised after being logged.
    """
    project_root = _resolve_project_root(source_dir)

    # Backend selection. The label drives both the start banner and the
    # final summary, so it stays consistent across the whole run.
    if storage_type.lower() == "nami":
        storage_manager = NAMICloudStorageManager()
        storage_label = "NAMI Cloud"
        bucket: str | None = None
    else:
        bucket = S3_MODEL_IMAGES_BUCKET
        storage_manager = S3StorageManager(images_bucket_name=bucket)
        storage_label = "S3"

    _render_title_banner(
        storage_label=storage_label,
        source_dir=project_root,
        bucket=bucket,
    )

    temp_file_path: Optional[str] = None
    target_file_path: Optional[str] = None

    try:
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            temp_file_path = temp_file.name

        # Stage 1 — compress.
        logger.info("[1/3] Compressing project")
        logger.info("      · source: {}", project_root)
        with log_duration(logger, "      · compress"):
            compress_directory(
                temp_file_path,
                target_directory=str(project_root),
                include_root_dir=False,
            )
            _validate_archive_layout(Path(temp_file_path))

        archive_size = get_file_size(temp_file_path)
        logger.info("      · archive size: {}", archive_size)

        # Stage 2 — hash & rename.
        logger.info("[2/3] Hashing archive")
        with log_duration(logger, "      · hash"):
            upload_file_name = storage_manager.generate_file_name_in_hash(temp_file_path)

        target_file_path = os.path.join(os.path.dirname(temp_file_path), upload_file_name)
        if os.path.exists(target_file_path):
            os.remove(target_file_path)
        os.rename(temp_file_path, target_file_path)
        logger.info("      · file: {}", upload_file_name)

        # Stage 3 — upload.
        logger.info("[3/3] Uploading to {}", storage_label)
        if bucket:
            logger.info("      · bucket: {}", bucket)
        with log_duration(logger, "      · upload"):
            storage_manager.upload_file(target_file_path, upload_file_name)

        return UploadResult(
            hash_code=upload_file_name,
            archive_size=archive_size,
            storage_label=storage_label,
        )

    except Exception as exc:
        # ``log_duration`` already emits a traceback for failures inside
        # its block, but project-root validation, the archive layout
        # check, and the temp→hash rename all run outside any
        # ``log_duration`` scope. Always emit the traceback at ERROR
        # so the file sink captures the full context regardless of
        # which step blew up; the failure banner in ``main`` adds the
        # operator-friendly one-line summary.
        logger.opt(exception=True).error(
            "Build and upload failed | {}: {}", type(exc).__name__, exc,
        )
        raise

    finally:
        _cleanup_files(temp_file_path, target_file_path)


def _cleanup_files(temp_file_path: Optional[str], target_file_path: Optional[str]) -> None:
    """Remove temporary files created during the build process."""
    files_to_remove = []

    if temp_file_path and os.path.exists(temp_file_path):
        files_to_remove.append(temp_file_path)

    if (
        target_file_path
        and os.path.exists(target_file_path)
        and temp_file_path != target_file_path
    ):
        files_to_remove.append(target_file_path)

    for file_path in files_to_remove:
        try:
            os.remove(file_path)
        except OSError as exc:
            logger.warning("Failed to clean up {}: {}", file_path, exc)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        prog="flockit-build-upload",
        description=(
            "FLocKit (FLock.io) — build and upload a model bundle to cloud "
            "storage (S3 or NAMI Cloud)."
        ),
        epilog="FLocKit · FLock.io  ·  https://flock.io",
    )
    parser.add_argument(
        "--storage",
        type=str,
        choices=["s3", "nami"],
        default="s3",
        help="Storage backend to upload to (default: s3)",
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default=None,
        help=(
            "Optional path to the FLocKit project root. Defaults to the "
            "repository root containing this script."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Script entry point: parse args, run the pipeline, print the summary."""
    args = parse_arguments()

    started_at = time.perf_counter()
    try:
        result = build_and_upload(
            storage_type=args.storage,
            source_dir=args.source_dir,
        )
    except KeyboardInterrupt:
        elapsed = time.perf_counter() - started_at
        _render_failure_banner(error="interrupted by user (SIGINT)", total_seconds=elapsed)
        sys.exit(130)
    except Exception as exc:
        elapsed = time.perf_counter() - started_at
        _render_failure_banner(error=f"{type(exc).__name__}: {exc}", total_seconds=elapsed)
        sys.exit(1)

    elapsed = time.perf_counter() - started_at
    logger.success(
        "Bundle ready | hash={} | size={} | duration={:.2f}s",
        result.hash_code,
        result.archive_size,
        elapsed,
    )
    _render_summary_banner(
        hash_code=result.hash_code,
        archive_size=result.archive_size,
        storage_label=result.storage_label,
        total_seconds=elapsed,
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
