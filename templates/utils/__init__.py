"""
templates.utils - Shared utilities for FLocKit templates.

This package provides task-agnostic infrastructure used by multiple templates:

    aggregation         - Federated averaging (FedAvg) for PyTorch and NumPy state dicts.
    serialization       - Serialise / deserialise PyTorch state dicts to / from bytes.
    optimizer_factory   - Create standard PyTorch optimizers from config strings.
    device              - Hardware detection, device mapping, and DDP configuration.
    client_splits       - Helpers for per-client dataset splitting.
    file_operations     - File compression and extraction utilities.
    output_manager      - Centralized output path management.
    s3_storage_manager  - AWS S3 upload / download.
    nami_cloud_manager  - NAMI Cloud (S3-compatible) upload / download.
"""
