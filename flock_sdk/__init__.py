"""
flock_sdk - FLock federated learning SDK.

This package provides the core abstractions for building federated learning
models that are compatible with the FLock protocol:

    FlockModel  - Abstract base class that every FL model must implement.
    FlockSDK    - Flask-based HTTP server that exposes a FlockModel over REST.

Used by the FLocKit runtime (FLock.io) — ``main.py`` constructs a
template-specific ``FlockModel`` and serves it through ``FlockSDK``.
The SDK is also importable standalone for embedding in other tools.

Usage:
    from flock_sdk import FlockModel, FlockSDK
"""

from .flock_model import FlockModel
from .flock_sdk import FlockSDK

__all__ = ["FlockModel", "FlockSDK"]
