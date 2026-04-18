"""
test_gnn.py - Local test for Graph Neural Network (FedGCN node classification).

Convenience wrapper that launches run_local_test.py with the default GNN config.
Override with --config to use a different YAML.

Usage:
    python test_gnn.py
    python test_gnn.py --num_rounds 5
    python test_gnn.py --config path/to/custom_gnn.yaml
"""

from __future__ import annotations

import os
import sys

# Environment setup
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

_script_dir = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_script_dir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from constants import REPO_ROOT

SCRIPT_DIR = _script_dir
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

DEFAULT_CONFIG = os.path.join(
    REPO_ROOT,
    "templates/graph_node_classification/fedgcn/configs/fedgcn.yaml",
)

if __name__ == "__main__":
    if "--config" not in sys.argv:
        sys.argv.extend(["--config", DEFAULT_CONFIG])

    from run_local_test import main
    main()
