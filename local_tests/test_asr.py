"""
test_asr.py - Local test for Automatic Speech Recognition (Whisper fine-tuning).

Convenience wrapper that launches run_local_test.py with the default ASR config.
Override with --config to use a different YAML.

Usage:
    python test_asr.py
    python test_asr.py --num_rounds 5
    python test_asr.py --config path/to/custom_asr.yaml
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
    "templates/automatic_speech_recognition/configs/asr_whisper_small_sarawakmalay_fedavg.yaml",
)

if __name__ == "__main__":
    # Inject default --config if not provided by user
    if "--config" not in sys.argv:
        sys.argv.extend(["--config", DEFAULT_CONFIG])

    from run_local_test import main
    main()
