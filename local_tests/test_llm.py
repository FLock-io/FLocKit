"""
test_llm.py - Local test for LLM fine-tuning (QLoRA / LoRA).

Convenience wrapper that launches run_local_test.py with the default LLM config.
Override with --config to use a different YAML.

Usage:
    python test_llm.py
    python test_llm.py --num_rounds 5
    python test_llm.py --config path/to/custom_llm.yaml

Available configs:
    - llama7b_finetune_mlx.yaml              (TinyLlama 1.1B, MLX / Apple Silicon)
    - qwen2_7B_finetune.yaml                   (Qwen2-7B, QLoRA, ChatML)
    - qwen2_5_7B_finetune.yaml               (Qwen2.5-7B-Instruct, Aya ZSM)
    - qwen2_5_7B_instruct_aya_zsm.yaml       (Qwen2.5-7B-Instruct, Aya ZSM Malay)
    - qwen2_5_72B_finetune.yaml              (Qwen2.5-72B-Instruct)
    - llama3_8B_instruct_malay_dialect_sarawak.yaml  (LLaMA-3 8B, Sarawak Malay)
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
    "templates/llm_finetuning/configs/llama3_8B_instruct_malay_dialect_sarawak.yaml",
)

if __name__ == "__main__":
    if "--config" not in sys.argv:
        sys.argv.extend(["--config", DEFAULT_CONFIG])

    from run_local_test import main
    main()
