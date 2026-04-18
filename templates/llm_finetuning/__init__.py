"""
templates.llm_finetuning - Federated LLM fine-tuning template.

Federated fine-tuning for large language models using LoRA / QLoRA with
support for both PyTorch (CUDA / CPU) and MLX (Apple Silicon) backends.

Sub-packages:
    data_utils      - Dataset loading, normalisation, and tokenisation.
    prompters       - Prompt-format builders (basic / chat / template).
    models          - Model architecture stubs (PyTorch loaded via HF).
    mlx_utils       - MLX-specific model and LoRA utilities (Apple Silicon).
"""
