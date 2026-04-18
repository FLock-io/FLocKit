"""
templates.automatic_speech_recognition - Federated ASR template using Whisper.

This package implements federated fine-tuning for OpenAI Whisper-small
with support for full fine-tuning and LoRA-based parameter-efficient
fine-tuning.  Aggregation uses plain FedAvg on model weights.

Key Features:
    - HuggingFace and local dataset loading
    - Whisper-small seq2seq supervised fine-tuning
    - WER / CER metrics for evaluation
    - Optional LoRA via PEFT
"""
