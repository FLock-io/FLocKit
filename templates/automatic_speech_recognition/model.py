"""
model.py - ASR model wrapper for Whisper-based speech recognition.

Thin ``nn.Module`` wrapper around HuggingFace ``WhisperForConditionalGeneration``
so the rest of the ASR template can treat the model as a regular PyTorch
module while still exposing the underlying HF model via ``.model`` for
LoRA injection and ``.generate()`` calls.

Key Classes:
    ASRWhisperModel - Wrapper around ``WhisperForConditionalGeneration``.
"""
import torch.nn as nn
from transformers import WhisperForConditionalGeneration


class ASRWhisperModel(nn.Module):
    """Thin wrapper around HuggingFace WhisperForConditionalGeneration."""

    def __init__(self, model_name: str):
        super().__init__()
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name)

    def forward(self, input_features, labels=None):
        return self.model(input_features=input_features, labels=labels)


