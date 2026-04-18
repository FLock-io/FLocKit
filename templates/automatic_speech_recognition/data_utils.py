"""
data_utils.py - Dataset and collation utilities for the ASR template.

Wraps a HuggingFace audio dataset as a PyTorch ``Dataset`` for Whisper
fine-tuning, including audio resampling, optional truncation, special-token
prefix handling, and label padding that preserves the trailing EOS token
(critical for Whisper since pad_token_id == eos_token_id).

Key Classes:
    HFWhisperASRDataset         - Map-style PyTorch dataset for Whisper ASR.

Key Functions:
    collate_fn                  - Batch collation with padding for Whisper inputs.
    _clean_whisper_format_text  - Strip ``<|...|>`` control tokens from raw text.
"""

from __future__ import annotations

import re
from typing import Any

import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

from flockit_logger import get_logger

logger = get_logger(__name__)


_WHISPER_SPECIAL_RE = re.compile(r"<\|[^|]*\|>")


def _clean_whisper_format_text(text: str) -> str:
    """
    Some datasets store "whisper-format" transcripts, e.g.:
      <|startoftranscript|><|ms|><|transcribe|><|0.54|> actual words...

    For finetuning/eval tables we want plain text only.
    """
    t = str(text)
    if "<|" in t and "|>" in t:
        t = _WHISPER_SPECIAL_RE.sub("", t)
    return t.strip()


class HFWhisperASRDataset(Dataset):
    """Minimal HuggingFace ASR dataset wrapper for Whisper.

    Expects examples to have:
    - ex[audio_column] as dict with {"path": str} or {"array": np.ndarray, "sampling_rate": int}
      or a raw file path string
    - ex[text_column] as transcript string
    """

    def __init__(
        self,
        hf_ds,
        processor,
        *,
        audio_column: str = "audio",
        text_column: str = "text",
        sampling_rate: int = 16000,
        max_audio_len_seconds: float | None = None,
        language: str | None = None,
        task: str | None = None,
    ):
        self.ds = hf_ds
        self.processor = processor
        self.audio_column = audio_column
        self._logged_first_example = False
        self.text_column = text_column
        self.sampling_rate = int(sampling_rate)
        self.max_audio_len_seconds = max_audio_len_seconds

        # If language/task is provided, we can fetch the prefix tokens once.
        # This ensures that during training, the target labels START with the correct
        # language/task tokens, so the model learns to associate the audio with that language context.
        self.prefix_ids = []
        if language and task:
            # get_decoder_prompt_ids usually returns list of tuples or list of ints depending on version
            # We want the flat list of token IDs to prepend.
            forced = None
            # Try with no_timestamps=True first, then fallback without it
            try:
                forced = self.processor.get_decoder_prompt_ids(
                    language=str(language), task=str(task), no_timestamps=True
                )
            except TypeError:
                # no_timestamps parameter not supported in this transformers version
                try:
                    forced = self.processor.get_decoder_prompt_ids(
                        language=str(language), task=str(task)
                    )
                    logger.warning(
                        f"get_decoder_prompt_ids(no_timestamps=True) not supported; "
                        f"using get_decoder_prompt_ids(language={language}, task={task}) without no_timestamps"
                    )
                except Exception as e:
                    logger.exception(
                        f"Failed to get decoder prompt ids for dataset prefix (language={language}, task={task}); "
                        f"continuing without prefix_ids. Error={e}"
                    )
            except Exception as e:
                logger.exception(
                    f"Failed to get decoder prompt ids for dataset prefix (language={language}, task={task}); "
                    f"continuing without prefix_ids. Error={e}"
                )

            if forced is not None:
                # forced is often [(idx, token_id), ...] or just token_ids
                if isinstance(forced, list) and len(forced) > 0 and isinstance(forced[0], tuple):
                    self.prefix_ids = [token_id for idx, token_id in forced]
                elif isinstance(forced, list):
                    self.prefix_ids = forced

                if self.prefix_ids:
                    try:
                        prefix_tokens = self.processor.tokenizer.convert_ids_to_tokens(self.prefix_ids)
                        logger.info(
                            f"HFWhisperASRDataset: prefix_ids={self.prefix_ids} "
                            f"prefix_tokens={prefix_tokens} language={language} task={task}"
                        )
                    except Exception:
                        logger.info(f"HFWhisperASRDataset: prefix_ids={self.prefix_ids} language={language} task={task}")

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ex = self.ds[int(idx)]
        audio = ex[self.audio_column]
        waveform = None
        sr = None

        if isinstance(audio, dict):
            path = audio.get("path")
            if path:
                waveform, sr = self._load_audio_path(path)
            elif "array" in audio:
                waveform = torch.tensor(audio["array"]).float().unsqueeze(0)
                sr = int(audio.get("sampling_rate") or self.sampling_rate)
        elif isinstance(audio, str):
            waveform, sr = self._load_audio_path(audio)

        if waveform is None or sr is None:
            raise ValueError(f"Unsupported audio format for item keys={list(ex.keys())}")
        if sr != self.sampling_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sampling_rate)
            sr = self.sampling_rate

        if self.max_audio_len_seconds is not None:
            max_len = int(float(self.max_audio_len_seconds) * sr)
            if waveform.shape[-1] > max_len:
                waveform = waveform[..., :max_len]

        raw_text = str(ex.get(self.text_column, ""))
        text = _clean_whisper_format_text(raw_text)

        feats = self.processor.feature_extractor(
            waveform.squeeze(0).numpy(),
            sampling_rate=sr,
            return_tensors="pt",
        ).input_features.squeeze(0)

        label_ids = self.processor.tokenizer(text).input_ids

        # Whisper tokenizer may prepend special tokens like <|startoftranscript|><|ms|><|transcribe|>...
        # Ensure the labels have exactly the expected prefix, no duplicates.
        start_of_transcript = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")

        if self.prefix_ids:
            # Build the full expected prefix: [startoftranscript] + [ms, transcribe, notimestamps]
            full_prefix = [int(start_of_transcript)] + self.prefix_ids if start_of_transcript is not None else self.prefix_ids

            if len(label_ids) >= len(full_prefix) and label_ids[:len(full_prefix)] == full_prefix:
                pass
            else:
                # Strip any existing special tokens at the beginning.
                # Whisper uses token IDs >= 50257 for special tokens (e.g.
                # <|startoftranscript|>, language tags, task tokens, timestamps).
                # 50257 is the first special token ID in the Whisper vocabulary.
                while len(label_ids) > 0 and label_ids[0] >= 50257:
                    label_ids = label_ids[1:]
                label_ids = full_prefix + label_ids
        else:
            # No custom prefix - ensure startoftranscript is present
            if len(label_ids) == 0 or (start_of_transcript is not None and int(label_ids[0]) != int(start_of_transcript)):
                if start_of_transcript is not None:
                    label_ids = [int(start_of_transcript)] + label_ids

        if len(label_ids) == 0:
            # Fallback: use startoftranscript + eos as minimal valid sequence
            eos = self.processor.tokenizer.eos_token_id
            if start_of_transcript is not None and eos is not None:
                label_ids = [int(start_of_transcript), int(eos)]
            elif eos is not None:
                label_ids = [int(eos)]
            else:
                label_ids = [0]

        labels = torch.tensor(label_ids, dtype=torch.long)

        # Debug log the first example to verify label structure
        if not self._logged_first_example:
            self._logged_first_example = True
            try:
                first_tokens = label_ids[:10] if len(label_ids) > 10 else label_ids
                token_strs = self.processor.tokenizer.convert_ids_to_tokens(first_tokens)
                logger.info(
                    f"HFWhisperASRDataset first example labels: "
                    f"ids={first_tokens} tokens={token_strs} "
                    f"text_preview='{text[:50]}...'"
                )
            except Exception as e:
                logger.warning(f"Failed to log first example labels: {e}")

        return {
            "input_features": feats,
            "labels": labels,
            "text": text,
        }

    def _load_audio_path(self, path: str):
        try:
            data, sr = sf.read(path)
            if data.ndim > 1:
                data = data.mean(axis=1)
            return torch.tensor(data).float().unsqueeze(0), int(sr)
        except Exception:
            waveform, sr = torchaudio.load(path)
            return waveform, int(sr)


def collate_fn(batch: list[dict[str, Any]], processor):
    input_features = [{"input_features": item["input_features"]} for item in batch]
    feats = processor.feature_extractor.pad(input_features, return_tensors="pt")

    label_features = [{"input_ids": item["labels"]} for item in batch]
    # Calculate lengths BEFORE padding to avoid masking the valid EOS token
    # (since pad_token_id == eos_token_id for Whisper)
    label_lens = [len(item["labels"]) for item in batch]

    labels_batch = processor.tokenizer.pad(label_features, return_tensors="pt")
    decoder_attention_mask = labels_batch.get("attention_mask", None)
    labels = labels_batch["input_ids"]

    # Replace padding with -100 to ignore in loss.
    # CRITICAL: Do NOT use labels.masked_fill(labels == pad_token_id, -100)
    # because it would mask the valid EOS token at the end of each sequence.
    for i, length in enumerate(label_lens):
        # Mask only the padded positions (from length onwards)
        if length < labels.shape[1]:
            labels[i, length:] = -100

    out = {
        "input_features": feats["input_features"],
        "labels": labels,
        # Keep the plain (cleaned) ground-truth text for evaluation/inference tables.
        "texts": [str(item.get("text", "")) for item in batch],
    }
    # Some processors/feature extractors may provide an attention_mask for padded features.
    if "attention_mask" in feats:
        out["attention_mask"] = feats["attention_mask"]
    if decoder_attention_mask is not None:
        out["decoder_attention_mask"] = decoder_attention_mask
    return out
