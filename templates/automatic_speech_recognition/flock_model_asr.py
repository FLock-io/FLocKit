"""
flock_model_asr.py - FLockModel implementation for automatic speech recognition.

This module adapts the ``FlockModel`` interface for federated fine-tuning of
OpenAI Whisper-small ASR models. It transparently supports full and LoRA
parameter-efficient fine-tuning, both HuggingFace Hub and local JSON/JSONL
dataset sources, and runs on either the PyTorch or native Apple-Silicon MLX
backend. Aggregation uses plain FedAvg via the shared utilities.

Public API:
    FLockModelASR                 - Federated Whisper ASR model (FlockModel API).
    resolve_asr_client_split_path - Resolve a per-client dataset split path.

Dependencies:
    torch, transformers, datasets - Core training / inference stack.
    peft (optional)               - Required only when LoRA fine-tuning is enabled.
    flockit_logger                - Centralised project logging.
    templates.utils               - Shared serialisation, aggregation, device helpers.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader
from transformers import WhisperProcessor
from tqdm.auto import tqdm

from flock_sdk import FlockModel
from flockit_logger import get_logger, log_duration
from ..utils.aggregation import fedavg_aggregate_numpy, fedavg_aggregate_torch
from ..utils.device import resolve_torch_device, should_enable_mlx_runtime
from ..utils.serialization import (
    deserialize_numpy_state,
    deserialize_torch_state,
    serialize_numpy_state,
    serialize_torch_state,
)

from .asr_helpers import (
    EpochProgress,
    _auto_pick_audio_column,
    _auto_pick_text_column,
    _ensure_train_test_splits,
    _load_sarawakmalay_whisper_format_via_zip,
    _read_indices_file,
    _resolve_local_json_paths,
)
from .data_utils import HFWhisperASRDataset, collate_fn
from . import mlx_backend as mlx_backend_utils
from .model import ASRWhisperModel
from templates.utils.client_splits import get_client_id, resolve_client_split_path

logger = get_logger(__name__)

_WHISPER_SPECIAL_RE = re.compile(r"<\|[^|]*\|>")


def resolve_asr_client_split_path(
    dataset_path: str,
    *,
    client_id: int | None = None,
    client_id_env: str = "",
) -> str:
    cid = get_client_id(explicit=client_id, env_name=client_id_env)
    return resolve_client_split_path(dataset_path, client_id=cid)


def _normalize_for_wer(s: str) -> str:
    """
    Make WER less misleading by normalizing:
    - remove whisper-format control tokens like <|0.00|>, <|ms|>, ...
    - remove punctuation (keep letters/numbers/underscore and whitespace)
    - collapse whitespace
    - uppercase (simple casing normalization)
    """
    t = str(s)
    if "<|" in t and "|>" in t:
        t = _WHISPER_SPECIAL_RE.sub(" ", t)
    t = re.sub(r"[^\w\s]+", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t, flags=re.UNICODE).strip()
    return t.upper()




class FLockModelASR(FlockModel):
    """
    Federated learning model for automatic speech recognition using Whisper.

    This class handles local training, evaluation, and FedAvg aggregation
    for Whisper-based ASR models in a federated learning setting.  It
    supports both full fine-tuning and LoRA parameter-efficient fine-tuning.

    Attributes:
        model: The ASRWhisperModel wrapper.
        processor: WhisperProcessor for audio feature extraction.
        device: Compute device (CPU / CUDA).
    """

    def __init__(self, args, verbose: bool = False):
        """
        Initialise the ASR model from configuration.

        Args:
            args: OmegaConf DictConfig with all configuration sections.
            verbose: Enable verbose logging.
        """
        super().__init__()
        self.args = args
        self.verbose = verbose

        model_args = args.model_args
        train_args = args.train_args
        evaluation_args = getattr(args, "evaluation_args", None)
        if evaluation_args is None:
            evaluation_args = getattr(args, "eval_args", None)
            if evaluation_args is not None:
                logger.warning(
                    "Config key 'eval_args' is deprecated for ASR template; "
                    "please migrate to 'evaluation_args'."
                )
        if evaluation_args is None:
            raise ValueError(
                "Missing evaluation config section. Expected 'evaluation_args' "
                "(or legacy 'eval_args')."
            )
        data_args = args.data_args
        common_args = args.common_args

        # Data settings — all values must be defined in YAML config
        self.data_source = str(data_args.data_source)
        self.dataset_name = str(data_args.dataset_name or "")
        self.data_path = str(data_args.data_path or "")
        self.data_indices_path = str(data_args.data_indices_path or "")
        self.librispeech_subset = data_args.librispeech_subset
        self.train_split = data_args.train_split
        self.test_split = data_args.test_split
        self.audio_column = data_args.audio_column
        self.text_column = data_args.text_column
        self.test_size = float(data_args.test_size)
        self.max_train_samples = data_args.max_train_samples
        self.max_test_samples = data_args.max_test_samples
        self.hf_config_name = data_args.hf_config_name
        self.dataset_revision = data_args.dataset_revision
        self.dataset_json_filename = str(data_args.dataset_json_filename)
        self.dataset_audio_zip_filename = str(data_args.dataset_audio_zip_filename)
        self.dataset_audio_filename_column = str(data_args.dataset_audio_filename_column)
        self.sampling_rate = int(data_args.sampling_rate)
        self.max_audio_len_seconds = data_args.max_audio_len_seconds
        self.eval_batch_size = int(evaluation_args.eval_batch_size)
        self.seed = int(common_args.random_seed)
        self.audio_backend = str(common_args.datasets_audio_backend or "").strip()
        self.show_progress = bool(train_args.show_progress)
        self.log_every_steps = int(train_args.log_every_steps or 0)
        self.eval_show_progress = bool(evaluation_args.show_progress)

        # Model/training settings — all values must be defined in YAML config
        self.finetune_method = str(model_args.finetune_method).strip().lower()
        self.lora_enabled = self.finetune_method == "lora"
        self.lora_state_only = bool(model_args.lora_state_only)
        self.learning_rate = float(train_args.learning_rate)
        self.weight_decay = float(train_args.weight_decay)
        self.grad_clip_norm = train_args.grad_clip_norm
        self.grad_clip_norm = float(self.grad_clip_norm) if self.grad_clip_norm is not None else None
        self.batch_size = int(train_args.batch_size)
        self.num_epochs = int(train_args.num_epochs)
        self.federated_optimizer_name = str(train_args.federated_optimizer_name)
        self.proposer_train_eval_split_ratio = float(train_args.proposer_train_eval_split_ratio or 0.0)
        self.max_new_tokens = int(evaluation_args.max_new_tokens)
        self.num_beams = int(evaluation_args.num_beams)
        self.repetition_penalty = float(evaluation_args.repetition_penalty)
        self.no_repeat_ngram_size = int(evaluation_args.no_repeat_ngram_size)

        self.lora_r = int(model_args.lora_r)
        self.lora_alpha = int(model_args.lora_alpha)
        self.lora_dropout = float(model_args.lora_dropout)
        self.lora_target_modules = list(model_args.lora_target_modules or [])
        self.lora_learning_rate = model_args.lora_learning_rate
        self.lora_weight_decay = model_args.lora_weight_decay

        self.language = model_args.language
        self.task = model_args.task
        self.processor_with_language_task = bool(model_args.processor_with_language_task)
        self.force_language_in_generate = bool(model_args.force_language_in_generate)
        self.freeze_encoder = bool(model_args.freeze_encoder)

        # Lazy peft hooks (only set when lora_enabled)
        self._get_peft_state = None
        self._set_peft_state = None
        self._peft_model = None

        self.prefer_mlx = bool(getattr(common_args, "prefer_mlx", True))
        device_cfg = str(model_args.device or "auto").strip().lower()
        self.use_mlx = should_enable_mlx_runtime(
            device_cfg,
            prefer_mlx=self.prefer_mlx,
            require_apple_silicon=True,
        )
        if self.use_mlx:
            # PyTorch tensors stay on CPU while the full training loop runs in MLX.
            self.device = torch.device("cpu")
        else:
            # Resolve a concrete torch device with graceful cross-platform
            # fallbacks (CUDA → MPS → CPU). This also rejects unsupported
            # strings like ``"mlx"`` instead of crashing later at ``.to()``.
            self.device = resolve_torch_device(device_cfg, prefer_mlx=self.prefer_mlx)
        device = str(self.device)

        logger.info(
            f"FLockModelASR init: model={model_args.model_name}, "
            f"device={device}, backend={'MLX' if self.use_mlx else 'PyTorch'}, "
            f"finetune={self.finetune_method}, lora={self.lora_enabled}, "
            f"freeze_encoder={self.freeze_encoder}, language={self.language}, task={self.task}, "
            f"data_source={self.data_source}"
        )

        self.model_name = str(model_args.model_name)
        self.model = None
        self.train_loader = None
        self.eval_loader = None

        language = self.language
        task = self.task
        self._forced_decoder_ids = None  # cached list[(pos, token_id)] from processor.get_decoder_prompt_ids(...)

        # Optional: initialize processor with language/task (some transformers versions support this).
        if self.processor_with_language_task and language:
            try:
                self.processor = WhisperProcessor.from_pretrained(
                    self.model_name, language=str(language), task=str(task)
                )
            except TypeError as e:
                # Older transformers: processor doesn't accept these kwargs
                logger.error(
                    f"WhisperProcessor.from_pretrained(..., language=..., task=...) not supported in this "
                    f"transformers version; falling back to WhisperProcessor.from_pretrained(model_name). Error={e}"
                )
                self.processor = WhisperProcessor.from_pretrained(self.model_name)
        else:
            self.processor = WhisperProcessor.from_pretrained(self.model_name)

        if self.use_mlx and self.lora_enabled:
            logger.warning(
                "ASR MLX backend uses a native MLX model and does not support PEFT LoRA weights. "
                "Switching finetune_method from 'lora' to 'full'."
            )
            self.lora_enabled = False
            self.finetune_method = "full"

        if self.use_mlx:
            vocab_size = int(getattr(self.processor.tokenizer, "vocab_size", 51865))
            self.model = mlx_backend_utils.create_mlx_asr_model(vocab_size=vocab_size)
            try:
                mlx_backend_utils.mx.random.seed(int(self.seed))
            except Exception as exc:
                logger.warning(f"Failed to seed MLX RNG: {exc}")
        else:
            self.model = ASRWhisperModel(self.model_name).to(self.device)

        # Optional: enable LoRA finetuning (PEFT).
        if self.lora_enabled:
            try:
                from peft import LoraConfig, TaskType, get_peft_model
                from peft import get_peft_model_state_dict, set_peft_model_state_dict
            except Exception as e:
                raise ImportError(
                    "LoRA finetuning requires `peft`. Install it (e.g. `pip install peft`) or set "
                    "`model_args.finetune_method: full` in your config."
                ) from e

            # Stash helpers for adapter-only serialization.
            self._get_peft_state = get_peft_model_state_dict
            self._set_peft_state = set_peft_model_state_dict

            r = self.lora_r
            alpha = self.lora_alpha
            dropout = self.lora_dropout
            target_modules = self.lora_target_modules

            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=target_modules,
                bias="none",
            )

            # IMPORTANT:
            # PEFT's seq2seq wrapper calls the base model with `input_ids=...`, but Whisper uses `input_features`
            # and doesn't accept `input_ids`. So we:
            # - keep the PEFT wrapper only for (de)serializing adapter weights
            # - run forward/generate on the underlying Whisper model (with LoRA modules injected)
            peft_wrapped = get_peft_model(self.model.model, lora_cfg)
            self._peft_model = peft_wrapped

            # Use the underlying Whisper model for forward/generate (LoRA modules are already injected).
            try:
                self.model.model = peft_wrapped.get_base_model()
            except Exception as e:
                logger.error(
                    f"Failed to unwrap PEFT model via get_base_model(); trying legacy fallback. Error={e}"
                )
                # Fallback: some PEFT versions expose .base_model.model
                if hasattr(peft_wrapped, "base_model") and hasattr(peft_wrapped.base_model, "model"):
                    self.model.model = peft_wrapped.base_model.model
                    logger.error("Using PEFT legacy unwrap path: peft_wrapped.base_model.model")
                else:
                    # Worst-case: keep wrapped, but this may break; better to be explicit than silent.
                    raise RuntimeError(
                        "Failed to unwrap PEFT model for Whisper. Please update `peft` or report this issue."
                    )

            # Freeze everything except LoRA params (defensive; applied on the PEFT wrapper params).
            for name, p in self._peft_model.named_parameters():
                p.requires_grad = ("lora_" in name)

        if language:
            # Generate forced_decoder_ids with consistent logic matching data_utils.py
            # This ensures training labels and inference use the same token sequence.
            forced = None
            try:
                if self.processor_with_language_task:
                    # User explicitly chose processor_with_language_task style (no no_timestamps)
                    forced = self.processor.get_decoder_prompt_ids(
                        language=str(language), task=str(task)
                    )
                else:
                    # Prefer no_timestamps=True to reduce empty/timestamp-only outputs
                    try:
                        forced = self.processor.get_decoder_prompt_ids(
                            language=str(language), task=str(task), no_timestamps=True
                        )
                    except TypeError:
                        # no_timestamps parameter not supported in this transformers version
                        forced = self.processor.get_decoder_prompt_ids(
                            language=str(language), task=str(task)
                        )
                        logger.warning(
                            f"get_decoder_prompt_ids(no_timestamps=True) not supported; "
                            f"using get_decoder_prompt_ids(language={language}, task={task}) without no_timestamps"
                        )
            except Exception as e:
                # Keep defaults if this transformers version doesn't support it, but log loudly.
                logger.exception(
                    f"Failed to set forced_decoder_ids (language={language}, task={task}); keeping defaults. Error={e}"
                )
                forced = None

            # Cache for generate-time injection; avoid setting config to silence deprecation warnings.
            self._forced_decoder_ids = forced
            if (
                not self.use_mlx
                and forced is not None
                and (self.force_language_in_generate or self.processor_with_language_task)
            ):
                base = self._hf_base_model()
                if hasattr(base, "config") and hasattr(base.config, "forced_decoder_ids"):
                    base.config.forced_decoder_ids = None
                if hasattr(base, "generation_config") and base.generation_config is not None:
                    base.generation_config.forced_decoder_ids = None

        # Optional: Freeze encoder to stabilize training on small datasets.
        # This prevents the acoustic features from being destroyed by overfitting.
        # Default to True for minimal template to ensure stable finetuning unless explicitly disabled.
        if self.freeze_encoder and not self.use_mlx:
            base = self._hf_base_model()
            for param in base.model.encoder.parameters():
                param.requires_grad = False

        dataset_path = self.data_path or self.dataset_name
        if dataset_path:
            self.init_dataset(str(dataset_path))

    # -------------------------------------------------------------------------
    # Generation helpers
    # -------------------------------------------------------------------------

    def _hf_base_model(self):
        """
        Return the underlying HuggingFace WhisperForConditionalGeneration.
        If LoRA is enabled we already set `self.model.model` to the unwrapped base model.
        """
        if self.use_mlx:
            raise RuntimeError("_hf_base_model() is unavailable when ASR MLX backend is active.")
        return self.model.model

    def _maybe_add_forced_decoder_ids(self, gen_kwargs: dict) -> dict:
        """
        Double-insurance language forcing: inject forced_decoder_ids into generate() kwargs if enabled.
        We avoid mutating caller dict.
        """
        if not self.force_language_in_generate:
            return gen_kwargs
        # If user explicitly chose the "processor_with_language_task" path, don't override it here.
        if self.processor_with_language_task:
            return gen_kwargs
        if self._forced_decoder_ids is None:
            logger.error(
                "force_language_in_generate=true but forced_decoder_ids is not available; "
                "continuing without forced_decoder_ids."
            )
            return gen_kwargs
        out = dict(gen_kwargs)
        # Some transformers versions accept forced_decoder_ids as generate kwarg.
        out["forced_decoder_ids"] = self._forced_decoder_ids
        return out

    @torch.no_grad()
    def generate_transcription(
        self,
        *,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None,
        max_new_tokens: int,
        num_beams: int,
        extra_kwargs: dict | None = None,
    ) -> torch.Tensor | list[list[int]]:
        """
        Shared generation helper for inference/eval, with optional forced language prompt injection.
        Returns generated token ids.
        """
        if self.use_mlx:
            return mlx_backend_utils.generate_transcription_ids(
                model=self.model,
                input_features=input_features,
                max_new_tokens=int(max_new_tokens),
            )

        if attention_mask is None and isinstance(input_features, torch.Tensor):
            attention_mask = torch.ones(
                input_features.shape[0],
                input_features.shape[-1],
                dtype=torch.long,
                device=input_features.device,
            )
        gen_kwargs = dict(
            input_features=input_features,
            attention_mask=attention_mask,
            max_new_tokens=int(max_new_tokens),
            num_beams=int(num_beams),
            do_sample=False,
        )
        if extra_kwargs:
            gen_kwargs.update(dict(extra_kwargs))

        use_lang_task = bool(self.language) and bool(self.task) and (
            self.force_language_in_generate or self.processor_with_language_task
        )
        if use_lang_task:
            gen_kwargs["language"] = str(self.language)
            gen_kwargs["task"] = str(self.task)
        else:
            gen_kwargs = self._maybe_add_forced_decoder_ids(gen_kwargs)

        # Disable timestamps during generation (reduces empty / timestamp-only outputs)
        gen_kwargs["return_timestamps"] = False

        try:
            return self._hf_base_model().generate(**gen_kwargs)
        except TypeError as e:
            # Older signature: drop unknown args (including forced_decoder_ids)
            logger.error(
                f"generate_transcription() TypeError with kwargs={list(gen_kwargs.keys())}; "
                f"retrying after dropping unsupported args. Error={e}"
            )
            retry_kwargs = dict(gen_kwargs)
            retry_kwargs.pop("return_timestamps", None)
            if "language" in retry_kwargs or "task" in retry_kwargs:
                retry_kwargs.pop("language", None)
                retry_kwargs.pop("task", None)
                if self.force_language_in_generate and self._forced_decoder_ids is not None:
                    retry_kwargs["forced_decoder_ids"] = self._forced_decoder_ids
            else:
                retry_kwargs.pop("forced_decoder_ids", None)
            return self._hf_base_model().generate(**retry_kwargs)

    # -------------------------------------------------------------------------
    # Parameter (de)serialization
    # -------------------------------------------------------------------------

    def get_parameters(self) -> bytes:
        if self.use_mlx:
            return self._serialize_mlx_parameters()

        # For LoRA, default to sending only adapter weights.
        if self.lora_enabled and self.lora_state_only:
            if self._peft_model is None:
                raise RuntimeError("LoRA enabled but PEFT model wrapper is missing.")
            state = self._get_peft_state(self._peft_model)
            return self._serialize(state)
        return self._serialize(self.model.state_dict())

    def set_parameters(self, parameters: bytes | None) -> None:
        if not parameters:
            return
        if self.use_mlx:
            self._load_mlx_parameters(parameters)
            return
        state = self._deserialize(parameters)
        if self.lora_enabled and self.lora_state_only:
            if self._peft_model is None:
                raise RuntimeError("LoRA enabled but PEFT model wrapper is missing.")
            # adapter_name arg differs across peft versions; try both.
            try:
                self._set_peft_state(self._peft_model, state)
            except TypeError as e:
                logger.error(
                    f"set_peft_model_state_dict signature mismatch; retrying with adapter_name='default'. Error={e}"
                )
                self._set_peft_state(self._peft_model, state, adapter_name="default")
            return
        self.model.load_state_dict(state)

    @staticmethod
    def _serialize(state_dict: dict[str, torch.Tensor]) -> bytes:
        """Serialise a state dict to bytes using shared utilities."""
        return serialize_torch_state(state_dict)

    def _deserialize(self, parameters: bytes) -> dict[str, torch.Tensor]:
        """Deserialise bytes to a state dict mapped to this model's device."""
        return deserialize_torch_state(parameters, device=self.device)

    def _serialize_mlx_parameters(self) -> bytes:
        state = mlx_backend_utils.flatten_mlx_parameters(self.model, only_trainable=False)
        return serialize_numpy_state(state, key="model_w")

    def _load_mlx_parameters(self, parameters: bytes) -> None:
        state = deserialize_numpy_state(parameters, key="model_w")
        if not isinstance(state, dict) or len(state) == 0:
            raise RuntimeError("Invalid MLX ASR parameters payload")
        mlx_backend_utils.load_mlx_weights(self.model, state)

    # -------------------------------------------------------------------------
    # Dataset preparation
    # -------------------------------------------------------------------------

    def init_dataset(self, dataset_path: str) -> None:
        data_source = str(self.data_source or "huggingface").strip().lower()
        dataset_name = str(self.dataset_name or "")
        data_path = str(self.data_path or "")
        data_indices_path = str(self.data_indices_path or "").strip()
        subset = self.librispeech_subset
        train_split = self.train_split
        test_split = self.test_split
        audio_column = self.audio_column
        text_column = self.text_column
        test_size = float(self.test_size)
        max_train_samples = self.max_train_samples
        max_test_samples = self.max_test_samples
        hf_config_name = self.hf_config_name
        dataset_revision = self.dataset_revision
        dataset_json_filename = str(self.dataset_json_filename)
        dataset_audio_zip_filename = str(self.dataset_audio_zip_filename)
        dataset_audio_filename_column = str(self.dataset_audio_filename_column)
        sampling_rate = int(self.sampling_rate)
        max_audio_len_seconds = self.max_audio_len_seconds
        seed = int(self.seed)
        indices: list[int] | None = None

        if data_indices_path:
            logger.info(f"Applying local indices from data_indices_path: {data_indices_path}")
            indices = _read_indices_file(data_indices_path)

        if dataset_path:
            data_path = dataset_path

        if data_source == "local":
            if not data_path:
                raise ValueError("data_source=local but data_path is empty")
            paths = _resolve_local_json_paths(data_path)
            if not paths:
                raise FileNotFoundError(f"No local json/jsonl files found for: {data_path}")
            raw = load_dataset("json", data_files=paths, split="train")
            if len(raw) == 0:
                raise ValueError(f"Local dataset is empty: {data_path}")
            if indices:
                max_idx = max(indices) if indices else -1
                logger.info(
                    f"Selecting {len(indices)} rows from dataset size {len(raw)} (max_idx={max_idx})"
                )
                raw = raw.select(indices)

            ex0 = raw[0]
            if audio_column is None:
                audio_column = _auto_pick_audio_column(ex0)
            if text_column is None:
                text_column = _auto_pick_text_column(ex0)

            if audio_column != "audio":
                raw = raw.rename_column(audio_column, "audio")
                audio_column = "audio"

            if text_column != "text":
                raw = raw.rename_column(text_column, "text")
                text_column = "text"

            train_hf, test_hf = _ensure_train_test_splits(
                raw,
                seed=seed,
                test_size=test_size,
                train_split_name=str(train_split) if train_split is not None else None,
                test_split_name=str(test_split) if test_split is not None else None,
            )
        else:
            if not dataset_name:
                dataset_name = data_path
            if not dataset_name:
                raise ValueError("Missing dataset_name for Hugging Face data source")

            if subset is not None and "librispeech" in dataset_name.lower():
                ls_subset = str(subset or "clean")
                tr = str(train_split or "train.100[:200]")
                te = str(test_split or "test[:100]")
                train_hf = load_dataset(dataset_name, ls_subset, split=tr)
                test_hf = load_dataset(dataset_name, ls_subset, split=te)
                if indices:
                    max_idx = max(indices) if indices else -1
                    logger.info(
                        f"Selecting {len(indices)} rows from dataset size {len(train_hf)} (max_idx={max_idx})"
                    )
                    train_hf = train_hf.select(indices)
            else:
                _needs_zip_loader = (
                    dataset_name == "malaysia-ai/sarawakmalay-whisper-format"
                    or (dataset_json_filename and dataset_audio_zip_filename
                        and dataset_audio_zip_filename != "sarawakmalay.zip"
                        and dataset_json_filename != "dataset.json")
                )

                if _needs_zip_loader:
                    logger.info(
                        f"Using zip-based loader for dataset={dataset_name} "
                        f"(json={dataset_json_filename}, zip={dataset_audio_zip_filename})"
                    )
                    train_hf, test_hf = _load_sarawakmalay_whisper_format_via_zip(
                        dataset_name=dataset_name,
                        revision=str(dataset_revision) if dataset_revision else None,
                        sampling_rate=sampling_rate,
                        test_size=test_size,
                        seed=seed,
                        indices=indices,
                        max_train_samples=max_train_samples,
                        max_test_samples=max_test_samples,
                        json_filename=dataset_json_filename,
                        audio_zip_filename=dataset_audio_zip_filename,
                        audio_filename_column=dataset_audio_filename_column,
                        text_column=str(text_column or "text"),
                    )
                    indices = None
                elif train_split is not None and test_split is not None:
                    raw = None
                    try:
                        if hf_config_name:
                            train_hf = load_dataset(dataset_name, str(hf_config_name), split=str(train_split))
                            test_hf = load_dataset(dataset_name, str(hf_config_name), split=str(test_split))
                        else:
                            train_hf = load_dataset(dataset_name, split=str(train_split))
                            test_hf = load_dataset(dataset_name, split=str(test_split))
                    except Exception as e:
                        logger.warning(
                            f"load_dataset with explicit splits failed (dataset={dataset_name}, "
                            f"train_split={train_split}, test_split={test_split}): {e}; "
                            f"falling back to loading full dataset and splitting manually"
                        )
                        if hf_config_name:
                            raw = load_dataset(dataset_name, str(hf_config_name))
                        else:
                            raw = load_dataset(dataset_name)
                        train_hf, test_hf = _ensure_train_test_splits(
                            raw,
                            seed=seed,
                            test_size=test_size,
                            train_split_name=str(train_split),
                            test_split_name=str(test_split),
                        )
                    if indices:
                        max_idx = max(indices) if indices else -1
                        logger.info(
                            f"Selecting {len(indices)} rows from dataset size {len(train_hf)} (max_idx={max_idx})"
                        )
                        train_hf = train_hf.select(indices)
                else:
                    raw = None
                    try:
                        if hf_config_name:
                            raw = load_dataset(dataset_name, str(hf_config_name), split="train")
                        else:
                            raw = load_dataset(dataset_name, split="train")
                    except Exception as e:
                        logger.warning(
                            f"load_dataset(dataset={dataset_name}, split='train') failed: {e}; "
                            f"trying alternative loader"
                        )
                        raise

                    if raw is not None:
                        if indices:
                            max_idx = max(indices) if indices else -1
                            logger.info(
                                f"Selecting {len(indices)} rows from dataset size {len(raw)} (max_idx={max_idx})"
                            )
                            raw = raw.select(indices)
                        train_hf, test_hf = _ensure_train_test_splits(raw, seed=seed, test_size=test_size)

                ex0 = train_hf[0]
                if audio_column is None:
                    audio_column = _auto_pick_audio_column(ex0)
                if text_column is None:
                    text_column = _auto_pick_text_column(ex0)

        if max_train_samples is not None:
            n = min(int(max_train_samples), len(train_hf))
            train_hf = train_hf.select(range(n))
        if max_test_samples is not None:
            n = min(int(max_test_samples), len(test_hf))
            test_hf = test_hf.select(range(n))

        if self.audio_backend and self.audio_backend.lower() not in {"soundfile", "sf"}:
            try:
                train_hf = train_hf.cast_column("audio", Audio(sampling_rate=sampling_rate))
                test_hf = test_hf.cast_column("audio", Audio(sampling_rate=sampling_rate))
            except Exception as e:
                logger.error(f"Failed to cast audio column with datasets backend: {e}")

        train_ds = HFWhisperASRDataset(
            train_hf,
            self.processor,
            audio_column=str(audio_column or "audio"),
            text_column=str(text_column or "text"),
            sampling_rate=sampling_rate,
            max_audio_len_seconds=max_audio_len_seconds,
            language=self.language,
            task=self.task,
        )
        eval_ds = HFWhisperASRDataset(
            test_hf,
            self.processor,
            audio_column=str(audio_column or "audio"),
            text_column=str(text_column or "text"),
            sampling_rate=sampling_rate,
            max_audio_len_seconds=max_audio_len_seconds,
            language=self.language,
            task=self.task,
        )

        batch_size = self.batch_size
        eval_batch_size = int(self.eval_batch_size or batch_size)
        self.train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_fn(b, self.processor),
        )
        self.eval_loader = DataLoader(
            eval_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, self.processor),
        )
        if self.show_progress:
            self.train_loader = EpochProgress(
                self.train_loader, num_epochs=self.num_epochs, desc_prefix="train"
            )
        logger.info(
            f"ASR dataset sizes: train={len(train_ds)} eval={len(eval_ds)} batch_size={batch_size}"
        )

        # Log a few examples only in verbose mode to avoid leaking sample content by default.
        if self.verbose:
            num_samples_to_log = min(5, len(test_hf))
            logger.debug(f"ASR test set samples (first {num_samples_to_log}):")
            for i in range(num_samples_to_log):
                sample = test_hf[i]
                audio_info = sample.get(audio_column or "audio", {})
                if isinstance(audio_info, dict):
                    filename = audio_info.get("path", "N/A")
                elif isinstance(audio_info, str):
                    filename = audio_info
                else:
                    filename = "N/A"
                text_preview = str(sample.get(text_column or "text", ""))[:80]
                logger.debug(f"  [{i+1}] file={filename} text='{text_preview}...'")

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------

    def train(
        self,
        parameters: bytes | None = None,
        comm_round_idx: int | None = None,
    ) -> bytes:
        if self.train_loader is None:
            raise RuntimeError("Dataset not initialized. Call init_dataset() first.")
        if self.use_mlx:
            return self._train_mlx(
                parameters=parameters,
                comm_round_idx=comm_round_idx,
            )

        dataloader = self.train_loader
        self.set_parameters(parameters)
        self.model.train()

        lr = self.learning_rate
        weight_decay = self.weight_decay

        # LoRA often benefits from different optimizer hyperparams than full finetune.
        if self.lora_enabled:
            if self.lora_learning_rate is not None:
                lr = float(self.lora_learning_rate)
            # Default LoRA weight decay to 0 unless explicitly provided.
            if self.lora_weight_decay is not None:
                weight_decay = float(self.lora_weight_decay)
            else:
                weight_decay = 0.0

        # Only optimize parameters that require gradients (handles frozen encoder)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_count = sum(p.numel() for p in trainable_params)
        dataset_size = None
        base_loader = dataloader.loader if hasattr(dataloader, "loader") else dataloader
        if hasattr(base_loader, "dataset"):
            try:
                dataset_size = len(base_loader.dataset)
            except Exception:
                dataset_size = None

        logger.info(
            "ASR train config: device={} finetune_method={} lora_enabled={} trainable_params={}/{} "
            "lr={} weight_decay={} batch_size={} epochs={} grad_clip_norm={} log_every_steps={}".format(
                self.device,
                self.finetune_method,
                self.lora_enabled,
                int(trainable_count),
                int(total_params),
                float(lr),
                float(weight_decay),
                int(self.batch_size),
                int(self.num_epochs),
                float(self.grad_clip_norm) if self.grad_clip_norm is not None else None,
                int(self.log_every_steps),
            )
        )
        if dataset_size is not None:
            logger.info(f"ASR train dataset: num_samples={int(dataset_size)}")

        grad_clip_norm = self.grad_clip_norm

        loss_sum = 0.0
        steps = 0
        skipped = 0
        global_step = 0

        num_epochs = self.num_epochs
        for epoch_idx in range(num_epochs):
            logger.info("ASR train epoch {}/{} start".format(epoch_idx + 1, num_epochs))
            epoch_loss = 0.0
            epoch_steps = 0
            epoch_skipped = 0
            for batch in dataloader:
                global_step += 1
                input_features = batch["input_features"].to(self.device)
                labels = batch["labels"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                decoder_attention_mask = batch.get("decoder_attention_mask", None)
                if decoder_attention_mask is not None:
                    decoder_attention_mask = decoder_attention_mask.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                out = self.model.model(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    labels=labels,
                    decoder_attention_mask=decoder_attention_mask,
                )
                loss = out.loss
                if loss is None or not torch.isfinite(loss):
                    skipped += 1
                    epoch_skipped += 1
                    if skipped <= 5 or (skipped % 100) == 0:
                        logger.warning(
                            f"Skipping ASR batch with non-finite loss (total_skipped={skipped}, "
                            f"epoch={epoch_idx + 1}/{num_epochs})"
                        )
                    continue
                loss_val = float(loss.detach().cpu().item())
                loss_sum += loss_val
                epoch_loss += loss_val
                steps += 1
                epoch_steps += 1
                loss.backward()
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
                optimizer.step()
                if self.log_every_steps > 0 and (global_step % self.log_every_steps) == 0:
                    logger.info(
                        f"ASR train step {global_step}: loss={loss_val:.6f} epoch={epoch_idx + 1}/{num_epochs}"
                    )

            avg_epoch_loss = epoch_loss / max(1, epoch_steps)
            logger.info(
                "ASR train epoch {}/{}: avg_loss={:.6f} steps={} skipped={}".format(
                    epoch_idx + 1, num_epochs, avg_epoch_loss, epoch_steps, epoch_skipped
                )
            )

        self.last_train_metrics = {
            "avg_loss": (loss_sum / max(1, steps)),
            "steps": int(steps),
            "skipped": int(skipped),
        }
        logger.info(
            "ASR train summary: avg_loss={:.6f} steps={} skipped={}".format(
                float(self.last_train_metrics["avg_loss"]),
                int(self.last_train_metrics["steps"]),
                int(self.last_train_metrics["skipped"]),
            )
        )
        return self.get_parameters()

    def _train_mlx(
        self,
        parameters: bytes | None = None,
        comm_round_idx: int | None = None,
    ) -> bytes:
        if self.train_loader is None:
            raise RuntimeError("Dataset not initialized. Call init_dataset() first.")

        if parameters:
            self._load_mlx_parameters(parameters)

        mx = mlx_backend_utils.mx
        optimizer = mlx_backend_utils.create_mlx_optimizer(
            name="adamw",
            learning_rate=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )
        loss_and_grad_fn = mlx_backend_utils.create_seq_loss_and_grad_fn(self.model)

        self.model.train()
        dataloader = self.train_loader
        loss_sum = 0.0
        steps = 0
        skipped = 0
        global_step = 0

        if comm_round_idx is not None:
            logger.info(f"ASR MLX train round={comm_round_idx}")

        for epoch_idx in range(self.num_epochs):
            logger.info(f"ASR MLX train epoch {epoch_idx + 1}/{self.num_epochs} start")
            epoch_loss = 0.0
            epoch_steps = 0
            epoch_skipped = 0

            for batch in dataloader:
                global_step += 1
                loss, grads, ntoks = mlx_backend_utils.mlx_train_step(
                    model=self.model,
                    loss_and_grad_fn=loss_and_grad_fn,
                    optimizer=optimizer,
                    input_features=batch["input_features"],
                    labels=batch["labels"],
                    grad_clip_norm=self.grad_clip_norm,
                )
                mx.eval(loss, ntoks)
                loss_val = float(loss.item())
                token_count = int(ntoks.item())
                if token_count <= 0 or not np.isfinite(loss_val):
                    skipped += 1
                    epoch_skipped += 1
                    continue

                loss_sum += loss_val
                epoch_loss += loss_val
                steps += 1
                epoch_steps += 1
                if self.log_every_steps > 0 and (global_step % self.log_every_steps) == 0:
                    logger.info(
                        f"ASR MLX train step {global_step}: loss={loss_val:.6f} "
                        f"epoch={epoch_idx + 1}/{self.num_epochs}"
                    )

            avg_epoch_loss = epoch_loss / max(1, epoch_steps)
            logger.info(
                f"ASR MLX train epoch {epoch_idx + 1}/{self.num_epochs}: "
                f"avg_loss={avg_epoch_loss:.6f} steps={epoch_steps} skipped={epoch_skipped}"
            )

        self.last_train_metrics = {
            "avg_loss": (loss_sum / max(1, steps)),
            "steps": int(steps),
            "skipped": int(skipped),
        }
        logger.info(
            "ASR MLX train summary: avg_loss={:.6f} steps={} skipped={}".format(
                float(self.last_train_metrics["avg_loss"]),
                int(self.last_train_metrics["steps"]),
                int(self.last_train_metrics["skipped"]),
            )
        )
        return self._serialize_mlx_parameters()

    # -------------------------------------------------------------------------
    # Evaluation
    # -------------------------------------------------------------------------

    def _evaluate_with_loader_mlx(self, parameters: bytes | None, dataloader) -> dict[str, float]:
        if parameters:
            self._load_mlx_parameters(parameters)

        mx = mlx_backend_utils.mx
        self.model.eval()

        total_loss = 0.0
        n_batches = 0
        wer_err = 0
        wer_words = 0
        cer_err = 0
        cer_chars = 0
        empty_pred = 0
        n_samples = 0
        debug_preds = []

        if self.eval_show_progress:
            try:
                dataloader = tqdm(dataloader, desc="eval-mlx", leave=False)
            except Exception as e:
                logger.warning(f"Failed to enable eval progress bar: {e}")

        for batch in dataloader:
            batch_loss, ntoks, generated = mlx_backend_utils.mlx_eval_batch(
                model=self.model,
                input_features=batch["input_features"],
                labels=batch["labels"],
                max_new_tokens=self.max_new_tokens,
            )
            mx.eval(batch_loss, ntoks)
            n_tok = int(ntoks.item())
            if n_tok <= 0:
                continue

            total_loss += float(batch_loss.item())
            n_batches += 1

            if "texts" in batch:
                ref_texts = [str(x) for x in batch["texts"]]
            else:
                ref_ids = batch["labels"].detach().cpu()
                ref_ids = torch.where(ref_ids == -100, self.processor.tokenizer.pad_token_id, ref_ids)
                ref_texts = self.processor.tokenizer.batch_decode(ref_ids, skip_special_tokens=True)

            pred_texts = self.processor.tokenizer.batch_decode(generated, skip_special_tokens=True)

            if len(debug_preds) < 2:
                for r, p in zip(ref_texts, pred_texts):
                    if len(debug_preds) < 2:
                        debug_preds.append((r, p))

            ref_norm = [_normalize_for_wer(x) for x in ref_texts]
            pred_norm = [_normalize_for_wer(x) for x in pred_texts]
            for p in pred_norm:
                if len(p.strip()) == 0:
                    empty_pred += 1
            n_samples += len(pred_norm)

            e, w = self._wer_errors(ref_norm, pred_norm)
            wer_err += e
            wer_words += w
            c_e, c_c = self._cer_errors(ref_norm, pred_norm)
            cer_err += c_e
            cer_chars += c_c

        if n_batches == 0:
            logger.warning("No valid MLX evaluation batches were processed; returning inf loss")
            avg_loss = float("inf")
        else:
            avg_loss = total_loss / n_batches
        wer = (wer_err / wer_words * 100.0) if wer_words > 0 else 0.0
        cer = (cer_err / cer_chars * 100.0) if cer_chars > 0 else 0.0
        empty_frac = (empty_pred / n_samples) if n_samples > 0 else 0.0
        return {
            "loss": avg_loss,
            "wer": wer,
            "cer": cer,
            "empty_pred_frac": float(empty_frac),
            "empty_pred_count": float(empty_pred),
            "n_samples": float(n_samples),
            "debug_preds": debug_preds,
        }

    @torch.no_grad()
    def _evaluate_with_loader(self, parameters: bytes | None, dataloader) -> dict[str, float]:
        if self.use_mlx:
            return self._evaluate_with_loader_mlx(parameters, dataloader)

        self.set_parameters(parameters)
        self.model.eval()

        total_loss = 0.0
        n_batches = 0
        wer_err = 0
        wer_words = 0
        cer_err = 0
        cer_chars = 0
        empty_pred = 0
        n_samples = 0

        max_new_tokens = self.max_new_tokens
        num_beams = self.num_beams

        # Add prediction logging for debugging hallucinations
        debug_preds = []

        if self.eval_show_progress:
            try:
                dataloader = tqdm(dataloader, desc="eval", leave=False)
            except Exception as e:
                logger.warning(f"Failed to enable eval progress bar: {e}")

        for batch in dataloader:
            input_features = batch["input_features"].to(self.device)
            labels = batch["labels"].to(self.device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            decoder_attention_mask = batch.get("decoder_attention_mask", None)
            if decoder_attention_mask is not None:
                decoder_attention_mask = decoder_attention_mask.to(self.device)

            out = self.model.model(
                input_features=input_features,
                attention_mask=attention_mask,
                labels=labels,
                decoder_attention_mask=decoder_attention_mask,
            )
            if out.loss is None:
                logger.warning("Model returned None loss during evaluation - skipping batch")
                continue
            total_loss += float(out.loss.detach().cpu().item())
            n_batches += 1

            # References: prefer the original cleaned dataset texts (more trustworthy than
            # decoding token IDs, and avoids any tokenizer decode quirks).
            if "texts" in batch:
                ref_texts = [str(x) for x in batch["texts"]]
            else:
                ref_ids = labels.detach().cpu()
                ref_ids = torch.where(ref_ids == -100, self.processor.tokenizer.pad_token_id, ref_ids)
                ref_texts = self.processor.tokenizer.batch_decode(ref_ids, skip_special_tokens=True)

            extra = dict(
                repetition_penalty=float(self.repetition_penalty),
                no_repeat_ngram_size=int(self.no_repeat_ngram_size),
            )
            gen_ids = self.generate_transcription(
                input_features=input_features,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                extra_kwargs=extra,
            )

            pred_texts = self.processor.tokenizer.batch_decode(gen_ids.detach().cpu(), skip_special_tokens=True)

            # Capture first few preds for debugging logs.
            if len(debug_preds) < 2:
                for r, p in zip(ref_texts, pred_texts):
                    if len(debug_preds) < 2:
                        debug_preds.append((r, p))

            # Normalize before computing WER to reduce false swings due to punctuation/control tokens.
            ref_norm = [_normalize_for_wer(x) for x in ref_texts]
            pred_norm = [_normalize_for_wer(x) for x in pred_texts]
            for p in pred_norm:
                if len(p.strip()) == 0:
                    empty_pred += 1
            n_samples += len(pred_norm)

            e, w = self._wer_errors(ref_norm, pred_norm)
            wer_err += e
            wer_words += w

            c_e, c_c = self._cer_errors(ref_norm, pred_norm)
            cer_err += c_e
            cer_chars += c_c

        if n_batches == 0:
            logger.warning("No valid evaluation batches were processed; returning inf loss")
            avg_loss = float("inf")
        else:
            avg_loss = total_loss / n_batches
        wer = (wer_err / wer_words * 100.0) if wer_words > 0 else 0.0
        cer = (cer_err / cer_chars * 100.0) if cer_chars > 0 else 0.0
        empty_frac = (empty_pred / n_samples) if n_samples > 0 else 0.0

        return {
            "loss": avg_loss,
            "wer": wer,
            "cer": cer,
            "empty_pred_frac": float(empty_frac),
            "empty_pred_count": float(empty_pred),
            "n_samples": float(n_samples),
            "debug_preds": debug_preds,
        }

    def evaluate(self, parameters: bytes | None = None) -> float:
        if self.eval_loader is None:
            raise RuntimeError("Dataset not initialized. Call init_dataset() first.")

        eval_size = None
        base_loader = self.eval_loader.loader if hasattr(self.eval_loader, "loader") else self.eval_loader
        if hasattr(base_loader, "dataset"):
            try:
                eval_size = len(base_loader.dataset)
            except Exception:
                eval_size = None
        backend = "MLX" if self.use_mlx else "PyTorch"
        logger.info(
            f"ASR evaluate() start | backend={backend} | "
            f"num_samples={int(eval_size) if eval_size is not None else 'unknown'} | "
            f"batch_size={int(self.eval_batch_size)} | "
            f"params_provided={parameters is not None}"
        )

        with log_duration(logger, "ASR evaluate", backend=backend):
            metrics = self._evaluate_with_loader(parameters, self.eval_loader)

        logger.info(
            "ASR eval metrics | loss={:.6f} | wer={:.2f} | cer={:.2f} | "
            "empty_pred_frac={:.3f} | n_samples={}".format(
                float(metrics.get("loss", float("inf"))),
                float(metrics.get("wer", 0.0)),
                float(metrics.get("cer", 0.0)),
                float(metrics.get("empty_pred_frac", 0.0)),
                int(metrics.get("n_samples", 0)),
            )
        )
        if self.verbose:
            debug_preds = metrics.get("debug_preds", [])
            for idx, pair in enumerate(debug_preds[:2], start=1):
                ref, pred = pair
                logger.debug(f"ASR eval sample {idx} | ref={ref!r} | pred={pred!r}")
        return float(metrics.get("loss", float("inf")))

    # -------------------------------------------------------------------------
    # Aggregation
    # -------------------------------------------------------------------------

    def aggregate(
        self,
        parameters_list: list[bytes],
        comm_round_idx: int | None = None,
    ) -> bytes:
        """
        Aggregate model parameters from multiple clients using FedAvg.

        Args:
            parameters_list: Serialised state dicts from each client.

        Returns:
            Serialised aggregated model parameters.

        Raises:
            ValueError: If the list is empty or no valid params can be loaded.
            NotImplementedError: If the configured optimizer is not FedAvg.
        """
        if not parameters_list:
            raise ValueError("No parameters to aggregate")

        if str(self.federated_optimizer_name).lower() != "fedavg":
            raise NotImplementedError(
                f"Federated optimizer '{self.federated_optimizer_name}' is not supported."
            )

        backend = "MLX" if self.use_mlx else "PyTorch"
        total_input_bytes = sum(len(p) for p in parameters_list)
        logger.info(
            f"ASR aggregate() start | backend={backend} | "
            f"num_clients={len(parameters_list)} | "
            f"total_input_size={total_input_bytes}B | "
            f"comm_round={comm_round_idx if comm_round_idx is not None else 'n/a'}"
        )
        with log_duration(
            logger,
            "ASR aggregate",
            comm_round=comm_round_idx if comm_round_idx is not None else "n/a",
            backend=backend,
            num_clients=len(parameters_list),
        ):
            if self.use_mlx:
                payload = fedavg_aggregate_numpy(parameters_list, key="model_w")
            else:
                payload = fedavg_aggregate_torch(parameters_list, device=self.device)
        logger.info(
            f"ASR aggregate() output | backend={backend} | "
            f"payload_size={len(payload)}B"
        )
        return payload

    # -------------------------------------------------------------------------
    # Model info
    # -------------------------------------------------------------------------

    def get_model_info(self) -> dict:
        """
        Get model configuration information for saving alongside weights.

        Returns:
            dict: Model configuration including model name and LoRA config if enabled.
        """
        lora_config_dict = None
        if self.lora_enabled:
            lora_config_dict = {
                "r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "target_modules": self.lora_target_modules,
            }

        return {
            "model_type": "asr",
            "model_name": self.model_name,
            "backend": "mlx" if self.use_mlx else "pytorch",
            "finetune_method": self.finetune_method,
            "lora_config": lora_config_dict,
            "language": self.language,
            "task": self.task,
            "freeze_encoder": self.freeze_encoder,
        }

    # -------------------------------------------------------------------------
    # WER / CER metric helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _edit_distance(a, b) -> int:
        """
        Compute the Levenshtein (edit) distance between two token sequences.

        Uses two rolling rows of O(min(len(a), len(b))) memory instead of the
        naive O(n*m) dense matrix, which matters for long transcripts.

        Args:
            a: First sequence (list of words, or a string of characters).
            b: Second sequence of the same kind as *a*.

        Returns:
            The minimum number of single-token insert / delete / substitute
            operations required to transform *a* into *b*.
        """
        # Make *a* the shorter sequence so the inner row is as small as possible.
        if len(a) < len(b):
            a, b = b, a
        n, m = len(a), len(b)
        if m == 0:
            return n

        previous = list(range(m + 1))
        current = [0] * (m + 1)
        for i in range(1, n + 1):
            current[0] = i
            ai = a[i - 1]
            for j in range(1, m + 1):
                cost = 0 if ai == b[j - 1] else 1
                current[j] = min(
                    previous[j] + 1,        # deletion
                    current[j - 1] + 1,     # insertion
                    previous[j - 1] + cost, # substitution / match
                )
            previous, current = current, previous
        return previous[m]

    @classmethod
    def _wer_errors(cls, refs: list[str], hyps: list[str]) -> tuple[int, int]:
        """
        Return the aggregated word-level edit errors and reference word count.

        Args:
            refs: Reference transcripts, one per sample.
            hyps: Hypothesis transcripts, aligned with *refs*.

        Returns:
            ``(num_edit_errors, num_reference_words)`` suitable for computing
            the corpus-level Word Error Rate (WER).
        """
        total_err = 0
        total_words = 0
        for r, h in zip(refs, hyps):
            rw = str(r).strip().split()
            hw = str(h).strip().split()
            total_err += cls._edit_distance(rw, hw)
            total_words += len(rw)
        return total_err, total_words

    @classmethod
    def _cer_errors(cls, refs: list[str], hyps: list[str]) -> tuple[int, int]:
        """
        Return the aggregated character-level edit errors and reference char count.

        Args:
            refs: Reference transcripts, one per sample.
            hyps: Hypothesis transcripts, aligned with *refs*.

        Returns:
            ``(num_edit_errors, num_reference_chars)`` suitable for computing
            the corpus-level Character Error Rate (CER).
        """
        total_err = 0
        total_chars = 0
        for r, h in zip(refs, hyps):
            r_clean = str(r).strip()
            h_clean = str(h).strip()
            total_err += cls._edit_distance(r_clean, h_clean)
            total_chars += len(r_clean)
        return total_err, total_chars
