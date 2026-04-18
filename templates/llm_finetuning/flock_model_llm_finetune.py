"""
flock_model_llm_finetune.py - FLockModel implementation for LLM fine-tuning.

Adapts the ``FlockModel`` interface for federated fine-tuning of large
language models. Supports LoRA / QLoRA parameter-efficient fine-tuning
via PEFT, Apple Silicon acceleration via MLX, HuggingFace and local
dataset sources, FedAvg aggregation (PyTorch and MLX / NumPy variants),
and multiple prompter formats (basic, chat, template-based).

The PyTorch and MLX backends share the same lifecycle methods so the
class transparently dispatches to whichever runtime is selected by the
shared device-detection utilities at construction time.

Key Class:
    FLockModelLLMFinetune       - Federated LLM fine-tuning model.

Dependencies:
    torch, transformers, peft   - Training stack and PEFT adapter API.
    trl                         - SFTTrainer wrapper for the PyTorch path.
    flockit_logger              - Centralised project logging.
    templates.utils             - Shared serialisation, aggregation, and
                                  device-management helpers.
"""

from __future__ import annotations

import os
import time
from typing import Any

import torch
from flock_sdk import FlockModel
from peft import LoraConfig, set_peft_model_state_dict
from trl import SFTConfig, SFTTrainer

from flockit_logger import get_logger, log_duration
from ..utils.aggregation import fedavg_aggregate_numpy, fedavg_aggregate_torch
from ..utils.device import DeviceManager, resolve_torch_device, should_enable_mlx_runtime
from ..utils.serialization import (
    deserialize_numpy_state,
    deserialize_torch_state,
    serialize_numpy_state,
    serialize_torch_state,
)
from .data_utils.chat_normalizer import ChatDatasetNormalizer
from .data_utils.hf import looks_like_hf_dataset_url, parse_hf_dataset_name
from .data_utils.loader import DatasetLoader
from .data_utils.tokenization import (
    build_prompt_and_full_text,
    tokenize_and_build_labels,
    tokenize_example_row,
)
from .factory import create_trainer
from .model_loader import ModelLoader
from .prompters.prompter_hub import get_prompter

logger = get_logger(__name__)


class FLockModelLLMFinetune(FlockModel):
    """
    Federated learning model for large language model fine-tuning.

    This class manages the full lifecycle of a single FL client that
    participates in federated LLM fine-tuning:

        - Dataset loading and tokenisation (``init_dataset``)
        - Local LoRA / QLoRA training (``train``)
        - Global model evaluation (``evaluate``)
        - FedAvg parameter aggregation (``aggregate``)

    Both PyTorch (CUDA / CPU) and MLX (Apple Silicon) backends are supported.

    Attributes:
        model: The LoRA-wrapped HuggingFace model.
        tokenizer: The tokeniser associated with the foundation model.
        use_mlx: Whether MLX acceleration is active.
        lora_config: The LoRA configuration object (or None).
    """

    # -------------------------------------------------------------------------
    # Initialisation
    # -------------------------------------------------------------------------

    def __init__(self, args, verbose: bool = False) -> None:
        """
        Initialise the LLM fine-tuning model from a configuration object.

        Args:
            args: OmegaConf DictConfig with all configuration sections
                (``model_args``, ``train_args``, ``data_args``, etc.).
            verbose: Enable verbose (DEBUG-level) logging.
        """
        super().__init__()
        self.args = args
        self.verbose = verbose

        # ---- Data source settings — all values must be defined in YAML config ----
        model_args = args.model_args
        data_args = args.data_args
        self.data_path = data_args.data_path
        self.data_source = str(data_args.data_source)
        self.hf_dataset_name = str(data_args.huggingface_dataset_name or "")
        self.hf_dataset_config = data_args.huggingface_dataset_config
        self.hf_dataset_split = str(data_args.huggingface_dataset_split)
        self.hf_data_files = data_args.huggingface_dataset_data_files
        self.dataset_filter_column = data_args.dataset_filter_column
        self.dataset_filter_value = data_args.dataset_filter_value
        self.data_indices_path = data_args.data_indices_path

        # Auto-detect HuggingFace URL in data_path when source is huggingface.
        if (
            self.data_source == "huggingface"
            and not self.hf_dataset_name
            and looks_like_hf_dataset_url(self.data_path)
        ):
            parsed_name = parse_hf_dataset_name(self.data_path)
            if parsed_name:
                self.hf_dataset_name = parsed_name

        # ---- Foundation model settings ----
        self.foundation_model_name = str(model_args.foundation_model_name)
        self.foundation_model_source = str(model_args.foundation_model_source)
        self.foundation_model_trust_remote_code = bool(model_args.foundation_model_trust_remote_code)

        # ---- Prompter settings ----
        self.prompter_type = "basic"
        self.prompt_template_name = ""
        self.prompter = None
        self.chat_normalizer = ChatDatasetNormalizer()
        self.dataset_loader = DatasetLoader(
            logger,
            data_source=self.data_source,
            hf_dataset_name=self.hf_dataset_name,
            hf_dataset_config=self.hf_dataset_config,
            hf_dataset_split=self.hf_dataset_split,
            hf_data_files=self.hf_data_files,
            prefer_ms_for_malay=bool(data_args.prefer_ms_for_malay),
            filter_column=self.dataset_filter_column,
            filter_value=self.dataset_filter_value,
            data_indices_path=self.data_indices_path,
        )

        if hasattr(args, "prompter_args"):
            prompter_args = args.prompter_args
            if hasattr(prompter_args, "prompter_type"):
                self.prompter_type = prompter_args.prompter_type
            if self.prompter_type == "template" and hasattr(prompter_args, "prompt_template_name"):
                self.prompt_template_name = prompter_args.prompt_template_name
            self.prompter = get_prompter(
                prompter_type=self.prompter_type,
                template_name=self.prompt_template_name,
                verbose=verbose,
            )
            if self.prompter_type == "template":
                logger.info(f"Using {self.prompter_type} prompter with template: {self.prompt_template_name}")
            else:
                logger.info(f"Using {self.prompter_type} prompter")
        else:
            logger.warning("No prompter_args provided - using default basic prompter")
            self.prompter = get_prompter(verbose=verbose)

        # ---- Tokenizer settings ----
        # ``chat_format`` is only consumed by inference helpers when reloading
        # a pretrained LoRA via ``lora_name``; for normal training the
        # tokenizer's own chat template is used.
        self.use_pretrained_tokenizer = False
        self.chat_format = None
        if hasattr(model_args, "tokenizer_settings"):
            tok_settings = model_args.tokenizer_settings
            if hasattr(tok_settings, "use_pretrained_tokenizer"):
                self.use_pretrained_tokenizer = tok_settings.use_pretrained_tokenizer
            if hasattr(tok_settings, "chat_format"):
                self.chat_format = tok_settings.chat_format
            if self.chat_format:
                logger.info(
                    f"tokenizer_settings.chat_format='{self.chat_format}' "
                    "(only consumed when reloading a pretrained LoRA via lora_name)"
                )

        # ---- Training hyper-parameters ----
        train_args = args.train_args
        self.train_batch_size = train_args.proposer_train_batch_size
        self.train_micro_batch_size = train_args.proposer_train_micro_batch_size
        self.num_epochs = train_args.proposer_num_epochs
        self.learning_rate = train_args.proposer_learning_rate
        self.eval_split_ratio = train_args.proposer_train_eval_split_ratio
        self.group_by_length = train_args.proposer_train_group_by_length
        self.optimizer_name = train_args.proposer_train_optimizer_name
        self.lr_scheduler_type = train_args.proposer_train_lr_scheduler_type
        self.warmup_steps = train_args.proposer_train_warmup_steps
        self.weight_decay = train_args.proposer_train_weight_decay
        self.block_size = train_args.block_size
        self.cutoff_len = train_args.cutoff_len
        self.federated_optimizer_name = train_args.federated_optimizer_name

        # ---- Evaluation params ----
        self.voter_val_set_size = args.evaluation_args.voter_val_set_size
        self.global_eval_micro_batch_size = int(args.evaluation_args.global_eval_micro_batch_size)
        if self.global_eval_micro_batch_size < 1:
            self.global_eval_micro_batch_size = 1

        # ---- Tracking / output params ----
        tracking_args = args.tracking_args
        self.output_root = tracking_args.output_root
        self.checkpoint_save_dir = tracking_args.finetune_adapter_checkpoint_save_dir
        self.gradient_checkpointing = tracking_args.proposer_train_gradient_checkpointing
        self.logging_steps = tracking_args.proposer_train_logging_steps
        self.model_save_steps = tracking_args.proposer_model_save_steps
        self.save_total_limit = tracking_args.save_total_limit

        os.makedirs(self.output_root, exist_ok=True)
        os.makedirs(self.checkpoint_save_dir, exist_ok=True)

        # ---- Derived training settings ----
        self.gradient_accumulation_steps = max(
            1, self.train_batch_size // self.train_micro_batch_size
        )

        # ---- LoRA / adapter config ----
        finetune_adapter = model_args.finetune_adapter
        lora_r = model_args.lora_r
        lora_alpha = model_args.lora_alpha
        lora_dropout = model_args.lora_dropout
        lora_target_modules = list(model_args.lora_target_modules or [])
        resume_adapter_file = model_args.resume_adapter_file
        # ``lora_include_lm_head`` defaults to False to follow the QLoRA
        # convention (Dettmers et al. 2023) of training LoRA on
        # attention/MLP projections only.
        lora_include_lm_head = bool(getattr(model_args, "lora_include_lm_head", False))
        self.lora_config: LoraConfig | None = None
        self.finetune_adapter = finetune_adapter

        logger.info(f"Fine-tune adapter: {finetune_adapter}")
        logger.info(f"GPU micro-batch size: {self.train_micro_batch_size}")
        logger.info(f"Gradient accumulation steps: {self.gradient_accumulation_steps}")

        # ---- Device setup ----
        self.device_manager = DeviceManager()
        device_override = model_args.device_map or model_args.device
        device_map, self.ddp, _, _is_apple_silicon = self.device_manager.setup_device(
            self.foundation_model_name,
            self.train_batch_size,
            self.train_micro_batch_size,
            device_override=device_override,
        )

        # Force device_map for single-GPU k-bit training to avoid placement errors.
        if not self.ddp and torch.cuda.is_available() and finetune_adapter in {"lora", "qlora"}:
            current_device = torch.cuda.current_device()
            desired_device = self._parse_desired_cuda_device(device_map, current_device)
            if desired_device is not None and desired_device != current_device:
                logger.warning(
                    f"device_map requested cuda:{desired_device} but trainer uses "
                    f"cuda:{current_device}. Falling back to the trainer's device."
                )
            if desired_device is not None:
                device_map = {"": current_device}
                logger.info(f"Using device_map for k-bit training: {device_map}")

        # ---- MLX flag ----
        # prefer_mlx defaults to True so Apple Silicon nodes can auto-accelerate
        # without requiring per-config device_map changes.
        prefer_mlx = bool(getattr(args.common_args, "prefer_mlx", True))
        self.use_mlx = should_enable_mlx_runtime(
            str(device_map),
            prefer_mlx=prefer_mlx,
            allow_mps_alias=True,
            require_apple_silicon=True,
        )

        # MLX path supports the LoRA workflow only; QLoRA 4-bit quantization
        # requires bitsandbytes/PyTorch and is downgraded to LoRA here.
        if self.use_mlx and finetune_adapter == "qlora":
            logger.warning(
                "MLX backend selected with finetune_adapter='qlora'. "
                "Switching to 'lora' because QLoRA 4-bit is not supported on MLX."
            )
            finetune_adapter = "lora"
            self.finetune_adapter = "lora"

        if self.use_mlx:
            logger.info("Apple Silicon detected - will use MLX acceleration if available.")

        # ---- Model loading ----
        bnb_4bit_cpu_offload = bool(model_args.bnb_4bit_cpu_offload)
        self.model_loader = ModelLoader(
            model_name=self.foundation_model_name,
            finetune_adapter=finetune_adapter,
            device_map=device_map,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=lora_target_modules,
            verbose=verbose,
            ddp=self.ddp,
            use_mlx=self.use_mlx,
            resume_adapter_file=resume_adapter_file if resume_adapter_file != "" else None,
            use_pretrained_tokenizer=self.use_pretrained_tokenizer,
            chat_format=self.chat_format,
            foundation_model_trust_remote_code=self.foundation_model_trust_remote_code,
            bnb_4bit_cpu_offload=bnb_4bit_cpu_offload,
            lora_include_lm_head=lora_include_lm_head,
        )
        self.model, self.lora_config = self.model_loader.load_model()
        self.tokenizer = self.model_loader.get_tokenizer()

        # ---- Dataset preparation ----
        self.train_dataset, self.eval_dataset = self.init_dataset(self.data_path)

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _parse_desired_cuda_device(device_map, current_device: int) -> int | None:
        """
        Extract the desired CUDA device index from a device_map value.

        Args:
            device_map: A string or dict device mapping.
            current_device: The currently active CUDA device index.

        Returns:
            The desired device index, or None if it cannot be determined.
        """
        if isinstance(device_map, dict):
            raw = device_map.get("")
            if isinstance(raw, int):
                return raw
            if isinstance(raw, str):
                if raw == "cuda":
                    return 0
                if raw.startswith("cuda:"):
                    try:
                        return int(raw.split(":", 1)[1])
                    except ValueError:
                        return None
        elif isinstance(device_map, str):
            if device_map in {"auto", "cuda"}:
                return current_device
            if device_map.startswith("cuda:"):
                try:
                    return int(device_map.split(":", 1)[1])
                except ValueError:
                    return None
        return None

    def _extract_chat_from_messages(self, example) -> dict | None:
        """Extract single-turn chat from a messages-style example."""
        return self.chat_normalizer.extract_single_turn(example)

    # -------------------------------------------------------------------------
    # Dataset preparation
    # -------------------------------------------------------------------------

    def generate_and_tokenize_prompt(self, example):
        """
        Format and tokenise a single data-point.

        Handles both chat-style (system/user/assistant) and instruction-style
        (instruction/input/output) formats.

        Args:
            example: A dict-like row from the dataset.

        Returns:
            A dict with ``input_ids`` and ``labels`` keys.
        """
        if "input_ids" in example and "labels" in example:
            return example

        if not isinstance(example, dict):
            try:
                example = dict(example)
            except Exception:
                logger.warning(f"Unrecognised dataset row type: {type(example)}")
                return {"input_ids": [], "labels": []}

        pair = build_prompt_and_full_text(
            example,
            prompter=self.prompter,
            chat_normalizer=self.chat_normalizer,
            tokenizer=self.tokenizer,
        )
        if pair is None:
            logger.warning(f"Empty / unrecognised data point: {example}")
            return {"input_ids": [], "labels": []}

        prompt, full = pair
        try:
            return tokenize_and_build_labels(
                example,
                tokenizer=self.tokenizer,
                prompt=prompt,
                full=full,
                block_size=self.block_size,
            )
        except Exception as exc:
            logger.error(f"Tokenisation error: {exc}")
            return {"input_ids": [], "labels": []}

    def init_dataset(self, dataset_path: str):
        """
        Load, split, and tokenise the dataset.

        Creates a global train / eval split using ``eval_split_ratio``
        and applies tokenisation so every sample contains only ``input_ids``
        and ``labels``.

        Args:
            dataset_path: Path to the dataset (local path or HF identifier).

        Returns:
            A ``(train_dataset, eval_dataset)`` tuple.
        """
        logger.info("Preparing the local training and validation dataset")

        hf_name = self.hf_dataset_name or parse_hf_dataset_name(dataset_path)
        data = self.dataset_loader.load(dataset_path, hf_name=hf_name)

        # Global train / eval split
        ratio = float(self.eval_split_ratio or 0)
        if 0.0 < ratio < 1.0:
            split = data.train_test_split(test_size=ratio, shuffle=True)
            train_ds, eval_ds = split["train"].shuffle(), split["test"].shuffle()
            logger.info(
                f"Split dataset ({ratio:.0%}): "
                f"{len(train_ds)} train, {len(eval_ds)} validation samples"
            )
        else:
            train_ds, eval_ds = data.shuffle(), None
            logger.info(f"Using all {len(train_ds)} samples for training (no validation split)")

        try:
            tok = self.tokenizer
            prompter = self.prompter
            chat_norm = self.chat_normalizer
            block_size = self.block_size

            def tokenize_fn(ex):
                return tokenize_example_row(
                    ex,
                    tokenizer=tok,
                    prompter=prompter,
                    chat_normalizer=chat_norm,
                    block_size=block_size,
                )

            logger.info(f"Tokenising train dataset ({len(train_ds)} samples) ...")
            train_ds = train_ds.map(
                tokenize_fn,
                remove_columns=train_ds.column_names,
                desc="Tokenising train dataset",
            )
            # Drop samples that are unusable for SFT, in two senses:
            #   * empty ``input_ids``  — the example produced no tokens at all.
            #   * all-masked labels    — every position is ``-100``, which
            #     happens when the prompt template alone fills ``block_size``
            #     and the response gets fully truncated. Such samples produce
            #     a NaN loss in PyTorch (mean of an empty CE) and a 0 loss in
            #     the MLX path, both of which silently corrupt training /
            #     evaluation metrics, so they are filtered out before reaching
            #     the trainer.
            def _is_usable(example):
                input_ids = example.get("input_ids") or []
                if not input_ids:
                    return False
                labels = example.get("labels")
                if labels is None:
                    return True
                # Keep the example only when at least one position is unmasked.
                return any(lbl != -100 for lbl in labels)

            train_ds = train_ds.filter(
                _is_usable,
                desc="Filtering empty / fully-masked train samples",
            )

            if eval_ds is not None:
                logger.info(f"Tokenising validation dataset ({len(eval_ds)} samples) ...")
                eval_ds = eval_ds.map(
                    tokenize_fn,
                    remove_columns=eval_ds.column_names,
                    desc="Tokenising validation dataset",
                )
                eval_ds = eval_ds.filter(
                    _is_usable,
                    desc="Filtering empty / fully-masked validation samples",
                )
        except Exception as exc:
            logger.error(f"Error during dataset tokenisation: {exc}")
            raise

        logger.info(
            f"Final tokenised sizes - train: {len(train_ds)}, "
            f"eval: {len(eval_ds) if eval_ds else 0}"
        )

        if len(train_ds) > 0:
            sample = train_ds[0]
            if "input_ids" in sample and "labels" in sample:
                logger.info("Dataset processed successfully with expected format")
            else:
                logger.warning(f"Processed dataset missing expected keys. Sample keys: {list(sample.keys())}")

        return train_ds, eval_ds

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------

    def train(self, parameters: bytes | None = None, comm_round_idx: int | None = None) -> bytes:
        """
        Perform one round of local fine-tuning.

        If *parameters* is provided, loads them into the model first (these
        are the latest global adapter weights).  After training, serialises
        and returns the updated adapter parameters.

        Args:
            parameters: Serialised global adapter parameters (or None for the
                first round).
            comm_round_idx: Communication round identifier (for checkpoint
                naming).

        Returns:
            Serialised updated adapter parameters.
        """
        if comm_round_idx is None:
            comm_round_idx = int(time.time())
            logger.warning(f"comm_round_idx not provided, defaulting to timestamp: {comm_round_idx}")

        backend = "MLX" if self.use_mlx else "PyTorch"
        logger.info(
            f"train() start | comm_round={comm_round_idx} | "
            f"params_provided={parameters is not None} | "
            f"params_size={len(parameters) if parameters else 0}B | "
            f"backend={backend} | "
            f"train_samples={len(self.train_dataset) if self.train_dataset is not None else 0} | "
            f"epochs={self.num_epochs} | micro_bs={self.train_micro_batch_size} | "
            f"lr={self.learning_rate}"
        )

        with log_duration(logger, "train", comm_round=comm_round_idx, backend=backend):
            if parameters:
                logger.info("Loading global adapter parameters into the local model ...")
                if self.use_mlx:
                    self._load_mlx_parameters(parameters)
                else:
                    state_dict = deserialize_torch_state(parameters)
                    set_peft_model_state_dict(self.model, state_dict)

            self.model.train()
            train_model = self.model

            trainer = create_trainer(
                model=train_model,
                local_train_dataset=self.train_dataset,
                output_dir=self.output_root,
                model_save_steps=self.model_save_steps,
                use_mlx=self.use_mlx,
            )

            trainer.build_local_trainer(
                tokenizer=self.tokenizer,
                local_micro_batch_size=self.train_micro_batch_size,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
                local_num_epochs=self.num_epochs,
                local_learning_rate=self.learning_rate,
                logging_steps=self.logging_steps,
                optim=self.optimizer_name,
                lr_scheduler_type=self.lr_scheduler_type,
                warmup_steps=self.warmup_steps,
                weight_decay=self.weight_decay,
                save_total_limit=self.save_total_limit,
                block_size=self.block_size,
                gradient_checkpointing=self.gradient_checkpointing,
                group_by_length=self.group_by_length,
                ddp=self.ddp,
                cutoff_len=self.cutoff_len,
                eval_split_ratio=self.eval_split_ratio,
                formatting_func=self.generate_and_tokenize_prompt,
            )

            logger.info("Starting local training ...")
            trainer.initiate_local_training()
            trainer.train()
            logger.info("Local training completed - saving model ...")
            model = trainer.terminate_local_training(comm_round_idx)

            logger.info("Serialising local adapter parameters ...")
            if self.use_mlx:
                payload = self._serialize_mlx_parameters()
            else:
                payload = self._serialize_pytorch_parameters(model)

        logger.info(
            f"train() output | comm_round={comm_round_idx} | "
            f"payload_size={len(payload)}B | backend={backend}"
        )
        return payload

    # -------------------------------------------------------------------------
    # Evaluation
    # -------------------------------------------------------------------------

    def evaluate(self, parameters: bytes | None = None) -> float:
        """
        Evaluate the model on the global validation set.

        Args:
            parameters: Serialised adapter parameters to load before eval.

        Returns:
            Evaluation loss (lower is better).
        """
        if self.eval_dataset is None or len(self.eval_dataset) == 0:
            logger.warning("No evaluation dataset available - returning inf")
            return float("inf")

        backend = "MLX" if self.use_mlx else "PyTorch"
        logger.info(
            f"evaluate() start | backend={backend} | "
            f"eval_samples={len(self.eval_dataset)} | "
            f"params_provided={parameters is not None} | "
            f"params_size={len(parameters) if parameters else 0}B"
        )

        with log_duration(logger, "evaluate", backend=backend):
            if parameters is not None:
                logger.info("Loading global adapter parameters for evaluation ...")
                try:
                    if self.use_mlx:
                        self._load_mlx_parameters(parameters)
                    else:
                        state_dict = deserialize_torch_state(parameters)
                        set_peft_model_state_dict(self.model, state_dict)
                except Exception as exc:
                    logger.opt(exception=True).error(
                        f"Failed to load model parameters: {exc}"
                    )
                    raise

            if self.use_mlx:
                loss = self._evaluate_mlx()
            else:
                loss = self._evaluate_pytorch()

        logger.info(f"evaluate() result | backend={backend} | loss={loss}")
        return loss

    # -------------------------------------------------------------------------
    # Aggregation
    # -------------------------------------------------------------------------

    def aggregate(self, parameters_list: list[bytes], comm_round_idx: int | None = None) -> bytes:
        """
        Aggregate adapter parameters from multiple clients using FedAvg.

        Delegates to the shared aggregation utilities in ``templates.utils``.
        The aggregated model is also saved locally as a checkpoint.

        Args:
            parameters_list: Serialised adapter state dicts from each client.
            comm_round_idx: Communication round identifier.

        Returns:
            Serialised aggregated adapter parameters.
        """
        if comm_round_idx is None:
            comm_round_idx = int(time.time())

        backend = "MLX" if self.use_mlx else "PyTorch"
        total_input_bytes = sum(len(p) for p in parameters_list)
        logger.info(
            f"aggregate() start | comm_round={comm_round_idx} | "
            f"num_clients={len(parameters_list)} | "
            f"total_input_size={total_input_bytes}B | backend={backend}"
        )

        with log_duration(
            logger,
            "aggregate",
            comm_round=comm_round_idx,
            backend=backend,
            num_clients=len(parameters_list),
        ):
            if self.use_mlx:
                aggregated_bytes = fedavg_aggregate_numpy(parameters_list, key="lora_w")
                save_path = os.path.join(
                    self.checkpoint_save_dir,
                    f"aggregated_model_comm_round_{comm_round_idx}.npz",
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(aggregated_bytes)
                logger.info(
                    f"Aggregated MLX model saved | path={save_path} | "
                    f"size={len(aggregated_bytes)}B"
                )
                return aggregated_bytes
            # Aggregation runs on whichever torch device is actually available.
            # CPU is almost always the right choice because the aggregated
            # buffer is written straight to disk; CUDA is honoured when
            # present, with a transparent fallback if the configured GPU is
            # missing.
            device = resolve_torch_device("auto", prefer_mlx=False)
            aggregated_bytes = fedavg_aggregate_torch(parameters_list, device=device)
            save_path = os.path.join(
                self.checkpoint_save_dir,
                f"aggregated_model_comm_round_{comm_round_idx}.pt",
            )
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # ``aggregated_bytes`` is already a valid ``torch.save`` payload;
            # dump it directly to avoid redundant deserialise+serialise.
            with open(save_path, "wb") as f:
                f.write(aggregated_bytes)
            logger.info(
                f"Aggregated PyTorch model saved | path={save_path} | "
                f"size={len(aggregated_bytes)}B | aggregation_device={device}"
            )
            return aggregated_bytes

    # -------------------------------------------------------------------------
    # Model info
    # -------------------------------------------------------------------------

    def get_model_info(self) -> dict:
        """
        Return metadata about the model and LoRA configuration.

        Returns:
            A dict containing foundation model name, adapter type, LoRA
            parameters, and runtime settings.
        """
        lora_config_dict = None
        if self.lora_config is not None:
            lora_config_dict = {
                "r": self.lora_config.r,
                "lora_alpha": self.lora_config.lora_alpha,
                "lora_dropout": self.lora_config.lora_dropout,
                "target_modules": (
                    list(self.lora_config.target_modules)
                    if self.lora_config.target_modules
                    else []
                ),
                "bias": self.lora_config.bias,
                "task_type": str(self.lora_config.task_type),
            }

        return {
            "foundation_model_name": self.foundation_model_name,
            "foundation_model_source": self.foundation_model_source,
            "finetune_adapter": self.finetune_adapter,
            "lora_config": lora_config_dict,
            "block_size": self.block_size,
            "cutoff_len": self.cutoff_len,
            "use_mlx": self.use_mlx,
        }

    # -------------------------------------------------------------------------
    # Private serialisation / loading helpers
    # -------------------------------------------------------------------------

    def _load_mlx_parameters(self, parameters: bytes) -> None:
        """Load MLX LoRA parameters from bytes into the model."""
        import mlx.core as mx
        import numpy as np

        lora_w = deserialize_numpy_state(parameters, key="lora_w")

        weights_to_load: list[tuple[str, Any]] = []
        for k, v in lora_w.items():
            arr = mx.array(v) if isinstance(v, np.ndarray) else v
            weights_to_load.append((k, arr))

        self.model.load_weights(weights_to_load)
        logger.info(f"Loaded {len(weights_to_load)} MLX parameters into the model")

    def _serialize_mlx_parameters(self) -> bytes:
        """Serialise the model's trainable MLX parameters to bytes."""
        from mlx.utils import tree_flatten

        adapter_params = dict(tree_flatten(self.model.trainable_parameters()))
        result = serialize_numpy_state(adapter_params, key="lora_w")
        logger.info(f"Serialised {len(adapter_params)} MLX trainable parameters")
        return result

    def _serialize_pytorch_parameters(self, model) -> bytes:
        """Serialise LoRA adapter parameters to bytes."""
        try:
            from peft import get_peft_model_state_dict
            state_dict = get_peft_model_state_dict(model)
        except ImportError:
            logger.warning("get_peft_model_state_dict unavailable - using model.state_dict()")
            state_dict = model.state_dict()
        return serialize_torch_state(state_dict)

    # -------------------------------------------------------------------------
    # Private evaluation helpers
    # -------------------------------------------------------------------------

    def _evaluate_mlx(self) -> float:
        """Run evaluation using the MLX backend."""
        import mlx.core as mx
        import mlx.nn as mlx_nn
        import numpy as np

        logger.info("Starting MLX model evaluation ...")
        self.model.eval()

        def _compute_loss(model, inputs, targets, target_mask):
            """Cross-entropy with explicit per-token mask.

            ``target_mask`` is a ``(B, T-1)`` float32 array combining the
            padding mask and (when available) the SFT label mask, so MLX
            eval-loss is numerically comparable with the PyTorch /
            ``SFTTrainer`` evaluator that masks prompt tokens via
            ``labels[i] = -100``.
            """
            logits, _ = model(inputs)
            logits = logits.astype(mx.float32)
            ce = mlx_nn.losses.cross_entropy(logits, targets) * target_mask
            ntoks = target_mask.sum()
            ntoks_safe = mx.maximum(ntoks, 1)
            return ce.sum() / ntoks_safe, ntoks

        # Use configured eval batch size, with a reasonable cap based on dataset size
        batch_size = max(1, min(self.global_eval_micro_batch_size, len(self.eval_dataset)))
        logger.info(f"MLX eval batch size: {batch_size}")

        # Token-weighted accumulators. We sum (per-batch mean loss * ntoks)
        # across batches and divide by total tokens at the end so the final
        # number is a true token-weighted cross-entropy — directly comparable
        # to HuggingFace ``Trainer.evaluate()`` on the PyTorch path.
        weighted_loss_sum: float = 0.0
        total_tokens: int = 0
        n_eval_batches: int = 0
        indices = np.arange(len(self.eval_dataset))

        for i in range(0, len(indices), batch_size):
            try:
                batch: list[list[int]] = []
                batch_labels: list[list[int] | None] = []
                for j in range(batch_size):
                    if i + j >= len(indices):
                        break
                    item = self.eval_dataset[int(indices[i + j])]
                    if isinstance(item, dict) and "input_ids" in item:
                        tokens = item["input_ids"]
                        labels = item.get("labels")
                        if isinstance(tokens, list) and tokens:
                            if len(tokens) > self.cutoff_len:
                                tokens = tokens[: self.cutoff_len]
                                if isinstance(labels, list):
                                    labels = labels[: self.cutoff_len]
                            batch.append(tokens)
                            batch_labels.append(list(labels) if isinstance(labels, list) else None)
                            continue
                    text = item.get("text", str(item)) if isinstance(item, dict) else str(item)
                    tokens = self.tokenizer.encode(text)
                    if len(tokens) > self.cutoff_len:
                        tokens = tokens[: self.cutoff_len]
                    batch.append(tokens)
                    batch_labels.append(None)

                if not batch:
                    continue

                lengths = [len(x) for x in batch]
                max_len = max(lengths)
                if max_len < 2:
                    # Need at least 2 tokens per sequence to form an
                    # ``inputs / targets`` shifted pair. Skip degenerate
                    # batches instead of letting MLX error on a (B, 0) tensor.
                    logger.debug("MLX eval batch with max_len < 2; skipping")
                    continue
                batch_arr = np.zeros((len(batch), max_len), np.int32)
                target_mask_arr = np.zeros((len(batch), max_len - 1), np.float32)
                for j, (seq, seq_len, lbl) in enumerate(zip(batch, lengths, batch_labels)):
                    batch_arr[j, :seq_len] = seq
                    valid = max(0, seq_len - 1)
                    if lbl is None:
                        target_mask_arr[j, :valid] = 1.0
                    else:
                        for t in range(valid):
                            if t + 1 < len(lbl) and lbl[t + 1] != -100:
                                target_mask_arr[j, t] = 1.0

                inputs = mx.array(batch_arr[:, :-1])
                targets = mx.array(batch_arr[:, 1:])
                target_mask_mx = mx.array(target_mask_arr)

                loss, ntoks = _compute_loss(self.model, inputs, targets, target_mask_mx)
                # Materialise the lazy MLX graph before reading ``.item()`` so
                # nothing leaks beyond this iteration of the loop.
                mx.eval(loss, ntoks)
                ntoks_i = int(ntoks.item())
                if ntoks_i <= 0:
                    # Entire batch was prompt-only or empty after masking —
                    # contributes no real loss signal. Skipping prevents
                    # the average from being pulled to 0 by these batches.
                    logger.debug("MLX eval batch had 0 valid tokens; skipping")
                    continue
                weighted_loss_sum += float(loss.item()) * ntoks_i
                total_tokens += ntoks_i
                n_eval_batches += 1
            except Exception as exc:
                logger.error(f"Error in MLX eval batch: {exc}")
                continue

        if n_eval_batches == 0 or total_tokens == 0:
            logger.warning("No valid MLX eval batches - returning inf")
            return float("inf")

        avg_loss = weighted_loss_sum / total_tokens
        logger.info(
            f"MLX evaluation completed - loss: {avg_loss:.6f}, "
            f"batches: {n_eval_batches}, tokens: {total_tokens}"
        )
        return avg_loss

    def _evaluate_pytorch(self) -> float:
        """Run evaluation using the PyTorch / HF Trainer backend."""
        micro_bs = max(1, self.global_eval_micro_batch_size)
        # Same precision rules as training: fp16/bf16 only on CUDA,
        # fp32 elsewhere (CPU / MPS).
        cuda_available = torch.cuda.is_available()
        bf16_supported = cuda_available and torch.cuda.is_bf16_supported()
        use_bf16 = bf16_supported
        use_fp16 = cuda_available and not bf16_supported

        eval_args = SFTConfig(
            do_train=False,
            do_eval=True,
            output_dir=self.output_root,
            remove_unused_columns=False,
            max_seq_length=self.block_size,
            per_device_train_batch_size=micro_bs,
            per_device_eval_batch_size=micro_bs,
            bf16=use_bf16,
            fp16=use_fp16,
        )

        eval_trainer = SFTTrainer(
            model=self.model,
            args=eval_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            processing_class=self.tokenizer,
        )
        if hasattr(eval_trainer, "label_names"):
            eval_trainer.label_names = ["labels"]

        logger.info("Starting global adapter model evaluation ...")
        try:
            eval_result = eval_trainer.evaluate()
        except Exception as exc:
            logger.error(f"Evaluation failed: {exc}")
            raise

        eval_loss = round(eval_result.get("eval_loss", float("inf")), 6)
        logger.info(f"Global adapter model loss: {eval_loss}")
        return eval_loss
