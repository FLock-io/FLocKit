"""
mlx_trainer.py - MLX-based LoRA trainer for Apple Silicon (M1/M2/M3).

LoRA-only fine-tuning trainer built on top of Apple's MLX framework.
Designed as a drop-in replacement for the PyTorch ``Trainer`` so the
federated learning lifecycle (build / initiate / train / terminate) is
identical across backends.

Behaviour highlights:
    * Gradient accumulation over ``gradient_accumulation_steps`` micro
      batches before stepping the optimizer, matching the effective batch
      size of the PyTorch path.
    * Per-token target mask combining padding and SFT label masks so the
      MLX cross-entropy is numerically consistent with TRL ``SFTTrainer``.
    * Checkpointing and adapter-weight saving as flat ``.npz`` payloads.

Key Class:
    MLXTrainer                  - LoRA fine-tuning trainer for MLX.

Dependencies:
    mlx, mlx.nn, mlx.optimizers - MLX runtime and training primitives.
    numpy                       - Batch assembly and indexing.
"""

import os
import time
import json
from typing import Any

from mlx.utils import tree_flatten
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optimizers
import numpy as np
from flockit_logger import get_logger

logger = get_logger(__name__)

class MLXTrainer:
    """
    MLX-based Trainer for finetuning LLMs on Apple Silicon (M1/M2/M3) chips.
    """

    # -------------------------------------------------------------------------
    # Initialisation
    # -------------------------------------------------------------------------

    def __init__(
        self,
        model,
        train_dataset,
        output_dir: str,
        model_save_steps: int = 50,
        mlx_dtype: str = "float16",

    ):
        """
        Initialize MLX Trainer for LoRA finetuning.

        Args:
            model: MLX model with LoRA already applied
            train_dataset: Training dataset
            output_dir: Directory to save outputs and checkpoints
            model_save_steps: Number of steps between saving checkpoints
            mlx_dtype: MLX data type to use ("float16" or "float32")
        """
        self.model = model
        self.tokenizer = None  # Will be set in build_local_trainer
        self.train_dataset = train_dataset
        self.output_dir = output_dir
        self.local_output_dir = self._get_local_output_dir("local_trainer_saved", "local_output")
        self.model_save_steps = model_save_steps

        if mlx_dtype == "float16":
            self.mx_dtype = mx.float16
        else:
            self.mx_dtype = mx.float32

        os.makedirs(self.local_output_dir, exist_ok=True)

        # ---- Training state ----
        self.step = 0
        self.epoch = 0
        self.train_loss = 0.0
        self.best_loss = float('inf')
        self.local_trainer = None  # Compatibility with Trainer interface
        self.train_args = None  # Compatibility with Trainer interface
        self.adapter_state_dict = None  # Compatibility with Trainer interface

        logger.info("Using MLX for training on Apple Silicon")
        logger.info(f"MLXTrainer initialized with output directory: {self.local_output_dir}")

    def _get_local_output_dir(self, *subdirs) -> str:
        """
        Helper method to construct output directories.

        Args:
            *subdirs: Subdirectory components to join with the base output directory.

        Returns:
            str: The complete path to the output directory.
        """
        path = os.path.join(self.output_dir, *subdirs)
        return path

    # -------------------------------------------------------------------------
    # Public API (Trainer-compatible lifecycle)
    # -------------------------------------------------------------------------

    def build_local_trainer(self, tokenizer,
                                local_micro_batch_size: int = 4,
                                local_num_epochs: int = 3,
                                local_learning_rate: float = 5e-5,
                                gradient_accumulation_steps: int = 1,
                                cutoff_len: int = 512,
                                weight_decay: float = 0.01,
                                optim: str = "adamw",
                                logging_steps: int = 40, **kwargs):
        """
        Build the local trainer (compatibility method with Trainer interface).

        Args:
            tokenizer: Tokenizer for the model
            local_micro_batch_size: Batch size for training
            local_num_epochs: Number of training epochs
            local_learning_rate: Learning rate for AdamW optimizer
            gradient_accumulation_steps: Number of steps to accumulate gradients
            cutoff_len: Maximum sequence length for inputs
            weight_decay: Weight decay for optimizer
            optim: Optimizer name (e.g. adamw/adam/sgd/adafactor)
            **kwargs: Additional parameters (ignored in MLX implementation)
        """
        self.tokenizer = tokenizer

        self.local_micro_batch_size = local_micro_batch_size
        self.local_num_epochs = local_num_epochs
        self.local_learning_rate = local_learning_rate
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_seq_length = cutoff_len
        self.weight_decay = weight_decay
        self.logging_steps = logging_steps
        self.optimizer_name = str(optim).strip().lower() if optim else "adamw"

        if not isinstance(self.model, nn.Module):
            logger.error(f"Model is not an MLX module. Type: {type(self.model)}")
            raise TypeError(f"Expected nn.Module but got {type(self.model)}")

        self._setup_optimizer()
        logger.info("MLX trainer successfully built")

    def initiate_local_training(self):
        """
        Prepare the model for local training (compatibility method with Trainer interface).
        """
        logger.info("MLX local training initiated")

    def terminate_local_training(self, comm_round_id: int) -> Any:
        """
        Terminate the local training and save the model weights.

        Args:
            comm_round_id (int): Communication round ID for saving the model.

        Returns:
            The trained model.
        """
        single_output_dir = self._get_local_output_dir(str(comm_round_id), "local_output")
        os.makedirs(single_output_dir, exist_ok=True)

        adapter_file = os.path.join(single_output_dir, "mlx_local_model_lora.npz")
        try:
            self.save_adapters(adapter_file)
            logger.info(f"MLX adapter weights saved to {adapter_file}")
        except Exception as e:
            raise IOError(f"Failed to save the MLX adapter weights: {e}")

        return self.model

    # -------------------------------------------------------------------------
    # Optimiser and loss setup
    # -------------------------------------------------------------------------

    def _setup_optimizer(self):
        """Set up the MLX optimizer."""
        try:
            # Trainable parameters at this point should be the LoRA adapters
            # only (the base model was frozen during model loading).
            trainable_params = self.model.trainable_parameters()
            logger.info(f"Number of trainable parameters: {len(trainable_params)}")

            name = self._normalize_optimizer_name(self.optimizer_name)
            logger.info(f"Using MLX optimizer: requested='{self.optimizer_name}', resolved='{name}'")

            if name == "adam":
                self.optimizer = optimizers.Adam(
                    learning_rate=self.local_learning_rate,
                )
            elif name == "sgd":
                self.optimizer = optimizers.SGD(
                    learning_rate=self.local_learning_rate,
                )
            elif name == "adafactor":
                adafactor_cls = getattr(optimizers, "Adafactor", None)
                if adafactor_cls is not None:
                    self.optimizer = adafactor_cls(
                        learning_rate=self.local_learning_rate,
                    )
                else:
                    logger.warning(
                        "MLX Adafactor optimizer is unavailable in this environment; "
                        "falling back to AdamW."
                    )
                    self.optimizer = optimizers.AdamW(
                        learning_rate=self.local_learning_rate,
                        weight_decay=self.weight_decay,
                    )
            else:
                self.optimizer = optimizers.AdamW(
                    learning_rate=self.local_learning_rate,
                    weight_decay=self.weight_decay,
                )

            def loss_fn(model, inputs, targets, target_mask):
                """Causal-LM cross-entropy with explicit per-token mask.

                ``target_mask`` is a ``(B, T-1)`` array that combines:
                  * padding mask (positions inside the original sequence), and
                  * SFT label mask (1 only on assistant-response positions,
                    0 on prompt and prompt-padding positions).

                Using an explicit mask is what makes the MLX path numerically
                consistent with the PyTorch / TRL ``SFTTrainer`` (which
                masks prompt tokens via ``labels[i] = -100`` and excludes
                them from the cross-entropy reduction).
                """
                logits, _ = model(inputs)
                logits = logits.astype(mx.float32)

                ce = nn.losses.cross_entropy(logits, targets) * target_mask
                ntoks = target_mask.sum()
                ntoks_safe = mx.maximum(ntoks, 1)
                ce = ce.sum() / ntoks_safe
                return ce, ntoks

            self.loss_and_grad_fn = nn.value_and_grad(self.model, loss_fn)

            # ``mx.compile`` is left disabled here: enabling it has been
            # observed to introduce numerical instability with LoRA training
            # on several model architectures.

        except Exception as e:
            logger.error(f"Failed to set up MLX optimizer: {e}")
            raise

    @staticmethod
    def _normalize_optimizer_name(name: str) -> str:
        normalized = (name or "").strip().lower()
        aliases = {
            "paged_adamw_8bit": "adamw",
            "adamw_8bit": "adamw",
            "adamw": "adamw",
            "adam": "adam",
            "sgd": "sgd",
            "adafactor": "adafactor",
        }
        return aliases.get(normalized, "adamw")

    # -------------------------------------------------------------------------
    # Batch iteration
    # -------------------------------------------------------------------------

    def iterate_batches(self, dset, tokenizer, batch_size, train=False):
        """Process dataset into batches for training or evaluation.

        Each yielded batch is a 4-tuple ``(inputs, targets, lengths, target_mask)``
        of MLX arrays:

          * ``inputs``      shape ``(B, T-1)`` — input ids shifted by one
          * ``targets``     shape ``(B, T-1)`` — next-token ids
          * ``lengths``     shape ``(B,)``     — original (un-padded) lengths
          * ``target_mask`` shape ``(B, T-1)`` — float32 mask combining padding
            mask AND the SFT label mask (1 on assistant-response positions, 0
            elsewhere). Required for SFT to avoid training on prompt tokens.

        Handles different dataset formats:
        - Dictionary items with 'input_ids' and 'labels' fields (preferred — SFT)
        - Dictionary items with 'text' field
        - String items
        - Other formats (with conversion to string)

        Args:
            dset: Dataset to process
            tokenizer: Tokenizer to use
            batch_size: Batch size
            train: Whether this is for training (if True, shuffle data)

        Yields:
            Tuple of (inputs, targets, lengths, target_mask) as MLX arrays
        """
        while True:
            indices = np.arange(len(dset))
            if train:
                indices = np.random.permutation(indices)

            if len(indices) == 0:
                logger.warning("Dataset is empty; no batches can be generated")
                break

            # Ensure at least one batch is yielded even when the dataset is
            # smaller than the configured batch size.
            effective_batch_size = min(batch_size, len(indices))
            if effective_batch_size < batch_size:
                logger.warning(
                    f"Dataset size ({len(indices)}) is smaller than batch size ({batch_size}); "
                    f"using effective_batch_size={effective_batch_size}"
                )

            for i in range(0, len(indices), effective_batch_size):
                batch: list[list[int]] = []
                # Per-item SFT label arrays aligned with batch sequences. ``None``
                # means "no SFT mask available — treat all valid tokens as targets".
                batch_labels: list[list[int] | None] = []
                for j in range(effective_batch_size):
                    if i + j >= len(indices):
                        continue

                    item = dset[int(indices[i + j])]

                    # ---- Pre-tokenized SFT path: input_ids + labels ----
                    if isinstance(item, dict) and 'input_ids' in item and 'labels' in item:
                        input_ids = item['input_ids']
                        labels = item.get('labels') or input_ids
                        if isinstance(input_ids, list) and len(input_ids) > 0:
                            encoded_text = input_ids
                            if len(encoded_text) > self.max_seq_length:
                                logger.warning(
                                    f"Truncating sequence from {len(encoded_text)} to {self.max_seq_length} tokens"
                                )
                                encoded_text = encoded_text[: self.max_seq_length]
                                if isinstance(labels, list):
                                    labels = labels[: self.max_seq_length]
                            batch.append(encoded_text)
                            batch_labels.append(list(labels) if isinstance(labels, list) else None)
                            continue
                        else:
                            logger.warning(f"Skipping item with empty input_ids: {item}")
                            continue
                    # ---- Raw-text fallbacks: 'text' field, plain str, other ----
                    elif isinstance(item, dict) and 'text' in item:
                        text = item['text']
                        if not text:
                            continue
                        encoded_text = tokenizer.encode(text)
                    elif isinstance(item, str):
                        if not item:
                            continue
                        encoded_text = tokenizer.encode(item)
                    else:
                        try:
                            text = str(item)
                            encoded_text = tokenizer.encode(text)
                        except Exception as e:
                            logger.warning(f"Failed to encode item: {e}")
                            continue

                    if len(encoded_text) > self.max_seq_length:
                        logger.warning(f"Truncating sequence from {len(encoded_text)} to {self.max_seq_length} tokens")
                        encoded_text = encoded_text[:self.max_seq_length]

                    # Need at least 2 tokens to form an ``inputs / targets``
                    # shifted pair for next-token prediction.
                    if len(encoded_text) < 2:
                        logger.warning("Skipping sequence with fewer than 2 tokens")
                        continue

                    batch.append(encoded_text)
                    # No SFT label info for raw-text / string fallbacks → use length mask only.
                    batch_labels.append(None)

                if not batch:
                    continue

                lengths = [len(x) for x in batch]

                # Skip a tail batch when more than half its slots are empty;
                # those underfilled batches add a lot of padding noise without
                # contributing much signal, especially with grad accumulation.
                _MIN_BATCH_RATIO = 0.5
                if len(batch) < effective_batch_size:
                    logger.warning(
                        f"Batch size smaller than expected: {len(batch)} < {effective_batch_size}"
                    )
                    if len(batch) < int(effective_batch_size * _MIN_BATCH_RATIO):
                        continue

                max_len = max(lengths)
                if max_len < 2:
                    # We cannot form an ``inputs / targets`` shifted pair
                    # from a single-token sequence. Drop the degenerate
                    # batch instead of producing an empty (B, 0) MLX tensor.
                    logger.debug("MLX train batch with max_len < 2; skipping")
                    continue
                batch_arr = np.zeros((len(batch), max_len), np.int32)
                # Build the per-token target mask aligned with ``targets`` (B, T-1).
                # ``1.0`` = keep, ``0.0`` = ignore. We default to "all valid"
                # (length mask only) and overlay the SFT prompt-mask wherever
                # ``labels`` is available with -100 markers.
                target_mask_arr = np.zeros((len(batch), max_len - 1), np.float32)
                for j, (seq, seq_len, lbl) in enumerate(zip(batch, lengths, batch_labels)):
                    batch_arr[j, :seq_len] = seq
                    valid = max(0, seq_len - 1)
                    if lbl is None:
                        # Pure LM: every shifted target inside the original
                        # length is a valid prediction position.
                        target_mask_arr[j, :valid] = 1.0
                    else:
                        # SFT path: targets[t] corresponds to predicting
                        # token at position ``t+1``. Mask in the positions
                        # whose ``labels[t+1] != -100`` AND inside length.
                        for t in range(valid):
                            if t + 1 < len(lbl) and lbl[t + 1] != -100:
                                target_mask_arr[j, t] = 1.0

                try:
                    batch_mx = mx.array(batch_arr)
                    inputs = batch_mx[:, :-1]
                    targets = batch_mx[:, 1:]
                    lengths_mx = mx.array(lengths)
                    target_mask_mx = mx.array(target_mask_arr)

                    yield inputs, targets, lengths_mx, target_mask_mx
                except Exception as e:
                    logger.error(f"Failed to convert batch to MLX arrays: {e}")
                    continue

            if not train:
                break

    # -------------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------------

    def train(self):
        """Run the training loop with gradient accumulation.

        Behaviour designed for parity with the PyTorch / TRL ``SFTTrainer``:

          1. Gradients are accumulated over ``gradient_accumulation_steps``
             micro batches before stepping the optimizer, so the effective
             batch size is ``local_micro_batch_size * gradient_accumulation_steps``
             (matching ``proposer_train_batch_size // proposer_train_micro_batch_size``
             on the PyTorch backend).
          2. The per-token target mask emitted by ``iterate_batches`` is
             honoured (padding mask combined with the SFT label mask), so
             loss does not flow into prompt tokens.
        """
        logger.info("Starting training with MLX LoRA")
        from mlx.utils import tree_map  # local import: avoid eager import on non-mlx hosts

        model = self.model
        losses: list[float] = []
        n_tokens = 0
        accum_grads = None
        accum_loss = mx.zeros((), dtype=mx.float32)
        micro_in_step = 0
        ga = max(1, int(self.gradient_accumulation_steps))

        # Main training loop. We schedule by *optimizer steps* (consistent
        # with PyTorch ``Trainer``), so total micro-batches consumed equals
        # ``optim_steps * ga``.
        start = time.perf_counter()
        dataset_size = len(self.train_dataset) if hasattr(self.train_dataset, '__len__') else 1000
        effective_bs = max(1, self.local_micro_batch_size * ga)
        steps_per_epoch = max(1, dataset_size // effective_bs)
        total_optim_steps = self.local_num_epochs * steps_per_epoch
        logger.info(
            f"MLX training: {self.local_num_epochs} epochs × ~{steps_per_epoch} optimizer steps/epoch "
            f"= ~{total_optim_steps} optimizer steps "
            f"(micro_bs={self.local_micro_batch_size}, grad_accum={ga}, "
            f"effective_bs={effective_bs}, "
            f"~{total_optim_steps * ga} micro-batches total)"
        )
        optim_step = 0
        for batch in self.iterate_batches(
            self.train_dataset, self.tokenizer, self.local_micro_batch_size, train=True
        ):
            # Forward + backward on the micro-batch. ``loss_fn`` only uses
            # ``inputs``, ``targets`` and ``target_mask`` — ``lengths`` is
            # accepted by ``iterate_batches`` consumers (e.g. evaluation)
            # but explicitly ignored here.
            inputs, targets, _lengths, target_mask = batch
            (lvalue, toks), grad = self.loss_and_grad_fn(model, inputs, targets, target_mask)

            # Skip micro-batches that ended up with no supervised tokens
            # (entire batch was prompt-only after SFT masking, or empty after
            # padding). Those produce a pseudo-zero gradient that would still
            # consume an accumulation slot and pull the running loss to 0.
            mx.eval(toks)
            n_valid_tokens = int(toks.item())
            if n_valid_tokens <= 0:
                logger.debug("Skipping MLX micro-batch with 0 valid tokens")
                continue

            # Scale the gradient by 1/ga so the accumulated gradient is
            # mathematically equivalent to one large-batch update.
            if ga > 1:
                grad = tree_map(lambda g: g / ga, grad)

            if accum_grads is None:
                accum_grads = grad
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grad)
            accum_loss = accum_loss + lvalue
            n_tokens += n_valid_tokens
            micro_in_step += 1

            if micro_in_step < ga:
                continue

            # Step the optimizer at the accumulation boundary.
            self.optimizer.update(model, accum_grads)
            mx.eval(model.parameters(), self.optimizer.state, accum_loss)

            losses.append(float(accum_loss.item()) / ga)
            optim_step += 1
            self.step = optim_step
            accum_grads = None
            accum_loss = mx.zeros((), dtype=mx.float32)
            micro_in_step = 0

            if optim_step % self.logging_steps == 0:
                train_loss = float(np.mean(losses))
                stop = time.perf_counter()
                logger.info(
                    f"Step {optim_step}: train_loss={train_loss:.4f} "
                    f"steps/sec={self.logging_steps / max(stop - start, 1e-9):.3f} "
                    f"tokens/sec={float(n_tokens) / max(stop - start, 1e-9):.1f}"
                )
                losses = []
                n_tokens = 0
                start = time.perf_counter()

            if optim_step >= total_optim_steps:
                break

        # If the last accumulation window is partially filled, flush it so
        # we don't silently drop a few micro-batches at the end of training.
        if accum_grads is not None and micro_in_step > 0:
            scale = float(micro_in_step) / float(ga)
            accum_grads = tree_map(lambda g: g / max(scale, 1e-9), accum_grads)
            self.optimizer.update(model, accum_grads)
            mx.eval(model.parameters(), self.optimizer.state, accum_loss)
            optim_step += 1
            self.step = optim_step
            logger.info(
                f"Step {optim_step}: flushed partial accumulation window "
                f"({micro_in_step}/{ga} micro-batches)"
            )

        return model

    # -------------------------------------------------------------------------
    # Checkpointing and adapter persistence
    # -------------------------------------------------------------------------

    def _save_checkpoint(self, is_best=False):
        """Save a checkpoint of the model."""
        checkpoint_path = os.path.join(
            self.output_dir,
            f"mlx_lora_epoch{self.epoch}_step{self.step}.npz"
        )

        if is_best:
            checkpoint_path = os.path.join(self.output_dir, "mlx_lora_best.npz")

        # ``mx.savez`` only accepts a flat ``name -> array`` mapping, so the
        # nested parameter tree returned by ``trainable_parameters()`` must
        # be flattened first.
        save_params = dict(tree_flatten(self.model.trainable_parameters()))
        mx.savez(checkpoint_path, **save_params)

        metadata = {
            "step": self.step,
            "epoch": self.epoch,
            "best_loss": self.best_loss,
        }

        metadata_path = checkpoint_path.replace(".npz", "_meta.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path):
        """Load a checkpoint."""
        logger.info(f"Loading checkpoint from {checkpoint_path}")

        weights = mx.load(checkpoint_path)

        metadata_path = checkpoint_path.replace(".npz", "_meta.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
                self.step = metadata["step"]
                self.epoch = metadata["epoch"]
                self.best_loss = metadata["best_loss"]

        self.model.load_weights(list(weights.items()))

        logger.info("Checkpoint loaded successfully")

    def save_adapters(self, adapter_file: str):
        """
        Save the trained LoRA adapters to a file.

        Args:
            adapter_file: Path to save the adapter weights
        """
        adapter_params = dict(tree_flatten(self.model.trainable_parameters()))

        mx.savez(adapter_file, **adapter_params)
        logger.info(f"Saved LoRA adapter weights to {adapter_file}")

        metadata = {}

        metadata_path = adapter_file.replace(".npz", "_meta.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
