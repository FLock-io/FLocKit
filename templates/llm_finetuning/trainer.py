"""
trainer.py - PyTorch LoRA-adapter trainer for LLM fine-tuning.

Wraps HuggingFace TRL's ``SFTTrainer`` for local LoRA-adapter training
within a single federated learning round. The trainer assumes the dataset
has already been tokenised and (optionally) train/eval-split upstream in
``FLockModelLLMFinetune.init_dataset``.

Key Class:
    Trainer                     - Manage local training, checkpoint saving,
                                  and adapter extraction for one FL round.

Dependencies:
    torch, peft, trl            - Training stack.
    flockit_logger              - Centralised project logging.
"""

from __future__ import annotations

import os

import torch
from peft import get_peft_model_state_dict
from trl import SFTConfig, SFTTrainer

from flockit_logger import get_logger

logger = get_logger(__name__)


class Trainer:
    """
    Trainer class for LoRA-adapter fine-tuning, with automatic train/evaluation split.
    """
    def __init__(self,
                 model: torch.nn.Module,
                 local_train_dataset,
                 output_dir: str,
                 model_save_steps: int = 40):
        self.model = model
        self.output_dir = output_dir
        self.local_output_dir = self._get_local_output_dir("local_trainer_saved", "local_output")
        self.local_train_dataset = local_train_dataset
        self.model_save_steps = model_save_steps
        self.local_trainer = None
        self.train_args = None
        self.adapter_state_dict = None

        logger.info("Using PyTorch for training")
        os.makedirs(self.local_output_dir, exist_ok=True)
        logger.info(f"Trainer initialized with output directory: {self.local_output_dir}")

    def _get_local_output_dir(self, *subdirs) -> str:
        path = os.path.join(self.output_dir, *subdirs)
        return path

    def build_local_trainer(self,
                            tokenizer,
                            local_micro_batch_size: int,
                            gradient_accumulation_steps: int,
                            local_num_epochs: int,
                            local_learning_rate: float,
                            logging_steps: int,
                            optim: str,
                            lr_scheduler_type: str,
                            warmup_steps: int,
                            weight_decay: float,
                            save_total_limit: int,
                            block_size: int,
                            gradient_checkpointing: bool,
                            group_by_length: bool,
                            ddp: bool,
                            formatting_func=None,
                            eval_split_ratio: float = 0.1,
                            eval_micro_batch_size: int | None = None,
                            **kwargs):
        # Determine training precision. HuggingFace ``Trainer`` only accepts
        # ``bf16``/``fp16`` on CUDA (and bf16 additionally requires Ampere or
        # newer). CPU / MPS runs must use fp32: enabling ``fp16=True`` on
        # those hosts raises ``ValueError: fp16 mixed precision requires a
        # GPU`` on recent ``transformers`` releases.
        cuda_available = torch.cuda.is_available()
        bf16_supported = cuda_available and torch.cuda.is_bf16_supported()
        use_bf16 = bf16_supported
        use_fp16 = cuda_available and not bf16_supported
        logger.info(
            f"Mixed precision: bf16={use_bf16}, fp16={use_fp16} "
            f"(cuda_available={cuda_available})"
        )

        # The dataset is already train/eval-split in ``init_dataset`` — the
        # trainer is fed only the pre-split train dataset.
        train_ds = self.local_train_dataset
        eval_ds = None
        do_eval = False

        self.train_args = SFTConfig(
            do_train=True,
            do_eval=do_eval,
            output_dir=self.local_output_dir,
            dataloader_drop_last=False,
            save_strategy="steps",
            save_steps=self.model_save_steps,
            save_total_limit=save_total_limit,
            logging_strategy="steps",
            logging_steps=logging_steps,
            # evaluation_strategy="steps",
            eval_steps=logging_steps if do_eval else None,
            num_train_epochs=local_num_epochs,
            per_device_train_batch_size=local_micro_batch_size,
            per_device_eval_batch_size=eval_micro_batch_size if eval_micro_batch_size else local_micro_batch_size,
            optim=optim,
            learning_rate=local_learning_rate,
            lr_scheduler_type=lr_scheduler_type,
            warmup_steps=warmup_steps,
            gradient_accumulation_steps=gradient_accumulation_steps,
            gradient_checkpointing=gradient_checkpointing,
            weight_decay=weight_decay,
            bf16=use_bf16,
            fp16=use_fp16,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to="none",
            # load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            # dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            max_seq_length=block_size,
        )

        logger.info(f"Creating SFTTrainer with block size: {block_size}")

        self.local_trainer = SFTTrainer(
            model=self.model,
            args=self.train_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            # formatting_func is handled by the tokenized dataset, not the trainer.
        )
        # Some TRL versions don't accept `label_names` in the constructor; set it post-init when available.
        if hasattr(self.local_trainer, "label_names"):
            self.local_trainer.label_names = ["labels"]
        logger.info("Trainer successfully built")

    def initiate_local_training(self):
        if self.local_trainer is None:
            raise ValueError("Trainer not built. Call build_local_trainer first.")
        self.model.config.use_cache = False
        logger.info("Model cache disabled for training")
        logger.info("Local training initiated")

    def train(self):
        if self.local_trainer is None:
            raise ValueError("Trainer not built. Call build_local_trainer first.")
        logger.info("Starting local training")
        self.local_trainer.train()
        logger.info("Local training completed")

    def terminate_local_training(self, comm_round_id: int) -> torch.nn.Module:
        single_output_dir = self._get_local_output_dir(str(comm_round_id), "local_output")
        os.makedirs(single_output_dir, exist_ok=True)
        model_path = os.path.join(single_output_dir, "pytorch_local_model_lora.bin")
        try:
            # ``get_peft_model_state_dict`` extracts only the LoRA adapter
            # weights (not the frozen base model) and reads the live
            # parameters off the trained module.
            state_dict = get_peft_model_state_dict(self.model)
            torch.save(state_dict, model_path)
            logger.info(f"Model weights saved to {model_path}")
        except Exception as e:
            raise IOError(f"Failed to save the model weights: {e}")
        return self.model
