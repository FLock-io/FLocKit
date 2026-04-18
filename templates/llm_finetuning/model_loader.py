"""
model_loader.py - Foundation model and tokenizer loading for fine-tuning.

Loads HuggingFace causal-LM foundation models with LoRA / QLoRA
adapters, optional 4-bit / 8-bit quantisation via ``bitsandbytes``, and
optional MLX acceleration on Apple Silicon. Tokenizer setup
(pad-token resolution, right-padding) is also handled here so that the
trainer receives a fully-configured tokenizer.

Key Class:
    ModelLoader                 - Load and configure a foundation model
                                  with the requested adapter strategy.

Dependencies:
    torch, transformers, peft   - Core model and adapter stack.
    trl                         - ``setup_chat_format`` for pretrained
                                  LoRA reload paths.
    bitsandbytes                - Optional, required for 4-bit / 8-bit
                                  quantised loading.
    mlx, mlx_utils              - Optional, Apple Silicon acceleration.

Notes:
    On non-Apple-Silicon hosts the MLX runtime is forcibly disabled
    (via ``TRANSFORMERS_NO_MLX`` plus targeted patches of
    ``transformers.utils`` MLX probes) to avoid hard import failures
    when an unrelated or broken ``mlx`` wheel is installed.
"""

from __future__ import annotations

import os
import warnings

import torch
from ..utils.device import is_apple_silicon, is_mlx_runtime_available

# Suppress known deprecation warnings from bitsandbytes/transformers
warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")
warnings.filterwarnings("ignore", message=".*MatMul8bitLt.*")

# On non-Apple-Silicon hosts, MLX is not part of the supported runtime path.
# If an unrelated or broken ``mlx`` package is present, Transformers may still
# attempt to touch it during internal type checks. We disable that path early.
if not is_apple_silicon():
    os.environ.setdefault("TRANSFORMERS_NO_MLX", "1")

# Extra safety for environments where ``mlx`` exists but is unusable (for example
# Linux containers with accidental wheel installs). Disable the MLX branch in
# Transformers so model loading remains stable.
if not is_apple_silicon():
    try:
        import transformers.utils.generic as _tf_generic  # type: ignore
        if hasattr(_tf_generic, "is_mlx_available"):
            _tf_generic.is_mlx_available = lambda: False  # type: ignore
    except Exception:
        pass
    try:
        import transformers.utils.import_utils as _tf_import_utils  # type: ignore
        if hasattr(_tf_import_utils, "is_mlx_available"):
            _tf_import_utils.is_mlx_available = lambda: False  # type: ignore
    except Exception:
        pass
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoConfig, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl import setup_chat_format

from flockit_logger import get_logger

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Optional backend imports
# -----------------------------------------------------------------------------

# Optional bitsandbytes import (needed for 8-bit/4-bit). Guarded to allow CPU-only or non-bnb runs.
try:
    import bitsandbytes  # noqa: F401
    BITSANDBYTES_AVAILABLE = True
except ImportError:
    BITSANDBYTES_AVAILABLE = False
    logger.warning("bitsandbytes not available. 8-bit/4-bit quantization will be disabled unless installed.")

# MLX imports are always guarded. This prevents hard import failures on systems
# that do not provide MLX shared libraries.
mlx_lora_utils = None
MLXLoRALinear = None
tree_flatten = None
try:
    # Probe the full MLX stack (native libraries + Python bindings + LoRA
    # helpers) so callers see MLX_AVAILABLE=False whenever any component
    # is broken, not just when the top-level ``mlx`` package is missing.
    from mlx.utils import tree_flatten  # type: ignore
    from .mlx_utils import utils as mlx_lora_utils
    from .mlx_utils.models import LoRALinear as MLXLoRALinear
    MLX_AVAILABLE = True
except (ImportError, OSError) as e:
    MLX_AVAILABLE = False
    # Avoid noisy warnings on non-Apple platforms / non-MLX backends.
    if is_apple_silicon():
        logger.debug(f"MLX runtime is unavailable on this host. ({e})")


# -----------------------------------------------------------------------------
# ModelLoader
# -----------------------------------------------------------------------------


class ModelLoader:
    """
    A unified model loader that handles different hardware platforms and adapters.

    This class handles the loading of models from Hugging Face, applying quantization
    where appropriate, and configuring them with LoRA (Low-Rank Adaptation) for
    efficient fine-tuning. It automatically detects Apple Silicon devices and can
    use MLX acceleration when available.
    """

    # -------------------------------------------------------------------------
    # Initialisation
    # -------------------------------------------------------------------------

    def __init__(self, model_name=None, finetune_adapter="qlora", device_map="auto",
                 lora_name=None, lora_r=16, lora_alpha=32, lora_dropout=0.05,
                 lora_target_modules=None, verbose=False, ddp=False, use_mlx=None,
                 resume_adapter_file=None, use_pretrained_tokenizer=False, chat_format=None,
                 foundation_model_trust_remote_code=True, bnb_4bit_cpu_offload=False,
                 lora_include_lm_head=False):
        """
        Initialize the ModelLoader.

        Args:
            model_name (str, optional): Name or path of the base model.
            finetune_adapter (str): Adapter type ('lora' or 'qlora').
            device_map (str): Device mapping strategy.
            lora_name (str, optional): Name of a pre-trained LoRA adapter.
            lora_r (int, optional): LoRA rank. Defaults to 16.
            lora_alpha (int, optional): LoRA alpha parameter. Defaults to 16.
            lora_dropout (float, optional): LoRA dropout rate. Defaults to 0.1.
            lora_target_modules (list, optional): List of modules to apply LoRA to.
            verbose (bool, optional): Whether to log verbose information.
            ddp (bool, optional): Whether to use DistributedDataParallel.
            use_mlx (bool, optional): Force using/not using MLX. If None, detect automatically.
            resume_adapter_file (str, optional): Path to adapter file to resume from.
            use_pretrained_tokenizer (bool, optional): Accepted for older configs;
                the loader always uses ``AutoTokenizer.from_pretrained``.
            chat_format (str, optional): Chat format to use when reloading a pretrained
                LoRA adapter (only consumed by ``_load_pretrained_lora_model``).
            lora_include_lm_head (bool, optional): Whether to also wrap ``lm_head``
                in LoRA when auto-discovering quantised linears. Defaults to ``False``
                following the QLoRA convention (Dettmers et al. 2023), which trains
                LoRA on attention/MLP projections only and leaves ``lm_head`` /
                ``embed_tokens`` frozen. Enable when explicitly required.
        """
        self.model_name = model_name
        self.finetune_adapter = finetune_adapter.lower() if finetune_adapter else "qlora"
        self.device_map = device_map
        self.lora_name = lora_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules if lora_target_modules is not None else []
        self.verbose = verbose
        self.ddp = ddp
        self.model = None
        self.tokenizer = None
        self.resume_adapter_file = resume_adapter_file
        self.foundation_model_trust_remote_code = foundation_model_trust_remote_code
        self.bnb_4bit_cpu_offload = bool(bnb_4bit_cpu_offload)

        self.use_pretrained_tokenizer = bool(use_pretrained_tokenizer)
        self.chat_format = chat_format
        self.lora_include_lm_head = bool(lora_include_lm_head)

        # Record hardware class for diagnostics and downstream decisions.
        self.is_apple_silicon = is_apple_silicon()

        # Determine whether the full MLX path should be activated.
        # ``use_mlx`` can force-enable/disable; when omitted we only auto-enable
        # for ``device_map == "mps"`` and a validated MLX runtime.
        if use_mlx is not None:
            self.use_mlx = bool(use_mlx) and MLX_AVAILABLE and is_mlx_runtime_available(
                require_apple_silicon=True
            )
        else:
            self.use_mlx = (
                MLX_AVAILABLE
                and is_mlx_runtime_available(require_apple_silicon=True)
                and device_map == "mps"
            )

        if self.use_mlx:
            logger.info("ModelLoader will use MLX for Apple Silicon acceleration")

        if model_name:
            self._setup_tokenizer()

    def _setup_tokenizer(self):
        """Set up the tokenizer for the model."""
        self.tokenizer = self.load_tokenizer()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def load_model(self):
        """
        Load and configure the model with the specified adapter.

        This method automatically detects the platform and uses the appropriate
        loading strategy (PyTorch or MLX for Apple Silicon).

        Returns:
            tuple: A tuple containing (model, lora_config).

        Raises:
            ValueError: If the adapter type is not recognized.
        """
        # Always log the key model loading decision — critical for debugging
        logger.info(
            f"Loading model: {self.model_name} "
            f"(adapter={self.finetune_adapter}, platform={'MLX/Apple Silicon' if self.use_mlx else 'PyTorch'}, "
            f"device_map={self.device_map})"
        )

        if self.use_mlx:
            return self._load_mlx_model()
        else:
            return self._load_pytorch_model()

    # -------------------------------------------------------------------------
    # PyTorch backend loaders
    # -------------------------------------------------------------------------

    def _load_pytorch_model(self):
        """
        Load a model using PyTorch with the specified adapter.

        Returns:
            tuple: A tuple containing (model, lora_config).
        """
        torch_dtype = self._pick_torch_dtype()
        if self.verbose:
            logger.info(f"Using {torch_dtype} precision for PyTorch model")
        self._set_active_cuda_device()

        if self.lora_name:
            model, lora_config = self._load_pretrained_lora_model()
        else:
            if self.finetune_adapter == "lora":
                model, lora_config = self._load_lora_model()
            elif self.finetune_adapter == "qlora":
                model, lora_config = self._load_qlora_model(torch_dtype)
            elif self.finetune_adapter in {"none", "base"}:
                model, lora_config = self._load_base_model(torch_dtype)
            else:
                raise ValueError(f"Adapter type {self.finetune_adapter} not recognized")

        if self.resume_adapter_file is not None:
            if self.verbose:
                logger.info(f"Loading pretrained adapters from {self.resume_adapter_file}")
            adapter_weights = torch.load(self.resume_adapter_file, map_location="cpu", weights_only=True)
            from peft import set_peft_model_state_dict
            set_peft_model_state_dict(model, adapter_weights)
            if self.verbose:
                logger.info(f"Successfully loaded adapter weights from {self.resume_adapter_file}")

        if self.ddp and torch.cuda.device_count() > 1:
            model.is_parallelizable = True
            model.model_parallel = True
            if self.verbose:
                logger.info(f"Model configured for distributed training across {torch.cuda.device_count()} GPUs")

        self._log_model_parameters(model)
        self.model = model
        return model, lora_config

    def _load_base_model(self, torch_dtype):
        """
        Load the base HF model without applying any LoRA/QLoRA adapters.
        Useful for pure inference hosting of the original model.
        """
        if self.verbose:
            logger.info("Loading base model (no adapter).")
        self._set_active_cuda_device()

        config = AutoConfig.from_pretrained(
            self.model_name,
            trust_remote_code=bool(self.foundation_model_trust_remote_code),
        )

        # Resolve device_map: "auto" can be too conservative with memory estimation
        # For inference, prefer explicit device placement to avoid meta device issues
        resolved_device_map = self._resolve_device_map_for_inference()

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            config=config,
            torch_dtype=torch_dtype,
            device_map=resolved_device_map,
            trust_remote_code=bool(self.foundation_model_trust_remote_code),
            low_cpu_mem_usage=False,  # Disable to avoid meta device initialization issues
        )
        return model, None

    # -------------------------------------------------------------------------
    # MLX backend loader
    # -------------------------------------------------------------------------

    def _load_mlx_model(self):
        """
        Load a model using MLX with LoRA adaptation for Apple Silicon.

        Returns:
            tuple: A tuple containing (model, lora_config).
        """
        if not MLX_AVAILABLE:
            logger.warning("MLX is not available. Falling back to PyTorch model.")
            return self._load_pytorch_model()

        if self.verbose:
            logger.info("Loading model for MLX on Apple Silicon")

        # The MLX loader expects CPU placement; the actual device is the
        # MLX runtime which is selected implicitly via ``mx.default_device``.
        original_device_map = self.device_map
        self.device_map = "cpu"

        model, _, _ = mlx_lora_utils.load(self.model_name)
        # Freeze all layers other than LoRA linears. If ``lora_target_modules``
        # is an empty list, swap the standard set of attention projections
        # (q/k/v/o) for LoRA-adapted layers on every transformer block.
        model.freeze()
        if self.lora_target_modules is not None:
            if len(self.lora_target_modules) == 0:
                for layer in model.model.layers:
                    layer.self_attn.q_proj = MLXLoRALinear.from_linear(layer.self_attn.q_proj)
                    layer.self_attn.k_proj = MLXLoRALinear.from_linear(layer.self_attn.k_proj)
                    layer.self_attn.v_proj = MLXLoRALinear.from_linear(layer.self_attn.v_proj)
                    layer.self_attn.o_proj = MLXLoRALinear.from_linear(layer.self_attn.o_proj)
                    if hasattr(layer, "block_sparse_moe"):
                        layer.block_sparse_moe.gate = MLXLoRALinear.from_linear(
                            layer.block_sparse_moe.gate
                        )
            else:
                for layer in model.model.layers:
                    for target in self.lora_target_modules:
                        proj = getattr(layer.self_attn, target)
                        setattr(layer.self_attn, target, MLXLoRALinear.from_linear(proj))
                    if hasattr(layer, "block_sparse_moe"):
                        layer.block_sparse_moe.gate = MLXLoRALinear.from_linear(
                            layer.block_sparse_moe.gate
                        )

        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.lora_target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        if self.verbose:
            logger.info("========== MLX model loaded successfully ==========")
            p = sum(v.size for _, v in tree_flatten(model.parameters())) / 10 ** 6
            logger.info(f"Total parameters {p:.3f}M")
            p = sum(v.size for _, v in tree_flatten(model.trainable_parameters())) / 10 ** 6
            logger.info(f"Trainable parameters {p:.3f}M")
            logger.info("===================================================")

        if self.resume_adapter_file is not None:
            logger.info(f"Loading pretrained adapters from {self.resume_adapter_file}")
            model.load_weights(self.resume_adapter_file, strict=False)

        self.device_map = original_device_map

        return model, lora_config

    # -------------------------------------------------------------------------
    # PEFT / adapter configuration
    # -------------------------------------------------------------------------

    def _load_pretrained_lora_model(self):
        """
        Load a model with a pre-trained LoRA adapter.

        Returns:
            tuple: A tuple containing (model, lora_config) extracted from the loaded model.
        """
        try:
            if self.verbose:
                logger.info(f"Loading base model: {self.model_name}")
            self._set_active_cuda_device()

            # Resolve device_map to avoid meta device issues
            resolved_device_map = self._resolve_device_map_for_inference()
            torch_dtype = self._pick_torch_dtype()

            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                trust_remote_code=self.foundation_model_trust_remote_code,
                device_map=resolved_device_map,
                low_cpu_mem_usage=False,
            )

            tokenizer = self.load_tokenizer()

            if self.chat_format:
                tokenizer.chat_template = self.chat_format

            model, tokenizer = setup_chat_format(model, tokenizer)

            self.tokenizer = tokenizer

            if self.verbose:
                logger.info(f"Loading LoRA adapter: {self.lora_name}")

            model = PeftModel.from_pretrained(model, self.lora_name)

            lora_config = None
            try:
                # ``peft_config`` is a dict keyed by adapter name.
                if hasattr(model, 'peft_config') and model.peft_config:
                    active_adapter = model.active_adapter if hasattr(model, 'active_adapter') else 'default'
                    if active_adapter in model.peft_config:
                        lora_config = model.peft_config[active_adapter]
                    elif model.peft_config:
                        # Fallback: take the first available config.
                        lora_config = list(model.peft_config.values())[0]

                    if self.verbose and lora_config:
                        logger.info(f"Extracted LoRA config from pretrained adapter: r={lora_config.r}, alpha={lora_config.lora_alpha}")
            except Exception as e:
                logger.warning(f"Could not extract LoRA config from pretrained model: {e}")

            if self.verbose:
                logger.info(f"Successfully loaded LoRA adapter: {self.lora_name}")

            return model, lora_config
        except Exception as e:
            logger.error(f"Error loading pretrained LoRA model: {str(e)}")
            raise

    def _load_lora_model(self):
        """
        Load a model with 8-bit quantization for LoRA fine-tuning.

        Returns:
            tuple: A tuple containing (model, lora_config).
        """
        try:
            use_8bit = BITSANDBYTES_AVAILABLE
            if not use_8bit and self.verbose:
                logger.warning("bitsandbytes is missing; falling back to full precision loading for LoRA.")

            if self.verbose:
                quant_msg = "8-bit quantization" if use_8bit else "full precision (no bitsandbytes)"
                logger.info(f"Loading model for LoRA fine-tuning with {quant_msg}: {self.model_name}")
            self._set_active_cuda_device()

            # Resolve device_map to avoid meta device issues
            resolved_device_map = self._resolve_device_map_for_inference()
            torch_dtype = self._pick_torch_dtype()

            quantization_config = None
            if use_8bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_enable_fp32_cpu_offload=self.bnb_4bit_cpu_offload,
                )

            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                quantization_config=quantization_config,
                trust_remote_code=self.foundation_model_trust_remote_code,
                device_map=resolved_device_map,
                low_cpu_mem_usage=False,
            )

            if use_8bit:
                if self.verbose:
                    logger.info("Preparing model for int8 training")
                model = prepare_model_for_kbit_training(model)

            return self._configure_peft_model(model)
        except Exception as e:
            logger.error(f"Error loading LoRA model: {str(e)}")
            raise

    def _load_qlora_model(self, torch_dtype):
        """
        Load a model with 4-bit quantization for QLoRA fine-tuning.

        Args:
            torch_dtype: Data type to use for computation.

        Returns:
            tuple: A tuple containing (model, lora_config).
        """
        try:
            if not BITSANDBYTES_AVAILABLE:
                raise RuntimeError(
                    "bitsandbytes is required for QLoRA (4-bit). Please install a CUDA-enabled bitsandbytes "
                    "and matching triton, or switch finetune_adapter to 'lora' for a CPU-only / non-bnb run."
                )
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                llm_int8_enable_fp32_cpu_offload=self.bnb_4bit_cpu_offload,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )

            # Gradient checkpointing for QLoRA is activated by
            # ``prepare_model_for_kbit_training(use_gradient_checkpointing=True)``
            # below; modern ``transformers`` releases ignore
            # ``config.gradient_checkpointing`` and only honour the
            # ``Trainer`` / ``model.gradient_checkpointing_enable()`` path.
            config = AutoConfig.from_pretrained(
                self.model_name,
                trust_remote_code=bool(self.foundation_model_trust_remote_code),
            )
            config.use_cache = False

            if self.verbose:
                logger.info(f"Loading model for QLoRA fine-tuning with 4-bit quantization: {self.model_name}")
            self._set_active_cuda_device()

            # Resolve device_map to avoid meta device issues
            resolved_device_map = self._resolve_device_map_for_inference()

            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                config=config,
                quantization_config=bnb_config,
                trust_remote_code=self.foundation_model_trust_remote_code,
                torch_dtype=torch_dtype,
                device_map=resolved_device_map,
                low_cpu_mem_usage=False,
            )

            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

            return self._configure_peft_model(model)
        except Exception as e:
            logger.error(f"Error loading QLoRA model: {str(e)}")
            raise

    def _configure_peft_model(self, model):
        """
        Configure the PEFT model with LoRA.

        Args:
            model: The base model to apply LoRA to.

        Returns:
            tuple: A tuple containing (peft_model, lora_config).
        """
        # Auto-discover linear modules if none specified.
        # ``lora_include_lm_head`` defaults to ``False`` to follow the QLoRA
        # convention of training only attention/MLP projections.
        if len(self.lora_target_modules) == 0:
            self.lora_target_modules = self._find_all_linear_names(
                model, add_lm_head=self.lora_include_lm_head
            )
            if self.verbose:
                logger.info(
                    f"Auto-discovered LoRA target modules "
                    f"(include_lm_head={self.lora_include_lm_head}): "
                    f"{self.lora_target_modules}"
                )

        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.lora_target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        if self.verbose:
            logger.info(f"Applying LoRA with rank={self.lora_r}, alpha={self.lora_alpha}, dropout={self.lora_dropout}")

        peft_model = get_peft_model(model, lora_config)

        return peft_model, lora_config

    # -------------------------------------------------------------------------
    # Device, dtype, and discovery helpers
    # -------------------------------------------------------------------------

    def _pick_torch_dtype(self) -> torch.dtype:
        """
        Choose a safe ``torch_dtype`` for loading HuggingFace weights.

        Rules:
            * CUDA with bf16 (Ampere or newer) → ``torch.bfloat16``.
            * CUDA without bf16 (older GPUs) → ``torch.float16``.
            * Apple Silicon MPS host → ``torch.float16`` (supported and halves memory).
            * CPU → ``torch.float32`` (fp16 matmul on CPU is slow and unstable).
        """
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.float16
        return torch.float32

    def _set_active_cuda_device(self) -> None:
        if not torch.cuda.is_available():
            return
        device_map = self.device_map
        cuda_idx = None
        if isinstance(device_map, dict):
            if "" in device_map and isinstance(device_map[""], int):
                cuda_idx = device_map[""]
        elif isinstance(device_map, str):
            if device_map == "cuda":
                cuda_idx = 0
            elif device_map.startswith("cuda:"):
                try:
                    cuda_idx = int(device_map.split(":", 1)[1])
                except ValueError:
                    cuda_idx = None
        if cuda_idx is not None:
            try:
                torch.cuda.set_device(cuda_idx)
                if self.verbose:
                    logger.info(f"Set active CUDA device to cuda:{cuda_idx}")
            except Exception as e:
                logger.warning(f"Failed to set CUDA device cuda:{cuda_idx}: {e}")

    def _resolve_device_map_for_inference(self):
        """
        Resolve device_map for inference to avoid meta device issues.

        When device_map="auto", accelerate may be too conservative with memory
        estimation, causing some parameters to be offloaded to CPU/meta device.
        For inference with sufficient GPU memory, we prefer explicit placement.

        Returns:
            Resolved device_map suitable for inference.
        """
        if not torch.cuda.is_available():
            return "cpu"

        # If user specified explicit device, use it
        if self.device_map and self.device_map not in ("auto", "balanced", "balanced_low_0", "sequential"):
            return self.device_map

        # For "auto" mode, check if we have enough GPU memory for single-GPU placement
        # This avoids the conservative multi-device splitting that causes meta device issues
        if self.device_map == "auto":
            try:
                # Get current GPU's free memory
                gpu_idx = torch.cuda.current_device()
                free_mem = torch.cuda.get_device_properties(gpu_idx).total_memory
                allocated = torch.cuda.memory_allocated(gpu_idx)
                available = free_mem - allocated

                # Heuristic: if enough GPU memory available, force single GPU placement.
                # 20 GB is a reasonable default for 7B-class models.
                _SINGLE_GPU_MEMORY_THRESHOLD_BYTES = 20 * 1024**3
                if available > _SINGLE_GPU_MEMORY_THRESHOLD_BYTES:
                    if self.verbose:
                        logger.info(f"Sufficient GPU memory ({available / 1024**3:.1f}GB available), using single GPU placement")
                    return {"": gpu_idx}  # Force all layers on single GPU
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Could not determine GPU memory, falling back to 'auto': {e}")

        return self.device_map

    def _find_all_linear_names(self, model, add_lm_head=False):
        """
        Find all 4-bit / 8-bit linear modules in the model for applying LoRA.

        Args:
            model: The model to analyze.
            add_lm_head (bool, optional): Whether to also include the
                ``lm_head`` module. Defaults to ``False`` to match the QLoRA
                convention (Dettmers et al. 2023), which trains LoRA on
                attention / MLP projections only.

        Returns:
            list: A list of module names suitable for ``LoraConfig.target_modules``.
        """
        # Scan for quantised linear layers (4-bit or 8-bit)
        lora_module_names = set()

        if not BITSANDBYTES_AVAILABLE:
            logger.warning("bitsandbytes not available - cannot auto-discover quantised layers")
        else:
            # Check both Linear4bit and Linear8bitLt
            bnb_classes = (bitsandbytes.nn.Linear4bit, bitsandbytes.nn.Linear8bitLt)
            for name, module in model.named_modules():
                if isinstance(module, bnb_classes):
                    names = name.split('.')
                    lora_module_names.add(names[0] if len(names) == 1 else names[-1])

        # Add language modeling head if requested
        if add_lm_head and "lm_head" not in lora_module_names:
            lora_module_names.add("lm_head")

        if self.verbose:
            logger.info(f"Found {len(lora_module_names)} linear modules for LoRA application")

        return list(lora_module_names)

    def _log_model_parameters(self, model):
        """
        Log information about model parameters.

        Args:
            model: The model to analyze.
        """
        if self.verbose:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            percentage = 100 * trainable_params / total_params if total_params > 0 else 0

            logger.info(f"Total parameters: {total_params:,}")
            logger.info(f"Trainable parameters: {trainable_params:,} ({percentage:.2f}%)")
            logger.info("Model loaded and configured successfully")

    # -------------------------------------------------------------------------
    # Tokenizer
    # -------------------------------------------------------------------------

    def get_tokenizer(self):
        """
        Get the tokenizer associated with the model.

        Returns:
            The tokenizer instance or None if not loaded.
        """
        return self.tokenizer

    def load_tokenizer(self):
        """
        Load the tokenizer for the model via ``AutoTokenizer.from_pretrained``.

        Returns:
            AutoTokenizer: The loaded tokenizer.
        """
        try:
            if self.verbose:
                logger.info(
                    f"Loading tokenizer from: {self.model_name} "
                    f"(chat_format={self.chat_format})"
                )

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=self.foundation_model_trust_remote_code,
            )

            if tokenizer.pad_token is None:
                if tokenizer.eos_token is not None:
                    tokenizer.pad_token = tokenizer.eos_token
                    logger.info(f"No pad_token found; using eos_token '{tokenizer.eos_token}' as pad_token")
                else:
                    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
                    logger.warning("No pad_token or eos_token found; added synthetic '[PAD]' token")

            # SFTTrainer requires right-padding to align labels with the
            # shifted causal-LM target sequence.
            tokenizer.padding_side = "right"

            logger.info(
                f"Tokenizer loaded: vocab_size={tokenizer.vocab_size}, "
                f"pad_token='{tokenizer.pad_token}', padding_side={tokenizer.padding_side}"
            )

            return tokenizer
        except Exception as e:
            logger.opt(exception=True).error(
                f"Failed to load tokenizer for model '{self.model_name}': {e}"
            )
            raise RuntimeError(f"Failed to load tokenizer: {e}") from e
