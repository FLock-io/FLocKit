"""
device.py - Hardware detection and device management for FLocKit templates.

Provides the ``DeviceManager`` class that detects available compute
resources (CUDA GPUs, Apple Silicon / MPS, CPU), configures DDP when
needed, and returns the appropriate device map for model placement. Module
level helpers expose lightweight backend-availability probes (Apple
Silicon, MLX runtime, torch MPS) that other utilities use without paying
for full ``DeviceManager`` initialisation.

Key Class:
    DeviceManager           - Detect hardware and compute device mappings.

Key Functions:
    is_apple_silicon        - Lightweight Apple Silicon detection.
    is_mlx_installed        - Check if the MLX package is importable.
    is_torch_mps_available  - Check if the PyTorch MPS backend is usable.
    is_mlx_runtime_available - Confirm MLX is installed and initialisable.
    should_enable_mlx_runtime - Decide whether MLX should be activated.
    resolve_torch_device    - Resolve a safe torch.device with fallbacks.

Dependencies:
    torch, psutil   - Compute backend probes and resource introspection.
    platform, subprocess - OS / hardware detection.
"""

from __future__ import annotations

import importlib.util
import importlib
import json
import os
import platform
import subprocess

import psutil
import torch

from flockit_logger import get_logger

logger = get_logger(__name__)


class DeviceManager:
    """
    Manages device-related operations and configurations for model training.

    This class handles device detection, resource monitoring, and configuration
    of distributed training environments.
    """

    # -------------------------------------------------------------------------
    # Construction and configuration
    # -------------------------------------------------------------------------

    def __init__(self, config_file=None):
        """
        Initialize the DeviceManager.

        Args:
            config_file (str, optional): Path to a JSON configuration file. Defaults to None.
        """
        self.config = self.load_config(config_file)
        self.check_compute_platform()
        self.is_apple_silicon = self._is_apple_silicon()

    def _is_apple_silicon(self) -> bool:
        """
        Detect whether the machine hardware is Apple Silicon.

        This delegates to the module-level helper so all runtime checks in the
        project share a single detection strategy.

        Returns:
            bool: ``True`` when running on Apple Silicon hardware, otherwise ``False``.
        """
        return is_apple_silicon()

    def load_config(self, config_file):
        """
        Load configuration from a JSON file.

        Args:
            config_file (str): Path to the configuration file.

        Returns:
            dict: Loaded configuration or empty dict if file not found.

        Raises:
            ValueError: If the file exists but is not valid JSON.
        """
        if not config_file:
            return {}

        try:
            if os.path.exists(config_file):
                with open(config_file, 'r') as file:
                    return json.load(file)
            else:
                logger.warning(f"Configuration file not found: {config_file}")
                return {}
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in configuration file: {str(e)}")
            raise ValueError(f"Configuration file contains invalid JSON: {str(e)}")

    # -------------------------------------------------------------------------
    # Compute platform inspection
    # -------------------------------------------------------------------------

    def check_compute_platform(self):
        """
        Check available compute resources and configure environment accordingly.

        This method detects CUDA devices, system memory, and specific GPU models,
        then configures the environment variables for optimal performance.
        """
        try:
            self._check_cuda_availability()
            self._check_gpu_models()
        except Exception as e:
            logger.error(f"Error during compute platform check: {str(e)}")

    def _check_cuda_availability(self):
        """
        Check CUDA availability and log device information.
        """
        if torch.cuda.is_available():
            num_devices = torch.cuda.device_count()
            logger.info(f"CUDA is available with {num_devices} device(s).")

            for i in range(num_devices):
                device_name = torch.cuda.get_device_name(i)
                device_properties = torch.cuda.get_device_properties(i)
                logger.info(f"Device {i}: {device_name}")
                logger.info(f"  Memory Allocation: {device_properties.total_memory / 1e9:.2f} GB")
                logger.info(f"  CUDA Capability: {device_properties.major}.{device_properties.minor}")
        else:
            logger.warning("CUDA is not available. Using CPU for computation.")

            cpu_model = platform.processor()
            if not cpu_model:
                # platform.processor() can return an empty string on Linux;
                # platform.machine() (e.g. "x86_64", "arm64") is always populated.
                cpu_model = platform.machine()
            logger.info(f"CPU Model: {cpu_model}")

            if self._is_apple_silicon():
                logger.info("Apple Silicon (M1/M2/M3/M4) detected. Apple MPS backend may be available.")

            total_memory = psutil.virtual_memory().total / (1024 ** 3)
            logger.info(f"Total System Memory: {total_memory:.2f} GB")

    def _check_gpu_models(self):
        """
        Check for specific GPU models and set environment variables if needed.
        """
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                check=False,
            )

            if result.returncode != 0:
                logger.warning(f"nvidia-smi not available or failed: {result.stderr.strip()}")
                return

            # RTX 4090 has known NCCL P2P/IB instability; disable both transports
            # so multi-GPU training falls back to a working path instead of hanging.
            gpu_names = result.stdout.splitlines()
            if any("4090" in name for name in gpu_names):
                os.environ["NCCL_P2P_DISABLE"] = "1"
                os.environ["NCCL_IB_DISABLE"] = "1"
                logger.warning("RTX 4090 detected. NCCL_P2P and NCCL_IB are disabled due to known compatibility issues.")

            for i, name in enumerate(gpu_names):
                logger.info(f"GPU {i}: {name.strip()}")

        except (subprocess.SubprocessError, FileNotFoundError) as e:
            logger.warning(f"Could not execute nvidia-smi: {str(e)}")

    # -------------------------------------------------------------------------
    # Device setup
    # -------------------------------------------------------------------------

    def setup_device(
        self,
        model_name,
        proposer_train_batch_size,
        proposer_train_micro_batch_size,
        device_override=None,
    ):
        """
        Set up the device and DDP (Distributed Data Parallel) settings based on model and training parameters.

        Args:
            model_name (str): The name of the model, used to determine special
                hardware-specific conditions (e.g. NCCL incompatibility).
            proposer_train_batch_size (int): The total batch size for training.
            proposer_train_micro_batch_size (int): The micro batch size per
                forward / backward step; used to compute gradient accumulation.
            device_override (str | dict | None): Optional explicit device
                selection coming from the config. Accepts values like
                ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"``,
                or a ``device_map`` dict for multi-GPU placement.

        Returns:
            tuple: ``(device_map, ddp, gradient_accumulation_steps, is_apple_silicon)``
                where:
                    - ``device_map`` (str | dict): Mapping of modules to devices.
                    - ``ddp`` (bool): Whether Distributed Data Parallel is enabled.
                    - ``gradient_accumulation_steps`` (int): Adjusted grad-accum steps.
                    - ``is_apple_silicon`` (bool): Whether the host is Apple Silicon.
        """
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        ddp = world_size > 1

        def _parse_cuda_index(s: str):
            if not s:
                return None
            if s == "cuda":
                return 0
            if s.startswith("cuda:"):
                try:
                    return int(s.split(":", 1)[1])
                except ValueError:
                    return None
            return None

        # Allow explicit override from config (e.g., "cuda:0", "cpu", "auto")
        if device_override:
            if isinstance(device_override, str):
                device_override = device_override.strip()

            if ddp:
                if isinstance(device_override, dict):
                    device_map = device_override
                else:
                    local_rank = int(os.environ.get("LOCAL_RANK", 0))
                    logger.warning(
                        "DDP is enabled; ignoring device override and using local rank mapping."
                    )
                    device_map = {"": local_rank}
                gradient_accumulation_steps = max(
                    1, proposer_train_batch_size // proposer_train_micro_batch_size
                )
                logger.info(
                    f"Device setup complete (override): device_map={device_map}, ddp={ddp}, "
                    f"gradient_accumulation_steps={gradient_accumulation_steps}"
                )
                return device_map, ddp, gradient_accumulation_steps, self._is_apple_silicon()

            if isinstance(device_override, str) and device_override.lower() == "auto":
                device_override = None
            else:
                device_map = device_override
                if isinstance(device_map, str) and device_map.startswith("cuda") and not torch.cuda.is_available():
                    logger.warning("CUDA override requested but CUDA is not available. Falling back to CPU.")
                    device_map = "cpu"
                if isinstance(device_map, str) and device_map == "mps" and not self._is_apple_silicon():
                    logger.warning("MPS override requested but Apple Silicon not detected. Falling back to CPU.")
                    device_map = "cpu"
                if isinstance(device_map, str):
                    cuda_idx = _parse_cuda_index(device_map)
                    if cuda_idx is not None:
                        if torch.cuda.is_available():
                            count = torch.cuda.device_count()
                            if cuda_idx >= count:
                                logger.warning(
                                    f"Requested CUDA device {cuda_idx} but only {count} device(s) available; "
                                    "falling back to cuda:0."
                                )
                                cuda_idx = 0
                        device_map = {"": cuda_idx}
                gradient_accumulation_steps = max(
                    1, proposer_train_batch_size // proposer_train_micro_batch_size
                )
                logger.info(
                    f"Device setup complete (override): device_map={device_map}, ddp={ddp}, "
                    f"gradient_accumulation_steps={gradient_accumulation_steps}"
                )
                return device_map, ddp, gradient_accumulation_steps, self._is_apple_silicon()

        if not torch.cuda.is_available():
            grad_accum_steps = max(1, proposer_train_batch_size // proposer_train_micro_batch_size)
            if self._is_apple_silicon():
                logger.info("CUDA not available, but Apple Silicon detected. Using Apple MPS backend.")
                return "mps", False, grad_accum_steps, True
            else:
                logger.warning("CUDA not available, using CPU. This may be slow for large models.")
                return "cpu", False, grad_accum_steps, False

        # Some model architectures cannot use NCCL safely (multi-GPU comm
        # failures, OOM during shard placement). The config's
        # ``models_without_nccl`` list pins them to a single GPU explicitly.
        models_without_nccl = self.config.get("models_without_nccl", [])
        if any(keyword in model_name.lower() for keyword in models_without_nccl):
            device_map = "cuda:0"
            logger.info(f"Model {model_name} matches a pattern that requires specific device mapping: {device_map}")
        else:
            device_map = "auto"
            logger.info(f"Using automatic device mapping for model {model_name}")

        gradient_accumulation_steps = max(1, proposer_train_batch_size // proposer_train_micro_batch_size)

        if ddp:
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            device_map = {"": local_rank}
            gradient_accumulation_steps = max(1, gradient_accumulation_steps // world_size)
            logger.info(f"DDP enabled with world size {world_size}, local rank {local_rank}")
        else:
            # For single-GPU setups, prefer explicit device_map to avoid 4-bit/8-bit placement errors.
            if isinstance(device_map, str) and torch.cuda.device_count() == 1:
                cuda_idx = _parse_cuda_index(device_map) if device_map != "auto" else 0
                if cuda_idx is not None:
                    device_map = {"": cuda_idx}
                    logger.info(f"Using explicit device_map for single GPU: {device_map}")

        logger.info(f"Device setup complete: device_map={device_map}, ddp={ddp}, "
                   f"gradient_accumulation_steps={gradient_accumulation_steps}")

        return device_map, ddp, gradient_accumulation_steps, False


# -----------------------------------------------------------------------------
# Backend availability probes
# -----------------------------------------------------------------------------

def is_apple_silicon() -> bool:
    """
    Detect Apple Silicon hardware in a lightweight and robust way.

    Detection order:
        1. Fast path: ``platform.system() == "Darwin"`` and ``platform.machine()``
           reports an ARM architecture (``arm64`` / ``aarch64``).
        2. Fallback path for translated processes (for example Rosetta):
           query ``sysctl hw.optional.arm64`` and treat ``1`` as Apple Silicon
           hardware.

    The function intentionally avoids constructing ``DeviceManager`` because that
    would trigger extra probing (CUDA logs, nvidia-smi calls, etc.) that is not
    needed for a simple hardware check.

    Returns:
        bool: ``True`` if the host hardware is Apple Silicon, otherwise ``False``.
    """
    if platform.system() != "Darwin":
        return False

    machine = (platform.machine() or "").strip().lower()
    if machine.startswith("arm") or machine == "aarch64":
        return True

    # Fallback for translated x86_64 processes running on Apple Silicon.
    # On Intel Macs this value is expected to be "0"; on Apple Silicon it is "1".
    try:
        result = subprocess.run(
            ["sysctl", "-in", "hw.optional.arm64"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0 and result.stdout.strip() == "1"
    except Exception:
        return False


def is_mlx_installed() -> bool:
    """
    Check whether the top-level ``mlx`` package can be discovered by Python.

    This function only checks installation visibility (module spec discovery).
    It does not validate runtime usability. For runtime readiness, use
    :func:`is_mlx_runtime_available`.

    Returns:
        bool: ``True`` if ``mlx`` can be imported, otherwise ``False``.
    """
    return importlib.util.find_spec("mlx") is not None


def is_torch_mps_available() -> bool:
    """
    Return True when PyTorch MPS backend is available.
    """
    return bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps is not None
        and torch.backends.mps.is_available()
    )


def is_mlx_runtime_available(*, require_apple_silicon: bool = True) -> bool:
    """
    Determine whether MLX is usable for model training in this process.

    Validation steps:
        1. Optionally enforce Apple Silicon hardware.
        2. Verify that the ``mlx`` package is discoverable.
        3. Import ``mlx.core``.
        4. Confirm the runtime can expose a default device.

    Args:
        require_apple_silicon: If ``True`` (default), returns ``False`` on
            non-Apple-Silicon hosts even when ``mlx`` is importable.

    Returns:
        bool: ``True`` only when MLX is both installed and runtime-initializable.
    """
    if require_apple_silicon and not is_apple_silicon():
        logger.debug("MLX runtime unavailable: Apple Silicon is required but not detected.")
        return False
    if not is_mlx_installed():
        logger.debug("MLX runtime unavailable: 'mlx' package is not installed.")
        return False
    try:
        mx = importlib.import_module("mlx.core")
        default_device = getattr(mx, "default_device", None)
        if not callable(default_device):
            logger.debug("MLX runtime unavailable: mlx.core.default_device is missing.")
            return False
        _ = default_device()
        return True
    except Exception as exc:
        logger.debug(f"MLX runtime initialization failed: {exc}")
        return False


# -----------------------------------------------------------------------------
# Device resolution
# -----------------------------------------------------------------------------

def should_enable_mlx_runtime(
    device_cfg: str | None = "auto",
    *,
    prefer_mlx: bool = False,
    allow_mps_alias: bool = False,
    require_apple_silicon: bool = True,
) -> bool:
    """
    Decide whether MLX should be activated for the current run.

    Rules:
      1. Explicit ``cpu`` / ``cuda`` selections are respected and never rewritten to MLX.
      2. ``auto`` may select MLX only when ``prefer_mlx`` is enabled.
      3. Explicit ``mlx`` always requests MLX.
      4. ``mps`` can optionally act as an MLX alias for backward compatibility.

    Args:
        device_cfg: Requested device string from config, such as ``auto``,
            ``cpu``, ``cuda:0``, ``mps``, or ``mlx``.
        prefer_mlx: Whether ``auto`` mode should prefer MLX when available.
        allow_mps_alias: Whether explicit ``mps`` should be interpreted as
            requesting MLX. This is kept only for backward compatibility in the
            LLM template path.
        require_apple_silicon: Passed through to
            :func:`is_mlx_runtime_available`.

    Returns:
        bool: ``True`` when the MLX runtime should be used.
    """
    requested = str(device_cfg or "auto").strip().lower()

    if requested == "mlx":
        return is_mlx_runtime_available(require_apple_silicon=require_apple_silicon)

    if allow_mps_alias and requested == "mps":
        return is_mlx_runtime_available(require_apple_silicon=require_apple_silicon)

    if requested not in {"", "auto"}:
        return False

    if not prefer_mlx:
        return False

    return is_mlx_runtime_available(require_apple_silicon=require_apple_silicon)


def resolve_torch_device(
    device_cfg: str | None = "auto",
    *,
    prefer_mlx: bool = False,
) -> torch.device:
    """
    Resolve a safe torch device with MLX-aware preference and graceful fallbacks.

    Resolution order:
      1. Explicit device if valid and available (with CUDA index validated
         against ``torch.cuda.device_count()`` to avoid deferred ``.to()`` failures).
      2. CUDA when available.
      3. MPS when available (prioritised when ``prefer_mlx`` is True on Apple Silicon).
      4. CPU fallback.

    Unknown / unsupported values (for example ``"mlx"`` when MLX is not the
    active backend, or a typo such as ``"gpu"``) fall back to auto resolution
    instead of crashing the caller at tensor-placement time.

    Args:
        device_cfg: User-requested device string (``"auto"``, ``"cpu"``,
            ``"cuda"``, ``"cuda:0"``, ``"mps"``, ...). ``None`` is treated as ``"auto"``.
        prefer_mlx: When ``True`` and running on Apple Silicon with MLX
            installed, MPS becomes the preferred non-CUDA device. This flag
            does not enable the MLX backend itself — use
            :func:`should_enable_mlx_runtime` for that decision.

    Returns:
        A concrete :class:`torch.device` that is guaranteed to accept
        ``tensor.to(...)`` on the current host.
    """
    requested = str(device_cfg or "auto").strip().lower()

    mlx_ready = prefer_mlx and is_apple_silicon() and is_mlx_installed()

    def _mps_or_cpu(reason: str) -> torch.device:
        if is_torch_mps_available():
            logger.info(f"{reason} Using Apple MPS device.")
            return torch.device("mps")
        logger.warning(f"{reason} MPS is unavailable; falling back to CPU.")
        return torch.device("cpu")

    def _validated_cuda(requested_cuda: str) -> torch.device:
        """Validate the optional ``cuda:<idx>`` suffix against the installed GPU count."""
        if requested_cuda == "cuda":
            return torch.device("cuda:0")
        try:
            idx = int(requested_cuda.split(":", 1)[1])
        except (IndexError, ValueError):
            logger.warning(
                f"Malformed CUDA device string '{requested_cuda}'. Using cuda:0 instead."
            )
            return torch.device("cuda:0")
        count = torch.cuda.device_count()
        if idx < 0 or idx >= count:
            logger.warning(
                f"Requested {requested_cuda} but only {count} CUDA device(s) detected; "
                "falling back to cuda:0."
            )
            return torch.device("cuda:0")
        return torch.device(f"cuda:{idx}")

    if requested in {"", "auto"}:
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if mlx_ready:
            return _mps_or_cpu("CUDA unavailable.")
        if is_torch_mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested.startswith("cuda"):
        if torch.cuda.is_available():
            return _validated_cuda(requested)
        logger.warning(f"Requested device '{requested}' but CUDA is unavailable.")
        if mlx_ready or is_torch_mps_available():
            return _mps_or_cpu("CUDA request cannot be satisfied.")
        return torch.device("cpu")

    if requested == "mps":
        return _mps_or_cpu("Requested MPS device.")

    if requested == "cpu":
        return torch.device("cpu")

    # Give rarer-but-valid PyTorch backends (xpu, hip, ...) a chance; fall
    # back to auto resolution on unknown / unsupported strings (``"mlx"``,
    # ``"gpu"``, typos) so callers never observe an invalid device.
    try:
        return torch.device(requested)
    except (RuntimeError, TypeError):
        logger.warning(
            f"Unsupported torch device '{requested}'. Falling back to auto resolution."
        )
        return resolve_torch_device("auto", prefer_mlx=prefer_mlx)
