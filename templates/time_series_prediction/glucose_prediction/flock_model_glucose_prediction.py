"""
flock_model_glucose_prediction.py - FLockModel for glucose forecasting.

Implements the ``FlockModel`` interface for federated healthcare
glucose-level forecasting. Supports multiple model architectures
(``glucose_lstm``, ``glucose_lstm_attention``, ``nnpg``), per-patient data
loaders with optional data-quality validation, train/best-validation model
selection, and FedAvg aggregation. Both PyTorch (CPU/CUDA/MPS) and native
MLX (Apple Silicon) backends are supported transparently.

Public API:
    FLockModelGlucosePrediction - Federated glucose-prediction task model.

Dependencies:
    torch, numpy, pandas - Core training / data stack.
    flockit_logger       - Centralised project logging.
    templates.utils      - Shared serialisation, aggregation, optimizer factory.
"""

from __future__ import annotations

import pickle
import time
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from flock_sdk import FlockModel
from flockit_logger import get_logger
from ...utils.aggregation import fedavg_aggregate_numpy, fedavg_aggregate_torch
from ...utils.device import resolve_torch_device, should_enable_mlx_runtime
from ...utils.optimizer_factory import create_optimizer
from ...utils.serialization import (
    deserialize_numpy_state,
    deserialize_torch_state,
    serialize_numpy_state,
    serialize_torch_state,
)

from .data_utils import (
    DataConfig,
    create_data_loaders,
    extract_person_id,
    is_single_column_csv,
    load_dataset_paths,
    train_valid_test_split,
    validate_data_quality,
)
from . import mlx_backend as mlx_backend_utils
from .model_hub import get_model

logger = get_logger(__name__)


class FLockModelGlucosePrediction(FlockModel):
    """
    Enhanced Federated Learning model for glucose prediction.

    This class implements the FlockModel interface for glucose prediction tasks,
    supporting federated training and evaluation across multiple patients' data
    with improved error handling, data validation, and training procedures.
    """

    def __init__(self, args, verbose: bool = False):
        """
        Initialize the glucose prediction model.

        Args:
            args: Configuration object containing model and training parameters
            verbose: Whether to enable verbose logging
        """
        super().__init__()
        self.args = args

        self.configure_parameters(args)

        # Set up backend/device.
        prefer_mlx = bool(getattr(args.common_args, "prefer_mlx", True))
        device_cfg = str(args.model_args.device or "auto").strip().lower()
        self.use_mlx = should_enable_mlx_runtime(
            device_cfg,
            prefer_mlx=prefer_mlx,
            require_apple_silicon=True,
        )
        if self.use_mlx:
            # PyTorch tensors stay on CPU; training/eval run on MLX arrays.
            self.device = torch.device("cpu")
            logger.info("MLX backend enabled for glucose template (Apple Silicon + mlx detected).")
            try:
                mlx_backend_utils.mx.random.seed(int(args.common_args.random_seed))
            except Exception as exc:
                logger.warning(f"Failed to seed MLX RNG: {exc}")
        else:
            # Resolve a concrete torch device with graceful cross-platform
            # fallbacks (CUDA → MPS → CPU). This also rejects unsupported
            # strings like ``"mlx"`` instead of crashing later at ``.to()``.
            self.device = resolve_torch_device(device_cfg, prefer_mlx=prefer_mlx)
        logger.info(
            f"Using device/backend: {self.device} / {'MLX' if self.use_mlx else 'PyTorch'} "
            f"(requested={device_cfg!r}, prefer_mlx={prefer_mlx})"
        )

        # Initialize data configuration — all values must be defined in YAML config
        data_args = args.data_args
        self.data_config = DataConfig(
            num_previous_steps=int(data_args.num_previous_steps),
            prediction_window=int(data_args.prediction_window),
            train_ratio=float(data_args.train_ratio),
            validation_split=float(data_args.validation_split),
            normalize_para=float(data_args.normalize_para),
            use_feature_normalization=bool(data_args.use_feature_normalization),
            use_target_normalization=bool(data_args.use_target_normalization),
            enable_data_quality_validation=bool(data_args.enable_data_quality_validation),
            min_sequence_length=int(data_args.min_sequence_length),
        )

        self.input_size = 1  # Default fallback

        self.init_dataset(self.data_path)

        # Create model — architecture defaults are defined in model classes/modules.
        if self.use_mlx:
            self.model = mlx_backend_utils.create_mlx_glucose_model(
                model_name=self.model_name,
                input_size=self.input_size,
            )
        else:
            self.model = get_model(model_name=self.model_name, input_size=self.input_size)
        logger.info(f"Initialized model: {self.model_name}")

        if hasattr(self.model, 'get_model_info'):
            model_info = self.model.get_model_info()
            logger.info(f"Model details: {model_info}")
        else:
            if self.use_mlx:
                flat = mlx_backend_utils.flatten_mlx_parameters(self.model)
                total_params = int(sum(v.size for v in flat.values()))
            else:
                total_params = sum(p.numel() for p in self.model.parameters())
            logger.info(f"Model parameters: {total_params:,}")

    # -------------------------------------------------------------------------
    # Configuration
    # -------------------------------------------------------------------------
    def configure_parameters(self, args) -> None:
        """
        Configure model parameters from the provided arguments.

        Args:
            args: Configuration object containing parameters
        """
        self.data_path = args.data_args.data_path
        self.model_name = args.model_args.model_name

        train_args = args.train_args
        self.proposer_train_batch_size = train_args.proposer_train_batch_size
        self.proposer_val_batch_size = train_args.proposer_val_batch_size
        self.proposer_test_batch_size = train_args.proposer_test_batch_size
        self.proposer_num_epochs = train_args.proposer_num_epochs
        self.proposer_learning_rate = train_args.proposer_learning_rate
        self.proposer_train_optimizer_name = train_args.proposer_train_optimizer_name
        self.proposer_train_lr_scheduler_type = train_args.proposer_train_lr_scheduler_type
        self.proposer_train_weight_decay = train_args.proposer_train_weight_decay
        self.federated_optimizer_name = train_args.federated_optimizer_name
        self.grad_clip_norm = float(train_args.grad_clip_norm)
        self.lr_scheduler_gamma = float(train_args.lr_scheduler_gamma)
        self.lr_scheduler_step_ratio = float(train_args.lr_scheduler_step_ratio)

        tracking_args = args.tracking_args
        self.output_root = tracking_args.output_root
        self.checkpoint_save_dir = tracking_args.checkpoint_save_dir
        self.proposer_train_gradient_checkpointing = tracking_args.proposer_train_gradient_checkpointing
        self.proposer_train_logging_steps = tracking_args.proposer_train_logging_steps
        self.proposer_model_save_steps = tracking_args.proposer_model_save_steps

        logger.info(f"Parameters configured:\n{self}")

    def __str__(self) -> str:
        """
        Return a string representation of the model configuration.

        Returns:
            str: Model configuration as a formatted string
        """
        return (
            f"Data Path: {self.data_path}\n"
            f"Model Name: {self.model_name}\n"
            f"Proposer Train Batch Size: {self.proposer_train_batch_size}\n"
            f"Proposer Num Epochs: {self.proposer_num_epochs}\n"
            f"Proposer Learning Rate: {self.proposer_learning_rate}\n"
            f"Proposer Train Optimizer Name: {self.proposer_train_optimizer_name}\n"
            f"Proposer Train LR Scheduler Type: {self.proposer_train_lr_scheduler_type}\n"
            f"Federated Optimizer Name: {self.federated_optimizer_name}\n"
            f"Overall Output Root Path: {self.output_root}\n"
            f"Finetune Adapter Checkpoint Save Dir: {self.checkpoint_save_dir}\n"
            f"Proposer Train Gradient Checkpointing: {self.proposer_train_gradient_checkpointing}\n"
            f"Proposer Train Logging Steps: {self.proposer_train_logging_steps}\n"
            f"Proposer Model Save Steps: {self.proposer_model_save_steps}\n"
        )

    # -------------------------------------------------------------------------
    # Data loading
    # -------------------------------------------------------------------------
    def init_dataset(self, dataset_path: str) -> tuple[None, None]:
        """
        Initialize datasets from the provided path with enhanced validation.

        Args:
            dataset_path: Path to the dataset file

        Returns:
            Tuple containing train and evaluation datasets (both None in this implementation)

        Raises:
            RuntimeError: If no training or test data can be loaded
        """
        logger.debug(f"Initializing dataset from path: {dataset_path}")

        if not is_single_column_csv(dataset_path):
            logger.debug(f"{dataset_path} is not a single column CSV")
            error_msg = f"Dataset file {dataset_path} is not a valid single column CSV or contains no valid dataset paths."
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        self.dataset_paths = load_dataset_paths(dataset_path)
        logger.debug(f"Loaded {len(self.dataset_paths)} dataset paths")

        if not self.dataset_paths:
            error_msg = "No valid dataset paths found. Cannot proceed without data."
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        self.train_loaders = {}
        self.valid_loaders = {}
        self.test_loaders = {}
        self.Y_test_renorm = {}

        successful_loads = 0

        for path in self.dataset_paths:
            person_id = extract_person_id(path)
            logger.debug(f"Loading data for person {person_id} from {path}")

            try:
                loaders = self.create_loaders_for_path(path, person_id)

                if loaders[0] is not None:
                    (self.train_loaders[person_id], self.valid_loaders[person_id],
                     self.test_loaders[person_id], self.Y_test_renorm[person_id],
                     model_input_size_d1, model_input_size_d2) = loaders
                    successful_loads += 1
                    logger.info(f"Successfully loaded data for person {person_id}: "
                              f"train_loader={'not None' if self.train_loaders[person_id] else 'None'}, "
                              f"test_loader={'not None' if self.test_loaders[person_id] else 'None'}")
                else:
                    logger.warning(f"Failed to create loaders for person {person_id}")

            except Exception as e:
                logger.error(f"Error loading data for person {person_id}: {e}")
                continue

        if successful_loads == 0:
            error_msg = "No data could be loaded successfully. Cannot proceed without any valid patient data."
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        logger.info(f"Successfully loaded data for {successful_loads} out of {len(self.dataset_paths)} patients")

        valid_test_count = sum(1 for loader in self.test_loaders.values() if loader is not None)
        valid_train_count = sum(1 for loader in self.train_loaders.values() if loader is not None)

        logger.info(f"Available loaders: {valid_train_count} training, {valid_test_count} testing out of {successful_loads} total")

        if valid_train_count == 0:
            error_msg = "No valid training data loaders found! Cannot proceed without training data."
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        if valid_test_count == 0:
            error_msg = "No valid test data loaders found! Cannot proceed without test data."
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        if self.model_name.lower() == "nnpg":
            self.input_size = model_input_size_d1 * model_input_size_d2
            logger.debug(f"Using flattened input size: {self.input_size} for NNPG model")
        elif self.model_name.lower() in ["lstm", "glucose_lstm", "glucose_lstm_attention"]:
            self.input_size = model_input_size_d1
            logger.debug(f"Using feature dimension: {self.input_size} for LSTM model")
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")

        return None, None

    def create_loaders_for_path(self, path: str, person_id: str) -> tuple:
        """
        Create data loaders for a specific patient with enhanced validation.

        Args:
            path: Path to the patient's data file
            person_id: ID of the patient

        Returns:
            Tuple containing train, validation, and test loaders along with metadata
        """
        try:
            df = pd.read_csv(path, sep=',', names=['G', 'I', 'M', 'T'], dtype='float64', header=0)

            if self.data_config.enable_data_quality_validation:
                if not validate_data_quality(df.to_numpy(), person_id, config=self.data_config):
                    logger.warning(f"Data quality validation failed for person {person_id}")
                    return None, None, None, None, 0, 0
            else:
                logger.debug(f"Data quality validation disabled for person {person_id}")

            (X_train, Y_train), (X_valid, Y_valid), (X_test, Y_test) = train_valid_test_split(
                df.to_numpy(), self.data_config
            )

            return create_data_loaders(
                X_train, Y_train, X_valid, Y_valid, X_test, Y_test, person_id,
                self.proposer_train_batch_size, self.proposer_val_batch_size,
                self.proposer_test_batch_size, self.data_config, self.device
            )

        except Exception as e:
            logger.error(f"Error creating loaders for person {person_id}: {e}")
            return None, None, None, None, 0, 0

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------
    def setup_optimizer_and_criterion(self) -> tuple[torch.optim.Optimizer, nn.Module]:
        """
        Set up the optimizer and loss criterion for training.

        Uses the shared ``create_optimizer`` factory from ``templates.utils``.

        Returns:
            Tuple of (optimizer, criterion).
        """
        optimizer = create_optimizer(
            model=self.model,
            name=self.proposer_train_optimizer_name,
            lr=self.proposer_learning_rate,
            weight_decay=self.proposer_train_weight_decay,
            only_trainable=False,
        )
        criterion = nn.MSELoss()
        return optimizer, criterion

    def train(self, parameters: bytes | None = None, comm_round_idx: int | None = None) -> bytes:
        """
        Train the model using the given parameters with enhanced training loop.

        Args:
            parameters: Serialized model parameters (None for initial training)
            comm_round_idx: Communication round index

        Returns:
            bytes: Serialized trained model parameters
        """
        if self.use_mlx:
            return self._train_mlx(parameters=parameters, comm_round_idx=comm_round_idx)

        if comm_round_idx is None:
            comm_round_idx = int(time.time())

        train_start = time.perf_counter()
        logger.info(
            f"Glucose train() start | comm_round={comm_round_idx} | backend=PyTorch | "
            f"params_provided={parameters is not None} | "
            f"params_size={len(parameters) if parameters else 0}B | "
            f"epochs={self.proposer_num_epochs} | lr={self.proposer_learning_rate} | "
            f"device={self.device}"
        )

        if parameters is not None:
            try:
                state = deserialize_torch_state(parameters, device=self.device)
                self.model.load_state_dict(state)
                logger.info("Successfully loaded model parameters")
            except Exception as exc:
                logger.error(f"Error loading model parameters: {exc}")
                # Continue with current model state

        self.model.to(self.device)

        optimizer, criterion = self.setup_optimizer_and_criterion()

        scheduler = None
        if self.proposer_train_lr_scheduler_type.lower() != 'constant':
            if self.proposer_train_lr_scheduler_type.lower() == 'cosine':
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=self.proposer_num_epochs
                )
            elif self.proposer_train_lr_scheduler_type.lower() == 'step':
                scheduler = optim.lr_scheduler.StepLR(
                    optimizer,
                    step_size=max(1, int(self.proposer_num_epochs / self.lr_scheduler_step_ratio)),
                    gamma=self.lr_scheduler_gamma,
                )

        all_train_losses = []
        all_valid_losses = []

        # Variables to store the best model (state_dict only to avoid heavy deepcopy)
        best_valid_loss = float('inf')
        best_state_dict = None

        epoch_len = len(str(self.proposer_num_epochs))

        if not self.train_loaders:
            logger.error("No training data available")
            return serialize_torch_state(self.model.state_dict())

        for epoch in range(self.proposer_num_epochs):
            self.model.train()
            train_losses = []

            for person_id, train_loader in self.train_loaders.items():
                if train_loader is None:
                    continue

                logger.debug(f"Training patient {person_id}")
                for i, (X_train_batch, y_train_batch) in enumerate(train_loader):
                    optimizer.zero_grad()
                    output = self.model(X_train_batch.to(self.device))
                    label = y_train_batch.to(self.device)

                    loss = criterion(output, label)
                    loss.backward()

                    # Gradient clipping for stability (configurable via train_args.grad_clip_norm)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)

                    optimizer.step()

                    train_losses.append(loss.item())

            self.model.eval()
            valid_losses = []
            with torch.no_grad():
                for person_id, valid_loader in self.valid_loaders.items():
                    if valid_loader is None:
                        continue

                    for data, target in valid_loader:
                        output = self.model(data.to(self.device))
                        label = target.to(self.device)

                        loss = criterion(output, label)
                        valid_losses.append(loss.item())

            train_loss = np.mean(train_losses) if train_losses else float('inf')
            valid_loss = np.mean(valid_losses) if valid_losses else float('inf')
            all_train_losses.append(train_loss)
            all_valid_losses.append(valid_loss)

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                logger.debug(f"Best model updated at epoch {epoch} with validation loss {valid_loss:.5f}")

            if scheduler is not None:
                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]
                logger.debug(f"Learning rate updated to {current_lr:.6f}")

            avg_train_loss = sum(all_train_losses) / len(all_train_losses)
            avg_valid_loss = sum(all_valid_losses) / len(all_valid_losses)

            print_msg = (
                f'[{epoch:>{epoch_len}}/{self.proposer_num_epochs:>{epoch_len}}] ' +
                f'train_loss: {train_loss:.5f} ' +
                f'valid_loss: {valid_loss:.5f} ' +
                f'avg_train_loss: {avg_train_loss:.5f} ' +
                f'avg_valid_loss: {avg_valid_loss:.5f} '
            )
            if scheduler is not None:
                print_msg += f'lr: {optimizer.param_groups[0]["lr"]:.6f}'

            logger.info(print_msg)

        # Use the best model for serialisation and update self.model
        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)
            logger.info(f"Restored best model (validation loss: {best_valid_loss:.5f})")

        duration = time.perf_counter() - train_start
        logger.info(
            f"Glucose train() finished | comm_round={comm_round_idx} | "
            f"duration={duration:.3f}s | best_valid_loss={best_valid_loss:.5f} | "
            f"epochs={self.proposer_num_epochs}"
        )
        payload = serialize_torch_state(self.model.state_dict())
        logger.info(f"Glucose train() output | payload_size={len(payload)}B")
        return payload

    # -------------------------------------------------------------------------
    # Evaluation
    # -------------------------------------------------------------------------
    def evaluate(self, parameters: bytes | None = None) -> float:
        """
        Evaluate the model using the given parameters with enhanced metrics.
        In federated learning, if parameters is None (first round), use locally initialized model.

        Args:
            parameters: Serialized model parameters (can be None for first FL round)

        Returns:
            float: Average MSE loss across all test datasets

        Raises:
            RuntimeError: If evaluation cannot be performed due to critical errors.
        """
        if self.use_mlx:
            return self._evaluate_mlx(parameters=parameters)

        try:
            # Handle first round of federated learning where parameters might be None
            if parameters is None:
                logger.info("Parameters is None - using locally initialized model for evaluation (first FL round)")
                self.model.to(self.device)
                self.model.eval()
                logger.info("Using locally initialized model for first round evaluation")
            else:
                if not isinstance(parameters, bytes):
                    error_msg = f"Invalid parameters type: expected bytes, got {type(parameters)}"
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)

                if len(parameters) == 0:
                    error_msg = "Empty parameters provided - cannot evaluate without valid model parameters"
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)

                try:
                    state_dict = deserialize_torch_state(parameters, device=self.device)

                    if not isinstance(state_dict, dict) or len(state_dict) == 0:
                        error_msg = "Invalid model state dict: empty or corrupted parameters"
                        logger.error(error_msg)
                        raise RuntimeError(error_msg)

                    model_keys = set(self.model.state_dict().keys())
                    loaded_keys = set(state_dict.keys())

                    if model_keys != loaded_keys:
                        missing_keys = model_keys - loaded_keys
                        unexpected_keys = loaded_keys - model_keys
                        parts = []
                        if missing_keys:
                            parts.append(f"Missing: {missing_keys}")
                        if unexpected_keys:
                            parts.append(f"Unexpected: {unexpected_keys}")
                        warning_msg = f"State dict mismatch - {', '.join(parts)}"
                        logger.warning(warning_msg)

                    self.model.load_state_dict(state_dict, strict=False)
                    logger.info("Successfully loaded model parameters for evaluation")

                except EOFError as e:
                    error_msg = f"Parameters appear to be corrupted or truncated: {e}"
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)
                except pickle.UnpicklingError as e:
                    error_msg = f"Failed to unpickle model parameters: {e}"
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)
                except Exception as e:
                    error_msg = f"Unexpected error loading model parameters: {e}"
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)

                self.model.to(self.device)
                self.model.eval()

            if not hasattr(self, 'test_loaders') or not self.test_loaders:
                error_msg = "No test data available for evaluation - test_loaders is empty or undefined"
                logger.error(error_msg)
                raise RuntimeError("No test data available for evaluation")

            valid_test_loaders = {k: v for k, v in self.test_loaders.items() if v is not None}
            if not valid_test_loaders:
                error_msg = "No valid test data loaders available - all loaders are None"
                logger.error(error_msg)
                raise RuntimeError("No valid test data loaders available")

            logger.info(f"Evaluating model on {len(valid_test_loaders)} valid patient test datasets")

            total_loss = 0.0
            total_count = 0
            successful_evaluations = 0

            for person_id, test_loader in valid_test_loaders.items():
                try:
                    loss, count = self.evaluate_model(test_loader)

                    if not isinstance(loss, (int, float)) or not np.isfinite(loss):
                        logger.warning(f"Patient {person_id}: Invalid loss value {loss}, skipping")
                        continue

                    if count <= 0:
                        logger.warning(f"Patient {person_id}: No valid samples processed (count={count}), skipping")
                        continue

                    total_loss += loss * count
                    total_count += count
                    successful_evaluations += 1

                    logger.info(f"Patient {person_id} evaluation successful: loss={loss:.5f}, samples={count}")

                except Exception as e:
                    logger.error(f"Error evaluating patient {person_id}: {e}")
                    # Continue with other patients rather than failing completely
                    continue

            if successful_evaluations == 0:
                error_msg = "No successful evaluations completed across all patients"
                logger.error(error_msg)
                raise RuntimeError("All patient evaluations failed")

            if total_count <= 0:
                error_msg = f"No valid samples processed across all evaluations (total_count={total_count})"
                logger.error(error_msg)
                raise RuntimeError("No valid evaluation samples")

            avg_loss = total_loss / total_count

            if not np.isfinite(avg_loss):
                error_msg = f"Computed average loss is not finite: {avg_loss}"
                logger.error(error_msg)
                raise RuntimeError("Non-finite evaluation result")

            evaluation_summary = (
                f"Evaluation completed successfully: "
                f"avg_loss={avg_loss:.5f}, "
                f"total_samples={total_count}, "
                f"successful_patients={successful_evaluations}/{len(valid_test_loaders)}"
            )

            if parameters is None:
                logger.info(f"First round {evaluation_summary}")
            else:
                logger.info(f"Model {evaluation_summary}")

            return avg_loss

        except (SystemExit, KeyboardInterrupt):
            raise
        except RuntimeError as e:
            logger.error(f"Critical runtime error during evaluation: {e}")
            raise RuntimeError(f"Evaluation error: {e}")
        except Exception as e:
            logger.error(f"Unexpected error during evaluation: {e}")
            logger.error(f"Evaluation traceback: {traceback.format_exc()}")
            raise RuntimeError(f"Unexpected evaluation error: {e}")

    def evaluate_model(self, data_loader) -> tuple[float, int]:
        """
        Evaluate the model on a specific data loader with enhanced validation.

        Args:
            data_loader: DataLoader containing test data

        Returns:
            Tuple containing (average_loss, sample_count)

        Raises:
            RuntimeError: If evaluation fails for this specific data loader
        """
        if data_loader is None:
            raise RuntimeError("Data loader is None")

        criterion = nn.MSELoss(reduction='sum')
        total_loss = 0.0
        count = 0
        processed_batches = 0

        try:
            self.model.eval()

            with torch.no_grad():
                for batch_idx, (data, target) in enumerate(data_loader):
                    if data is None or target is None:
                        logger.warning(f"Skipping batch {batch_idx} with None data or target")
                        continue

                    if data.numel() == 0 or target.numel() == 0:
                        logger.warning(f"Skipping batch {batch_idx} with empty tensors")
                        continue

                    try:
                        data_device = data.to(self.device)
                        target_device = target.to(self.device)

                        if len(data_device.shape) < 2:
                            logger.warning(f"Skipping batch {batch_idx} with invalid data shape: {data_device.shape}")
                            continue

                        output = self.model(data_device)
                        loss = criterion(output, target_device).item()

                        if not np.isfinite(loss):
                            logger.warning(f"Skipping batch {batch_idx} with non-finite loss: {loss}")
                            continue

                        if loss < 0:
                            logger.warning(f"Skipping batch {batch_idx} with negative loss: {loss}")
                            continue

                        total_loss += loss
                        count += len(data)
                        processed_batches += 1

                    except RuntimeError as e:
                        if "out of memory" in str(e).lower():
                            logger.warning(f"GPU out of memory on batch {batch_idx}, skipping")
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            # MPS exposes its own allocator; clear it when available.
                            mps_backend = getattr(torch, "mps", None)
                            if mps_backend is not None and hasattr(mps_backend, "empty_cache"):
                                try:
                                    mps_backend.empty_cache()
                                except Exception:
                                    pass
                            continue
                        else:
                            logger.warning(f"Runtime error processing batch {batch_idx}: {e}")
                            continue
                    except Exception as e:
                        logger.warning(f"Error processing batch {batch_idx}: {e}")
                        continue

            if processed_batches == 0:
                raise RuntimeError("No batches were successfully processed")

            if count <= 0:
                raise RuntimeError(f"No valid samples processed (count={count})")

            avg_loss = total_loss / count

            if not np.isfinite(avg_loss):
                raise RuntimeError(f"Computed average loss is not finite: {avg_loss}")

            logger.debug(f"Model evaluation completed: {processed_batches} batches, {count} samples, avg_loss={avg_loss:.5f}")
            return avg_loss, count

        except Exception as e:
            error_msg = f"Model evaluation failed: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)

    # -------------------------------------------------------------------------
    # MLX backend
    # -------------------------------------------------------------------------
    def _serialize_mlx_parameters(self) -> bytes:
        state = mlx_backend_utils.flatten_mlx_parameters(self.model, only_trainable=False)
        return serialize_numpy_state(state, key="model_w")

    def _load_mlx_parameters(self, parameters: bytes) -> None:
        state = deserialize_numpy_state(parameters, key="model_w")
        if not isinstance(state, dict) or len(state) == 0:
            raise RuntimeError("Invalid MLX parameter payload")
        mlx_backend_utils.load_mlx_weights(self.model, state)

    def _set_mlx_learning_rate(self, optimizer, epoch_idx: int) -> None:
        scheduler = str(self.proposer_train_lr_scheduler_type or "constant").lower()
        base_lr = float(self.proposer_learning_rate)
        if scheduler == "constant":
            return

        if scheduler == "step":
            step_size = max(1, int(self.proposer_num_epochs / self.lr_scheduler_step_ratio))
            factor = int(epoch_idx // step_size)
            target_lr = base_lr * (self.lr_scheduler_gamma ** factor)
        elif scheduler == "cosine":
            progress = float(epoch_idx + 1) / max(1, float(self.proposer_num_epochs))
            target_lr = 0.5 * base_lr * (1.0 + np.cos(np.pi * progress))
        else:
            logger.warning(
                f"Unsupported MLX scheduler '{self.proposer_train_lr_scheduler_type}'. Falling back to constant."
            )
            return

        if hasattr(optimizer, "learning_rate"):
            try:
                optimizer.learning_rate = float(target_lr)
            except Exception as exc:
                logger.warning(f"Failed to update MLX learning rate to {target_lr}: {exc}")

    def _evaluate_model_mlx(self, data_loader) -> tuple[float, int]:
        if data_loader is None:
            return float("inf"), 0

        mx = mlx_backend_utils.mx
        nn_mlx = mlx_backend_utils.nn

        self.model.eval()
        total_loss = 0.0
        total_count = 0

        for data, target in data_loader:
            x = mx.array(data.detach().cpu().numpy().astype(np.float32, copy=False))
            y = mx.array(target.detach().cpu().numpy().astype(np.float32, copy=False))
            pred = self.model(x).astype(mx.float32)
            loss = nn_mlx.losses.mse_loss(pred, y.astype(mx.float32))
            batch_loss = float(mx.sum(loss).item())
            total_loss += batch_loss
            total_count += int(y.shape[0])

        if total_count <= 0:
            return float("inf"), 0
        return total_loss / total_count, total_count

    def _train_mlx(self, parameters: bytes | None, comm_round_idx: int | None) -> bytes:
        if comm_round_idx is None:
            comm_round_idx = int(time.time())

        if parameters is not None:
            try:
                self._load_mlx_parameters(parameters)
                logger.info("Loaded MLX model parameters")
            except Exception as exc:
                logger.error(f"Error loading MLX parameters: {exc}")

        if not self.train_loaders:
            logger.error("No training data available")
            return self._serialize_mlx_parameters()

        mx = mlx_backend_utils.mx
        optimizer = mlx_backend_utils.create_mlx_optimizer(
            self.proposer_train_optimizer_name,
            learning_rate=float(self.proposer_learning_rate),
            weight_decay=float(self.proposer_train_weight_decay),
        )
        loss_and_grad_fn = mlx_backend_utils.create_mse_loss_and_grad_fn(self.model)

        all_train_losses: list[float] = []
        all_valid_losses: list[float] = []
        best_valid_loss = float("inf")
        best_state = None
        epoch_len = len(str(self.proposer_num_epochs))

        for epoch in range(self.proposer_num_epochs):
            self.model.train()
            self._set_mlx_learning_rate(optimizer, epoch)
            train_losses: list[float] = []

            for person_id, train_loader in self.train_loaders.items():
                if train_loader is None:
                    continue
                logger.debug(f"MLX training patient {person_id}")

                for x_batch, y_batch in train_loader:
                    x = mx.array(x_batch.detach().cpu().numpy().astype(np.float32, copy=False))
                    y = mx.array(y_batch.detach().cpu().numpy().astype(np.float32, copy=False))

                    loss, grads = loss_and_grad_fn(self.model, x, y)
                    grads = mlx_backend_utils.maybe_clip_grads(grads, self.grad_clip_norm)
                    optimizer.update(self.model, grads)
                    mx.eval(self.model.parameters(), optimizer.state, loss)
                    train_losses.append(float(loss.item()))

            valid_losses: list[float] = []
            self.model.eval()
            for _, valid_loader in self.valid_loaders.items():
                if valid_loader is None:
                    continue
                loss, _ = self._evaluate_model_mlx(valid_loader)
                if np.isfinite(loss):
                    valid_losses.append(float(loss))

            train_loss = np.mean(train_losses) if train_losses else float("inf")
            valid_loss = np.mean(valid_losses) if valid_losses else float("inf")
            all_train_losses.append(float(train_loss))
            all_valid_losses.append(float(valid_loss))

            if valid_loss < best_valid_loss:
                best_valid_loss = float(valid_loss)
                best_state = mlx_backend_utils.flatten_mlx_parameters(self.model, only_trainable=False)

            avg_train_loss = float(np.mean(all_train_losses))
            avg_valid_loss = float(np.mean(all_valid_losses))
            logger.info(
                f"[{epoch:>{epoch_len}}/{self.proposer_num_epochs:>{epoch_len}}] "
                f"train_loss: {train_loss:.5f} valid_loss: {valid_loss:.5f} "
                f"avg_train_loss: {avg_train_loss:.5f} avg_valid_loss: {avg_valid_loss:.5f}"
            )

        if best_state is not None:
            mlx_backend_utils.load_mlx_weights(self.model, best_state)
            logger.info(f"Restored best MLX model (validation loss: {best_valid_loss:.5f})")

        logger.info(f"MLX training completed. Best validation loss: {best_valid_loss:.5f}")
        return self._serialize_mlx_parameters()

    def _evaluate_mlx(self, parameters: bytes | None = None) -> float:
        try:
            if parameters is not None:
                self._load_mlx_parameters(parameters)
                logger.info("Successfully loaded MLX model parameters for evaluation")
            else:
                logger.info("MLX evaluate(): parameters is None, using local model state")

            if not hasattr(self, "test_loaders") or not self.test_loaders:
                raise RuntimeError("No test data available for evaluation")

            valid_test_loaders = {k: v for k, v in self.test_loaders.items() if v is not None}
            if not valid_test_loaders:
                raise RuntimeError("No valid test data loaders available")

            total_loss = 0.0
            total_count = 0
            successful_evaluations = 0

            for person_id, test_loader in valid_test_loaders.items():
                try:
                    loss, count = self._evaluate_model_mlx(test_loader)
                    if not np.isfinite(loss) or count <= 0:
                        logger.warning(f"MLX evaluate skip person {person_id}: loss={loss}, count={count}")
                        continue
                    total_loss += float(loss) * int(count)
                    total_count += int(count)
                    successful_evaluations += 1
                    logger.info(f"MLX patient {person_id} evaluation: loss={loss:.5f}, samples={count}")
                except Exception as exc:
                    logger.error(f"MLX evaluation error for patient {person_id}: {exc}")

            if successful_evaluations == 0 or total_count <= 0:
                raise RuntimeError("No successful MLX evaluations completed")

            avg_loss = total_loss / total_count
            if not np.isfinite(avg_loss):
                raise RuntimeError(f"Non-finite MLX evaluation result: {avg_loss}")

            logger.info(
                f"MLX evaluation completed: avg_loss={avg_loss:.5f}, "
                f"total_samples={total_count}, successful_patients={successful_evaluations}/{len(valid_test_loaders)}"
            )
            return float(avg_loss)
        except Exception as exc:
            raise RuntimeError(f"MLX evaluation error: {exc}") from exc

    # -------------------------------------------------------------------------
    # Aggregation
    # -------------------------------------------------------------------------
    def aggregate(self, parameters_list: list[bytes], comm_round_idx: int | None = None) -> bytes:
        """
        Aggregate model parameters from multiple clients using FedAvg.

        Delegates to the shared ``fedavg_aggregate_torch`` utility.

        Args:
            parameters_list: Serialised state dicts from each client.
            comm_round_idx: Communication round identifier.

        Returns:
            Serialised aggregated model parameters.
        """
        if not parameters_list:
            logger.warning("Empty parameters list - returning current model state")
            if self.use_mlx:
                return self._serialize_mlx_parameters()
            return serialize_torch_state(self.model.state_dict())

        if len(parameters_list) == 1:
            logger.info("Single client parameters - returning without aggregation")
            return parameters_list[0]

        backend = "MLX" if self.use_mlx else "PyTorch"
        total_input_bytes = sum(len(p) for p in parameters_list)
        logger.info(
            f"Glucose aggregate() start | backend={backend} | "
            f"comm_round={comm_round_idx if comm_round_idx is not None else 'n/a'} | "
            f"num_clients={len(parameters_list)} | "
            f"total_input_size={total_input_bytes}B"
        )
        agg_start = time.perf_counter()
        if self.use_mlx:
            payload = fedavg_aggregate_numpy(parameters_list, key="model_w")
        else:
            payload = fedavg_aggregate_torch(parameters_list, device=self.device)
        duration = time.perf_counter() - agg_start
        logger.info(
            f"Glucose aggregate() finished | backend={backend} | "
            f"duration={duration:.3f}s | payload_size={len(payload)}B"
        )
        return payload
