"""
flock_model_fedgcn.py - FLockModel implementation for federated GCN.

Implements the ``FlockModel`` interface for federated Graph Convolutional
Networks (FedGCN). Each client loads its own complete graph dataset, performs
local node-classification training, and exchanges model weights via plain
FedAvg. Both PyTorch (CPU/CUDA/MPS) and native MLX (Apple Silicon) backends
are supported transparently.

Public API:
    FLockModelFedGCN - Federated GCN task model (FlockModel API).

Dependencies:
    torch                - Model training and graph ops.
    flockit_logger       - Centralised project logging.
    templates.utils      - Shared aggregation, serialisation, optimizer factory.
"""

from __future__ import annotations

import os
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from flock_sdk import FlockModel
from flockit_logger import get_logger, log_duration
from ...utils.aggregation import fedavg_aggregate_numpy, fedavg_aggregate_torch
from ...utils.device import resolve_torch_device, should_enable_mlx_runtime
from ...utils.optimizer_factory import create_optimizer
from ...utils.serialization import (
    deserialize_numpy_state,
    deserialize_torch_state,
    serialize_numpy_state,
    serialize_torch_state,
)

from .data_utils import load_graph_data
from . import mlx_backend as mlx_backend_utils
from .model.simple_gcn import create_gcn_model

logger = get_logger(__name__)


class FLockModelFedGCN(FlockModel):
    """
    Federated Graph Convolutional Network implementation.

    This class implements the FlockModel interface for federated GCN training,
    supporting distributed graph learning across multiple clients while preserving
    data privacy. Each client loads its own complete dataset file.

    Key Features:
    - Node classification on distributed graph data
    - Privacy-preserving federated learning
    - Automatic dimension inference from dataset
    - Support for multiple GCN architectures
    """

    def __init__(self, args, verbose: bool = False):
        """
        Initialize the FedGCN model with configuration and setup.

        Args:
            args: Configuration object containing model and training parameters
            verbose: Whether to enable verbose logging and detailed output
        """
        super().__init__()
        self.args = args
        self.verbose = verbose

        self.configure_parameters(args)
        # Optionally seed all RNGs for reproducibility
        if self.enable_seed:
            self._set_seed(self.random_seed)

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
            logger.info("MLX backend enabled for FedGCN template (Apple Silicon + mlx detected).")
        else:
            # Resolve a concrete torch device with graceful cross-platform
            # fallbacks (CUDA → MPS → CPU). This also rejects unsupported
            # strings like ``"mlx"`` instead of crashing later at ``.to()``.
            self.device = resolve_torch_device(device_cfg, prefer_mlx=prefer_mlx)
        logger.info(
            f"Using device/backend: {self.device} / {'MLX' if self.use_mlx else 'PyTorch'} "
            f"(requested={device_cfg!r}, prefer_mlx={prefer_mlx})"
        )

        # Model will be initialized after dataset loading (when dimensions are known)
        self.model = None
        self.optimizer = None
        self.num_nodes = None
        self.num_features = None
        self.num_classes = None

        self.graph_data = None
        self._mlx_graph_cache = None

        self.training_stats = {
            'epochs_trained': 0,
            'total_loss': 0.0,
            'best_val_acc': 0.0,
            'local_updates': 0
        }

        self.init_dataset(self.data_path)

        logger.info("FedGCN model initialized successfully")

    # -------------------------------------------------------------------------
    # Configuration
    # -------------------------------------------------------------------------

    def configure_parameters(self, args) -> None:
        """
        Configure model parameters from the provided arguments.

        Args:
            args: Configuration object containing parameters
        """
        # Common / seed parameters — all values must be defined in YAML config
        common_args = args.common_args
        self.random_seed = int(common_args.random_seed)
        self.enable_seed = bool(common_args.enable_seed)

        self.data_path = args.data_args.data_path

        # Model selection (architecture defaults are defined in model class itself)
        model_args = args.model_args
        self.model_name = model_args.model_name

        train_args = args.train_args
        self.proposer_num_epochs = train_args.proposer_num_epochs
        self.proposer_learning_rate = train_args.proposer_learning_rate
        self.proposer_train_optimizer_name = train_args.proposer_train_optimizer_name
        self.proposer_train_weight_decay = float(train_args.proposer_train_weight_decay)
        self.federated_optimizer_name = train_args.federated_optimizer_name

        evaluation_args = args.evaluation_args
        self.eval_metric = str(evaluation_args.eval_metric)

        tracking_args = args.tracking_args
        self.output_root = tracking_args.output_root
        self.checkpoint_save_dir = tracking_args.checkpoint_save_dir
        self.proposer_train_logging_steps = int(tracking_args.proposer_train_logging_steps)
        self.proposer_model_save_steps = int(tracking_args.proposer_model_save_steps)

        logger.info(f"Parameters configured for FedGCN model:\n{self}")

    def _set_seed(self, seed: int) -> None:
        """Seed Python, NumPy, and PyTorch for reproducibility."""
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            if self.use_mlx:
                mlx_backend_utils.mx.random.seed(seed)
            # Ensure deterministic behavior where possible
            torch.use_deterministic_algorithms(False)
        except Exception as e:
            logger.warning(f"Failed to set full deterministic seed due to: {e}")

    def __str__(self) -> str:
        """
        Return a string representation of the model configuration.

        Returns:
            str: Model configuration as a formatted string
        """
        return (
            f"Data Path: {self.data_path}\n"
            f"Model Name: {self.model_name}\n"
            f"Learning Rate: {self.proposer_learning_rate}\n"
            f"Optimizer: {self.proposer_train_optimizer_name}\n"
            f"Train Epochs (per call): {self.proposer_num_epochs}\n"
            f"Federated Optimizer: {self.federated_optimizer_name}"
        )

    # -------------------------------------------------------------------------
    # Model initialisation
    # -------------------------------------------------------------------------

    def _initialize_model(self) -> None:
        """Initialize model and optimizer after dataset dimensions are known."""
        if self.num_features is None or self.num_classes is None:
            raise RuntimeError("Cannot initialize model before dataset dimensions are known")

        # Update config with actual dimensions if not provided
        # Respect explicitly provided num_classes to ensure global consistency
        if not hasattr(self.args.data_args, 'num_features'):
            self.args.data_args.num_features = self.num_features
        if not hasattr(self.args.data_args, 'num_classes') or self.args.data_args.num_classes is None:
            self.args.data_args.num_classes = self.num_classes

        # Create the GCN model (architecture defaults are in model classes/modules).
        if self.use_mlx:
            self.model = mlx_backend_utils.create_mlx_gcn_model(
                input_dim=self.num_features,
                hidden_dim=16,
                output_dim=self.args.data_args.num_classes,
            )
        else:
            self.model = create_gcn_model(
                input_dim=self.num_features,
                hidden_dim=16,
                output_dim=self.args.data_args.num_classes,
            )
            self.model = self.model.to(self.device)

        self._create_optimizer()

        logger.info(f"Model initialized: {self.num_features} -> {self.model.hidden_dim} -> {self.num_classes}")
        if self.use_mlx:
            flat = mlx_backend_utils.flatten_mlx_parameters(self.model)
            total_params = int(sum(v.size for v in flat.values()))
        else:
            total_params = int(sum(p.numel() for p in self.model.parameters()))
        logger.info(f"Total parameters: {total_params:,}")

    def _create_optimizer(self) -> None:
        """Create optimizer for the model using the shared optimizer factory."""
        if self.model is None:
            raise RuntimeError("Model must be initialised before creating optimizer")

        if self.use_mlx:
            self.optimizer = mlx_backend_utils.create_mlx_optimizer(
                self.proposer_train_optimizer_name,
                learning_rate=float(self.proposer_learning_rate),
                weight_decay=float(self.proposer_train_weight_decay),
            )
        else:
            self.optimizer = create_optimizer(
                model=self.model,
                name=self.proposer_train_optimizer_name,
                lr=self.proposer_learning_rate,
                weight_decay=self.proposer_train_weight_decay,
                only_trainable=False,
            )

    # -------------------------------------------------------------------------
    # Dataset preparation
    # -------------------------------------------------------------------------

    def init_dataset(self, dataset_path: str) -> tuple[Any, Any]:
        """
        Initialize dataset for this client.

        Args:
            dataset_path: Path to the dataset file to load

        Returns:
            Tuple of (train_dataset, eval_dataset) - for compatibility with framework
        """
        try:
            logger.info(f"Initializing dataset from: {dataset_path}")

            if not dataset_path:
                raise ValueError("dataset_path must be provided to load dataset")

            self.graph_data = load_graph_data(self.args, dataset_path)

            tensor_keys = ['features', 'adjacency', 'labels', 'train_mask', 'val_mask', 'test_mask']
            for key in tensor_keys:
                if key in self.graph_data:
                    self.graph_data[key] = self.graph_data[key].to(self.device)

            self._mlx_graph_cache = None
            if self.use_mlx:
                mx = mlx_backend_utils.mx
                self._mlx_graph_cache = {
                    key: mx.array(self.graph_data[key].detach().cpu().numpy())
                    for key in tensor_keys
                    if key in self.graph_data
                }

            self.num_nodes = self.graph_data['num_nodes']
            self.num_features = self.graph_data['num_features']
            self.num_classes = self.graph_data['num_classes']

            num_train = self.graph_data['train_mask'].sum().item()
            num_val = self.graph_data['val_mask'].sum().item()
            num_test = self.graph_data['test_mask'].sum().item()

            logger.info("Dataset summary:")
            logger.info(f"  Nodes: {self.num_nodes} ({num_train} train, {num_val} val, {num_test} test)")
            logger.info(f"  Features: {self.num_features}, Classes: {self.num_classes}")

            self._initialize_model()

            logger.info("Dataset initialization completed successfully")

            # Return datasets for compatibility (actual data is in self.graph_data)
            return self.graph_data, self.graph_data

        except Exception as e:
            logger.error(f"Failed to initialize dataset: {str(e)}")
            raise RuntimeError(f"Dataset initialization failed: {str(e)}") from e

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------

    def train(self, parameters: bytes | None = None, comm_round_idx: int | None = None) -> bytes:
        """
        Handles the training process of the model, including loading parameters, training locally,
        and preparing the trained model parameters to be sent back.

        Args:
            parameters: Global model parameters from server (if any)
            comm_round_idx: Communication round index

        Returns:
            Serialized local model parameters after training
        """
        if self.use_mlx:
            return self._train_mlx(parameters=parameters, comm_round_idx=comm_round_idx)

        if comm_round_idx is None:
            comm_round_idx = int(time.time())
            logger.warning(f"comm_round_idx not provided, defaulting to timestamp: {comm_round_idx}")

        train_nodes = (
            int(self.graph_data['train_mask'].sum().item())
            if self.graph_data is not None else None
        )
        logger.info(
            f"FedGCN train() start | comm_round={comm_round_idx} | backend=PyTorch | "
            f"params_provided={parameters is not None} | "
            f"params_size={len(parameters) if parameters else 0}B | "
            f"epochs={self.proposer_num_epochs} | "
            f"train_nodes={train_nodes if train_nodes is not None else 'N/A'} | "
            f"device={self.device}"
        )

        if self.model is None:
            raise RuntimeError("Model not initialized. Call init_dataset() first.")

        with log_duration(
            logger,
            "FedGCN train",
            comm_round=comm_round_idx,
            backend="PyTorch",
        ):
            if parameters is not None:
                logger.info("Loading latest global model parameters into the local model...")
                self._load_parameters(parameters)

            self.model.train()

            total_loss = 0.0
            logger.info(f"Initiating local training | epochs={self.proposer_num_epochs}")

            for epoch in range(self.proposer_num_epochs):
                self.optimizer.zero_grad()

                output = self.model(self.graph_data['features'], self.graph_data['adjacency'])

                loss = F.cross_entropy(output[self.graph_data['train_mask']],
                                     self.graph_data['labels'][self.graph_data['train_mask']])

                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

                if self.verbose and (epoch + 1) % self.proposer_train_logging_steps == 0:
                    logger.debug(f"Epoch {epoch + 1}/{self.proposer_num_epochs} | loss={loss.item():.4f}")

            self.training_stats['epochs_trained'] += self.proposer_num_epochs
            self.training_stats['total_loss'] += total_loss
            self.training_stats['local_updates'] += 1

            avg_loss = total_loss / max(1, self.proposer_num_epochs)
            logger.info(
                f"Local training completed | avg_loss={avg_loss:.4f} | "
                f"total_epochs_ever={self.training_stats['epochs_trained']}"
            )

            payload = self._serialize_parameters()
        logger.info(
            f"FedGCN train() output | comm_round={comm_round_idx} | "
            f"payload_size={len(payload)}B"
        )
        return payload

    # -------------------------------------------------------------------------
    # Evaluation
    # -------------------------------------------------------------------------

    def evaluate(self, parameters: bytes | None = None) -> float:
        """
        Evaluate the model using the provided parameters on test set.

        Args:
            parameters: Model parameters to load before evaluation (if any)

        Returns:
            Average test loss as evaluation metric
        """
        if self.use_mlx:
            return self._evaluate_mlx(parameters=parameters)

        if self.model is None:
            raise RuntimeError("Model not initialized. Call init_dataset() first.")

        test_mask_size = (
            int(self.graph_data['test_mask'].sum().item())
            if self.graph_data is not None else None
        )
        logger.info(
            f"FedGCN evaluate() start | backend=PyTorch | "
            f"params_provided={parameters is not None} | "
            f"test_nodes={test_mask_size if test_mask_size is not None else 'N/A'} | "
            f"device={self.device}"
        )
        with log_duration(logger, "FedGCN evaluate", backend="PyTorch"):
            if parameters is not None:
                logger.info("Loading latest global model parameters into the local model...")
                self._load_parameters(parameters)

            self.model.to(self.device)
            self.model.eval()

            total_loss = 0.0
            total_samples = 0
            correct_predictions = 0

            with torch.no_grad():
                features = self.graph_data['features'].to(self.device)
                adjacency = self.graph_data['adjacency'].to(self.device)
                output = self.model(features, adjacency)

                test_mask = self.graph_data['test_mask']
                test_output = output[test_mask]
                test_labels = self.graph_data['labels'][test_mask].to(self.device)

                if len(test_labels) == 0:
                    logger.warning("No test samples found for evaluation")
                    return float('inf')

                total_loss = F.cross_entropy(test_output, test_labels, reduction='sum').item()
                total_samples = len(test_labels)

                test_pred = test_output.argmax(dim=1)
                correct_predictions = int((test_pred == test_labels).sum().item())

                avg_loss = total_loss / total_samples
                accuracy = correct_predictions / total_samples

                if accuracy > self.training_stats.get('best_test_acc', 0.0):
                    self.training_stats['best_test_acc'] = accuracy

        logger.info(
            f"FedGCN eval metrics | loss={avg_loss:.6f} | "
            f"accuracy={accuracy:.4f} ({correct_predictions}/{total_samples}) | "
            f"best_acc={self.training_stats.get('best_test_acc', 0.0):.4f}"
        )
        if hasattr(self, "eval_metric") and self.eval_metric == "accuracy":
            logger.info(
                "eval_metric='accuracy' configured, but evaluate() returns loss "
                "to satisfy FlockModel API contract."
            )
        return avg_loss

    # -------------------------------------------------------------------------
    # MLX backend methods
    # -------------------------------------------------------------------------

    def _mlx_graph_data(self) -> dict[str, Any]:
        if self._mlx_graph_cache is not None:
            return self._mlx_graph_cache
        if self.graph_data is None:
            raise RuntimeError("Graph data is not initialized")
        mx = mlx_backend_utils.mx
        tensor_keys = ['features', 'adjacency', 'labels', 'train_mask', 'val_mask', 'test_mask']
        self._mlx_graph_cache = {
            key: mx.array(self.graph_data[key].detach().cpu().numpy())
            for key in tensor_keys
            if key in self.graph_data
        }
        return self._mlx_graph_cache

    def _serialize_mlx_parameters(self) -> bytes:
        state = mlx_backend_utils.flatten_mlx_parameters(self.model, only_trainable=False)
        return serialize_numpy_state(state, key="model_w")

    def _load_mlx_parameters(self, parameters: bytes) -> None:
        state = deserialize_numpy_state(parameters, key="model_w")
        if not isinstance(state, dict) or len(state) == 0:
            raise RuntimeError("Invalid MLX parameter payload")
        mlx_backend_utils.load_mlx_weights(self.model, state)

    def _train_mlx(self, parameters: bytes | None = None, comm_round_idx: int | None = None) -> bytes:
        if comm_round_idx is None:
            comm_round_idx = int(time.time())
            logger.warning(f"comm_round_idx not provided, defaulting to timestamp: {comm_round_idx}")

        if self.model is None:
            raise RuntimeError("Model not initialized. Call init_dataset() first.")

        if parameters is not None:
            logger.info("Loading latest global MLX model parameters into the local model...")
            self._load_mlx_parameters(parameters)

        self.model.train()
        mx = mlx_backend_utils.mx
        graph = self._mlx_graph_data()
        features = graph['features']
        adjacency = graph['adjacency']
        labels = graph['labels']
        train_mask = graph['train_mask']

        loss_and_grad_fn = mlx_backend_utils.create_cross_entropy_loss_and_grad_fn(self.model)
        total_loss = 0.0

        logger.info(f"Initiating MLX local training for {self.proposer_num_epochs} epochs...")
        for epoch in range(self.proposer_num_epochs):
            loss, grads = loss_and_grad_fn(
                self.model,
                features,
                adjacency,
                labels,
                train_mask,
            )
            self.optimizer.update(self.model, grads)
            mx.eval(self.model.parameters(), self.optimizer.state, loss)
            loss_value = float(loss.item())
            total_loss += loss_value

            if self.verbose and (epoch + 1) % self.proposer_train_logging_steps == 0:
                logger.debug(f"MLX Epoch {epoch + 1}/{self.proposer_num_epochs}, Loss: {loss_value:.4f}")

        self.training_stats['epochs_trained'] += self.proposer_num_epochs
        self.training_stats['total_loss'] += total_loss
        self.training_stats['local_updates'] += 1

        avg_loss = total_loss / max(1, self.proposer_num_epochs)
        logger.info(f"MLX local training completed. Average loss: {avg_loss:.4f}")
        return self._serialize_mlx_parameters()

    def _evaluate_mlx(self, parameters: bytes | None = None) -> float:
        if self.model is None:
            raise RuntimeError("Model not initialized. Call init_dataset() first.")

        if parameters is not None:
            logger.info("Loading latest global MLX model parameters into the local model...")
            self._load_mlx_parameters(parameters)

        self.model.eval()
        graph = self._mlx_graph_data()
        avg_loss, accuracy = mlx_backend_utils.evaluate_metrics(
            self.model,
            graph['features'],
            graph['adjacency'],
            graph['labels'],
            graph['test_mask'],
        )

        if accuracy > self.training_stats.get('best_test_acc', 0.0):
            self.training_stats['best_test_acc'] = accuracy

        test_count = int(np.array(graph['test_mask']).sum())
        correct = int(round(accuracy * test_count)) if test_count > 0 else 0
        logger.info(
            f"Global MLX model evaluation - Loss: {avg_loss:.6f}, "
            f"Accuracy: {accuracy:.4f} ({correct}/{test_count})"
        )

        if hasattr(self, "eval_metric") and self.eval_metric == "accuracy":
            logger.info(
                "eval_metric='accuracy' configured, but evaluate() returns loss "
                "to satisfy FlockModel API contract."
            )
        return avg_loss

    # -------------------------------------------------------------------------
    # Aggregation
    # -------------------------------------------------------------------------

    def aggregate(self, parameters_list: list[bytes], comm_round_idx: int | None = None) -> bytes:
        """
        Aggregate model parameters from multiple clients using FedAvg.

        Delegates to the shared ``fedavg_aggregate_torch`` utility and saves
        a local checkpoint of the aggregated model.

        Args:
            parameters_list: Serialised state dicts from each client.
            comm_round_idx: Communication round identifier.

        Returns:
            Serialised aggregated model parameters.
        """
        if comm_round_idx is None:
            comm_round_idx = int(time.time())

        if not parameters_list:
            logger.warning("Empty parameters list - returning current model state")
            return self._serialize_parameters()

        if len(parameters_list) == 1:
            logger.info("Single client parameters - returning without aggregation")
            return parameters_list[0]

        if self.federated_optimizer_name.lower() != "fedavg":
            raise NotImplementedError(
                f"Aggregation method '{self.federated_optimizer_name}' is not supported"
            )

        backend = "MLX" if self.use_mlx else "PyTorch"
        total_input_bytes = sum(len(p) for p in parameters_list)
        logger.info(
            f"FedGCN aggregate() start | backend={backend} | "
            f"comm_round={comm_round_idx} | "
            f"num_clients={len(parameters_list)} | "
            f"total_input_size={total_input_bytes}B"
        )
        with log_duration(
            logger,
            "FedGCN aggregate",
            comm_round=comm_round_idx,
            backend=backend,
            num_clients=len(parameters_list),
        ):
            if self.use_mlx:
                aggregated_bytes = fedavg_aggregate_numpy(parameters_list, key="model_w")
                save_path = os.path.join(
                    self.checkpoint_save_dir,
                    f"aggregated_model_comm_round_{comm_round_idx}.npz",
                )
            else:
                aggregated_bytes = fedavg_aggregate_torch(parameters_list, device=self.device)
                save_path = os.path.join(
                    self.checkpoint_save_dir,
                    f"aggregated_model_comm_round_{comm_round_idx}.pt",
                )
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # ``aggregated_bytes`` is already a valid torch.save / npz payload;
            # dump it directly instead of re-deserialising + re-serialising.
            with open(save_path, "wb") as f:
                f.write(aggregated_bytes)

        logger.info(
            f"FedGCN aggregate() output | backend={backend} | "
            f"path={save_path} | payload_size={len(aggregated_bytes)}B"
        )
        return aggregated_bytes

    # -------------------------------------------------------------------------
    # Parameter (de)serialization
    # -------------------------------------------------------------------------

    def _serialize_parameters(self) -> bytes:
        """Serialise model parameters to bytes using shared utilities."""
        if self.model is None:
            raise RuntimeError("Cannot serialize: model not initialized")
        if self.use_mlx:
            return self._serialize_mlx_parameters()
        return serialize_torch_state(self.model.state_dict())

    def _load_parameters(self, parameters: bytes) -> None:
        """Load parameters from bytes into the model."""
        if not parameters or self.model is None:
            logger.warning(
                f"_load_parameters skipped: parameters={'empty/None' if not parameters else f'{len(parameters)} bytes'}, "
                f"model_initialized={self.model is not None}"
            )
            return
        try:
            if self.use_mlx:
                self._load_mlx_parameters(parameters)
            else:
                state_dict = deserialize_torch_state(parameters, device=self.device)
                self.model.load_state_dict(state_dict)
            logger.debug("Model parameters loaded successfully")
        except Exception as exc:
            logger.error(f"Failed to load model parameters: {exc}")
            raise

    # -------------------------------------------------------------------------
    # Model info
    # -------------------------------------------------------------------------

    def get_model_info(self) -> dict[str, Any]:
        """
        Get model information and statistics.

        Returns:
            Dictionary containing model information
        """
        if self.model is None:
            return {
                'model_type': 'FedGCN',
                'status': 'Not initialized - call init_dataset() first',
                'parameters': 0,
                'client_config': {
                    'local_nodes': 'Not set',
                    'num_features': 'Not set',
                    'num_classes': 'Not set'
                }
            }

        return {
            'model_type': 'FedGCN',
            'model_name': self.model_name,
            'parameters': (
                int(sum(v.size for v in mlx_backend_utils.flatten_mlx_parameters(self.model).values()))
                if self.use_mlx
                else sum(p.numel() for p in self.model.parameters())
            ),
            'device': str(self.device),
            'client_config': {
                'local_nodes': self.graph_data['num_nodes'],
                'num_features': self.graph_data['num_features'],
                'num_classes': self.graph_data['num_classes']
            },
            'training_stats': self.training_stats,
            'model_config': {
                'hidden_dim': self.model.hidden_dim if self.model else None,
                'num_layers': self.model.num_layers if self.model else None,
                'dropout': self.model.dropout if self.model else None,
                'optimizer': self.proposer_train_optimizer_name,
                'learning_rate': self.proposer_learning_rate,
                'epochs_per_train_call': self.proposer_num_epochs
            }
        }
