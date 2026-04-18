"""
setup.py - Initialisation entry point for the GNN template.

Registered in the template registry as the factory for the graph
node-classification task. Validates the YAML config, constructs the
``FLockModelFedGCN`` instance, and emits a model / data-config summary.

Key Functions:
    graph_node_classification_init - Build and return the FedGCN task model.
    validate_gnn_config            - Strict validation of required config keys.
    log_model_summary              - Log a human-readable config + model summary.
"""

from __future__ import annotations

import os

from flockit_logger import get_logger

logger = get_logger(__name__)

from templates.graph_node_classification.fedgcn.flock_model_fedgcn import FLockModelFedGCN


def graph_node_classification_init(args):
    """
    Initialize the graph node classification task model.

    This function handles FedGCN (Federated Graph Convolutional Networks) tasks
    for node classification in federated learning scenarios.

    Args:
        args: Configuration object containing model and training parameters.

    Returns:
        FLockModelFedGCN: The initialized task model for federated GCN.

    Raises:
        ValueError: If the configuration is invalid or model cannot be initialized.
    """
    validate_gnn_config(args)

    task_model = FLockModelFedGCN(args, verbose=True)
    logger.info(f"Successfully initialized FedGCN task model with {args.model_args.model_name}")

    # Log model configuration summary (after dataset is loaded)
    log_model_summary(task_model, args)

    return task_model


def validate_gnn_config(args):
    """
    Validate the configuration for graph neural network models.

    Args:
        args: Configuration object containing parameters.

    Raises:
        ValueError: If the configuration is invalid.
    """
    if not hasattr(args, 'data_args'):
        raise ValueError("data_args is required for graph node classification models")

    if not hasattr(args, 'model_args') or not hasattr(args.model_args, 'model_name'):
        raise ValueError("model_args.model_name is required for graph node classification models")

    valid_models = ['simple_gcn']
    if args.model_args.model_name not in valid_models:
        raise ValueError(f"Invalid model_name '{args.model_args.model_name}'. "
                        f"Supported models: {valid_models}")

    data_args = args.data_args

    # Check required data parameters (dimensions will be auto-inferred from dataset)
    required_data_params = ['data_path']
    for param in required_data_params:
        if not hasattr(data_args, param):
            raise ValueError(f"data_args.{param} is required")

    # Validate data_path exists (if it's not a placeholder)
    if hasattr(data_args, 'data_path') and data_args.data_path:
        if not data_args.data_path.startswith('/dataset') and not data_args.data_path.startswith('data/'):
            # Only validate real paths, not placeholder paths
            if not os.path.exists(data_args.data_path):
                logger.warning(f"Data path does not exist: {data_args.data_path}. "
                             f"Make sure to provide valid dataset path when initializing.")

    if hasattr(data_args, 'train_ratio'):
        if not (0 < data_args.train_ratio <= 1):
            raise ValueError("train_ratio must be between 0 and 1")

    if hasattr(data_args, 'val_ratio'):
        if not (0 < data_args.val_ratio <= 1):
            raise ValueError("val_ratio must be between 0 and 1")

    if hasattr(data_args, 'test_ratio'):
        if not (0 < data_args.test_ratio <= 1):
            raise ValueError("test_ratio must be between 0 and 1")

    # Check if ratios sum to approximately 1
    if all(hasattr(data_args, attr) for attr in ['train_ratio', 'val_ratio', 'test_ratio']):
        total_ratio = data_args.train_ratio + data_args.val_ratio + data_args.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total_ratio}")

    model_args = args.model_args

    if hasattr(model_args, 'hidden_dim') and model_args.hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")

    if hasattr(model_args, 'num_layers') and model_args.num_layers <= 0:
        raise ValueError("num_layers must be positive")

    if hasattr(model_args, 'dropout'):
        if not (0 <= model_args.dropout <= 1):
            raise ValueError("dropout must be between 0 and 1")

    if not hasattr(args, 'train_args'):
        raise ValueError("train_args is required for graph node classification models")

    train_args = args.train_args
    required_train_params = ['proposer_learning_rate', 'federated_optimizer_name']
    for param in required_train_params:
        if not hasattr(train_args, param):
            raise ValueError(f"train_args.{param} is required")

    if hasattr(train_args, 'proposer_learning_rate') and train_args.proposer_learning_rate <= 0:
        raise ValueError("proposer_learning_rate must be positive")

    if not hasattr(args, 'evaluation_args'):
        raise ValueError("evaluation_args is required for graph node classification models")

    if not hasattr(args, 'tracking_args'):
        raise ValueError("tracking_args is required for graph node classification models")

    logger.info("GNN configuration validation passed")


def log_model_summary(task_model, args):
    """
    Log a summary of the initialized model and configuration.

    Args:
        task_model: The initialized task model.
        args: Configuration object.
    """
    basic_config_info = {
        'model_name': args.model_args.model_name,
        'data_path': args.data_args.data_path,
        'learning_rate': args.train_args.proposer_learning_rate,
        'optimizer': args.train_args.proposer_train_optimizer_name,
    }

    logger.info("GNN Model Configuration Summary:")
    for key, value in basic_config_info.items():
        logger.info(f"  {key}: {value}")

    fed_config_info = {
        'federated_optimizer': args.train_args.federated_optimizer_name,
    }

    logger.info("Federated Learning Configuration:")
    for key, value in fed_config_info.items():
        logger.info(f"  {key}: {value}")

    # Log model statistics from task_model (if available after dataset loading)
    if hasattr(task_model, 'get_model_info'):
        try:
            model_stats = task_model.get_model_info()
            logger.info("Model Statistics:")
            for key, value in model_stats.items():
                if key not in ['training_stats', 'model_config']:  # Skip detailed stats for summary
                    logger.info(f"  {key}: {value}")

            # Log dataset info if available
            if 'client_config' in model_stats and isinstance(model_stats['client_config'], dict):
                client_config = model_stats['client_config']
                if client_config.get('local_nodes') != 'Not set':
                    logger.info("Dataset Information:")
                    logger.info(f"  nodes: {client_config.get('local_nodes', 'Not set')}")
                    logger.info(f"  features: {client_config.get('num_features', 'Not set')}")
                    logger.info(f"  classes: {client_config.get('num_classes', 'Not set')}")
        except Exception as e:
            logger.debug(f"Could not retrieve model statistics: {e}")
            logger.info("Model statistics will be available after dataset initialization")
