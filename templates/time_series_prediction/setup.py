"""
setup.py - Initialisation entry point for the time-series template.

Registered in the template registry as the factory for the time-series
prediction task (currently glucose forecasting). Validates the YAML
config, normalises the dataset path, constructs the
``FLockModelGlucosePrediction`` instance, and emits a model / data summary.

Key Functions:
    time_series_prediction_init - Build and return the glucose task model.
    validate_time_series_config - Strict validation of required config keys.
    prepare_dataset_path        - Normalise and warn about missing data paths.
    log_model_summary           - Log a human-readable config + model summary.
"""

from __future__ import annotations

import os

from flockit_logger import get_logger

logger = get_logger(__name__)

from templates.time_series_prediction.glucose_prediction.flock_model_glucose_prediction import FLockModelGlucosePrediction


def time_series_prediction_init(args):
    """
    Initialize the time series prediction task model.

    This function specifically handles glucose prediction tasks but can be extended
    for other time series prediction scenarios in healthcare applications.

    Args:
        args: Configuration object containing model and training parameters.

    Returns:
        FLockModelGlucosePrediction: The initialized task model for glucose prediction.

    Raises:
        ValueError: If the configuration is invalid or model cannot be initialized.
        FileNotFoundError: If the dataset path is not found.
    """
    validate_time_series_config(args)

    prepare_dataset_path(args)

    task_model = FLockModelGlucosePrediction(args, verbose=True)
    logger.info(f"Successfully initialized glucose prediction task model with {args.model_args.model_name}")

    log_model_summary(task_model, args)

    return task_model


def validate_time_series_config(args):
    """
    Validate the configuration for time series prediction.

    Args:
        args: Configuration object containing parameters.

    Raises:
        ValueError: If the configuration is invalid.
    """
    if not hasattr(args, 'data_args') or not hasattr(args.data_args, 'data_path'):
        raise ValueError("data_args.data_path is required for time series prediction")

    if not hasattr(args, 'model_args') or not hasattr(args.model_args, 'model_name'):
        raise ValueError("model_args.model_name is required for time series prediction")

    valid_models = ['glucose_lstm', 'lstm', 'glucose_lstm_attention', 'nnpg']
    if args.model_args.model_name not in valid_models:
        raise ValueError(f"Invalid model_name '{args.model_args.model_name}'. "
                        f"Supported models: {valid_models}")

    data_args = args.data_args
    if hasattr(data_args, 'num_previous_steps') and data_args.num_previous_steps < 1:
        raise ValueError("num_previous_steps must be positive")

    if hasattr(data_args, 'prediction_window') and data_args.prediction_window < 1:
        raise ValueError("prediction_window must be positive")

    if hasattr(data_args, 'train_ratio') and not (0 < data_args.train_ratio <= 1):
        raise ValueError("train_ratio must be between 0 and 1")

    logger.info("Configuration validation passed")


def prepare_dataset_path(args):
    """
    Prepare and validate the dataset path.

    Args:
        args: Configuration object containing data parameters.

    Raises:
        FileNotFoundError: If the dataset path doesn't exist.
        ValueError: If the dataset path is invalid.
    """
    dataset_path = args.data_args.data_path

    if not os.path.isabs(dataset_path):
        # If it's a relative path, it might be relative to the project root
        if not os.path.exists(dataset_path):
            logger.warning(f"Dataset path '{dataset_path}' not found. "
                          "Make sure the path is correct or the dataset is properly mounted.")
        else:
            logger.info(f"Using dataset path: {os.path.abspath(dataset_path)}")
    else:
        if not os.path.exists(dataset_path):
            logger.warning(f"Dataset path '{dataset_path}' not found. "
                          "This might be expected in federated learning scenarios where "
                          "data is provided at runtime.")
        else:
            logger.info(f"Using dataset path: {dataset_path}")


def log_model_summary(task_model, args):
    """
    Log a summary of the initialized model and configuration.

    Args:
        task_model: The initialized task model.
        args: Configuration object.
    """
    model_info = {
        'model_name': args.model_args.model_name,
        'data_path': args.data_args.data_path,
        'batch_size': args.train_args.proposer_train_batch_size,
        'learning_rate': args.train_args.proposer_learning_rate,
        'num_epochs': args.train_args.proposer_num_epochs,
        'optimizer': args.train_args.proposer_train_optimizer_name,
    }

    if hasattr(args.model_args, 'hidden_size'):
        model_info['hidden_size'] = args.model_args.hidden_size

    if hasattr(args.model_args, 'num_layers'):
        model_info['num_layers'] = args.model_args.num_layers

    if hasattr(args.model_args, 'use_attention'):
        model_info['use_attention'] = args.model_args.use_attention

    logger.info("Model Configuration Summary:")
    for key, value in model_info.items():
        logger.info(f"  {key}: {value}")

    data_config_info = {
        'num_previous_steps': args.data_args.num_previous_steps,
        'prediction_window': args.data_args.prediction_window,
        'train_ratio': args.data_args.train_ratio,
        'use_feature_normalization': args.data_args.use_feature_normalization,
    }

    logger.info("Data Processing Configuration:")
    for key, value in data_config_info.items():
        logger.info(f"  {key}: {value}")
