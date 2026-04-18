"""
data_utils.py - Data loading and preprocessing for glucose prediction.

Loads per-patient glucose time-series CSVs, builds sliding-window
input/target sequences, splits chronologically into train / validation /
test, and constructs PyTorch ``DataLoader`` objects with optional
training-set normalisation (z-score on features and / or targets, applied
to validation / test using training statistics to avoid leakage).

Key Classes:
    DataConfig             - Data preprocessing configuration dataclass.

Key Functions:
    is_single_column_csv   - Detect a single-column dataset-paths CSV.
    load_dataset_paths     - Read patient dataset file-path list from a CSV.
    extract_person_id      - Parse a patient ID out of a file path.
    validate_data_quality  - Reject patients with too much missing / invalid data.
    load_data              - Build (X, Y) sliding-window arrays.
    train_valid_test_split - Chronological train / validation / test split.
    create_data_loaders    - Build PyTorch loaders with optional normalisation.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import numpy as np
from torch.utils.data import DataLoader, RandomSampler

from flockit_logger import get_logger

from .dataset import GlucoseDataset

logger = get_logger(__name__)


@dataclass
class DataConfig:
    """Configuration class for data processing parameters."""
    num_previous_steps: int = 24
    prediction_window: int = 6
    train_ratio: float = 0.7
    validation_split: float = 0.05
    normalize_para: float = 100.0
    use_feature_normalization: bool = True
    use_target_normalization: bool = False
    min_sequence_length: int = 30  # Minimum required sequence length
    enable_data_quality_validation: bool = True  # Whether to enable strict data quality validation
    # Data quality validation thresholds (only used when enable_data_quality_validation=True)
    max_missing_ratio: float = 0.5       # Maximum allowed missing-value ratio
    min_valid_glucose_ratio: float = 0.5  # Minimum ratio of valid glucose values
    min_glucose_std: float = 0.01         # Minimum glucose std to detect constant data


def is_single_column_csv(csv_file: str) -> bool:
    """
    Check if a CSV file contains only a single column.

    Args:
        csv_file: Path to the CSV file to check

    Returns:
        bool: True if the file has only a single column, False otherwise
    """
    try:
        with open(csv_file, 'r') as file:
            reader = csv.reader(file)
            for row in reader:
                return len(row) <= 1
        # File is empty — treat as single-column
        return True
    except Exception as e:
        logger.error(f"Error checking CSV file {csv_file}: {e}")
        return False


def load_dataset_paths(dataset_path: str) -> list[str]:
    """
    Load a list of dataset paths from a CSV file with validation.

    Args:
        dataset_path: Path to the CSV file containing dataset paths

    Returns:
        list[str]: List of valid dataset paths
    """
    dataset_paths = []
    try:
        with open(dataset_path, 'r') as file:
            reader = csv.reader(file)
            for row_idx, row in enumerate(reader):
                if row and len(row) > 0:
                    path = row[0].strip()
                    if os.path.exists(path):
                        dataset_paths.append(path)
                    else:
                        logger.warning(f"Dataset path does not exist (row {row_idx}): {path}")

        logger.info(f"Loaded {len(dataset_paths)} valid dataset paths from {dataset_path}")
        return dataset_paths
    except Exception as e:
        logger.error(f"Error loading dataset paths from {dataset_path}: {e}")
        return []


def extract_person_id(path: str) -> str:
    """
    Extract a person ID from a file path with improved parsing.

    Args:
        path: File path containing person ID

    Returns:
        str: Extracted person ID
    """
    try:
        filename = os.path.basename(path)

        # Method 1: Split by underscore and take last part before extension
        if '_' in filename:
            return filename.split('_')[-1].split('.')[0]

        # Method 2: Take filename without extension
        return filename.split('.')[0]
    except Exception as e:
        logger.warning(f"Could not extract person ID from {path}: {e}")
        return f"unknown_{hash(path) % 10000}"


def validate_data_quality(
    data: np.ndarray,
    person_id: str,
    config: DataConfig | None = None,
) -> bool:
    """
    Validate the quality of time series data with flexible validation criteria.

    Args:
        data: Input data array of shape (n_samples, n_features)
        person_id: ID of the person for logging purposes
        config: Optional DataConfig with validation thresholds. Falls back to
                DataConfig defaults when None.

    Returns:
        bool: True if data quality is acceptable, False otherwise
    """
    if config is None:
        config = DataConfig()

    min_seq_len = config.min_sequence_length
    max_missing = config.max_missing_ratio
    min_valid_ratio = config.min_valid_glucose_ratio
    min_std = config.min_glucose_std

    if data.shape[0] < min_seq_len:
        logger.warning(f"Person {person_id}: Insufficient data points ({data.shape[0]} < {min_seq_len})")
        return False

    # Check for excessive missing values
    missing_ratio = np.isnan(data).sum() / data.size
    if missing_ratio > max_missing:
        logger.warning(f"Person {person_id}: Too many missing values ({missing_ratio:.2%} > {max_missing:.0%})")
        return False

    # More flexible glucose validation - check for obviously invalid values
    glucose_values = data[:, 0]
    glucose_values = glucose_values[~np.isnan(glucose_values)]  # Remove NaN values

    if len(glucose_values) == 0:
        logger.warning(f"Person {person_id}: No valid glucose values found")
        return False

    # Check for values that are clearly invalid (negative or extremely high)
    valid_glucose = glucose_values[(glucose_values >= 0) & (glucose_values < 1000)]

    if len(valid_glucose) < len(glucose_values) * min_valid_ratio:
        logger.warning(f"Person {person_id}: Too many clearly invalid glucose values "
                      f"(valid: {len(valid_glucose)}/{len(glucose_values)}, threshold: {min_valid_ratio:.0%})")
        return False

    # Additional check: ensure there's some variation in the data
    glucose_std = np.std(valid_glucose)
    if glucose_std < min_std:
        logger.warning(f"Person {person_id}: Glucose values have insufficient variation (std: {glucose_std:.4f} < {min_std})")
        return False

    logger.debug(f"Person {person_id}: Data quality validation passed "
                f"(points: {data.shape[0]}, valid glucose: {len(valid_glucose)}/{len(glucose_values)}, "
                f"std: {glucose_std:.2f})")

    return True


def load_data(
    data: np.ndarray,
    config: DataConfig
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create input (X) and target (Y) time series data for prediction with enhanced configuration.

    Args:
        data: Input data array
        config: Data configuration parameters

    Returns:
        tuple[np.ndarray, np.ndarray]: X and Y arrays for model training
    """
    num_of_previous = config.num_previous_steps
    pred_window = config.prediction_window

    X_list, Y_list = [], []

    required_length = num_of_previous + pred_window
    if data.shape[0] < required_length:
        logger.warning(f"Data length {data.shape[0]} is less than required {required_length}")
        return np.array([]), np.array([])

    for i in range(data.shape[0] - required_length + 1):
        X_list.append(data[i:(i + num_of_previous)])
        Y_list.append(data[i + num_of_previous + pred_window - 1][0])

    X = np.array(X_list)
    Y = np.array(Y_list)

    logger.debug(f"Created {len(X)} sequences from {data.shape[0]} data points")
    return X, Y


def train_valid_test_split(
    data: np.ndarray,
    config: DataConfig
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Split data into training, validation, and test sets with corrected logic.

    Data splitting logic:
    - train_ratio (e.g., 0.7) means 70% for training+validation combined
    - validation_split (e.g., 0.05) means 5% of the training+validation data goes to validation
    - Remaining data (30%) goes to testing

    Args:
        data: Input data array
        config: Data configuration parameters

    Returns:
        Tuple containing (X_train, Y_train), (X_valid, Y_valid), (X_test, Y_test)

    Raises:
        RuntimeError: If no training or test data is available after splitting
    """
    X, Y = load_data(data, config)

    if len(X) == 0:
        logger.error("load_data returned empty arrays - no sequences could be created")
        raise RuntimeError(
            "Failed to create any data sequences. Check data format and configuration parameters."
        )

    total_samples = len(X)
    logger.debug(f"Total samples available for splitting: {total_samples}")

    # Splitting logic:
    # 1. train_ratio portion (e.g., 0.7 = 70%) goes to training+validation
    # 2. validation_split portion (e.g., 0.05 = 5%) of training+validation goes to validation
    # 3. Remaining portion (e.g., 0.3 = 30%) goes to testing

    train_and_valid_samples = int(total_samples * config.train_ratio)  # 70% of total
    test_samples = total_samples - train_and_valid_samples             # 30% of total

    valid_samples = int(train_and_valid_samples * config.validation_split)  # 5% of train+valid (3.5% of total)
    train_samples = train_and_valid_samples - valid_samples                  # Remaining train (66.5% of total)

    logger.info(f"Data splitting: total={total_samples}, train={train_samples} ({train_samples/total_samples*100:.1f}%), "
               f"valid={valid_samples} ({valid_samples/total_samples*100:.1f}%), "
               f"test={test_samples} ({test_samples/total_samples*100:.1f}%)")

    if train_samples <= 0:
        error_msg = f"No training data available after splitting (train_samples={train_samples}). Cannot proceed without training data."
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    if test_samples <= 0:
        error_msg = f"No test data available after splitting (test_samples={test_samples}). Cannot proceed without test data."
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    if valid_samples <= 0:
        error_msg = f"No validation data available after splitting (valid_samples={valid_samples}). Cannot proceed without validation data."
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    X_train, Y_train = X[:train_samples], Y[:train_samples]
    X_valid, Y_valid = X[train_samples:train_samples + valid_samples], Y[train_samples:train_samples + valid_samples]
    X_test, Y_test = X[train_samples + valid_samples:], Y[train_samples + valid_samples:]

    logger.info(f"Final data split - Train: {len(X_train)}, Valid: {len(X_valid)}, Test: {len(X_test)}")

    if len(X_train) == 0:
        error_msg = "Training data is empty after splitting! Cannot proceed."
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    if len(X_test) == 0:
        error_msg = "Test data is empty after splitting! Cannot proceed."
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    return (X_train, Y_train), (X_valid, Y_valid), (X_test, Y_test)


def create_data_loaders(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_valid: np.ndarray,
    Y_valid: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    person_id: str,
    train_batch_size: int,
    val_batch_size: int,
    test_batch_size: int,
    config: DataConfig,
    device: str = 'cpu'
) -> tuple[DataLoader, DataLoader, DataLoader, np.ndarray, int, int]:
    """
    Create DataLoader objects for training, validation, and testing with enhanced features.

    Args:
        X_train: Training input data
        Y_train: Training target data
        X_valid: Validation input data
        Y_valid: Validation target data
        X_test: Test input data
        Y_test: Test target data
        person_id: ID of the person for this data
        train_batch_size: Batch size for training
        val_batch_size: Batch size for validation
        test_batch_size: Batch size for testing
        config: Data configuration parameters
        device: Device to place tensors on

    Returns:
        Tuple containing:
            - train_loader: DataLoader for training
            - valid_loader: DataLoader for validation
            - test_loader: DataLoader for testing
            - Y_test_renorm: Renormalized test targets
            - model_input_size_d1: First dimension of input size
            - model_input_size_d2: Second dimension of input size
    """
    if len(X_train) == 0 or len(X_valid) == 0 or len(X_test) == 0:
        logger.error(f"Person {person_id}: Empty data arrays after splitting")
        # Return None loaders to indicate failure
        return None, None, None, None, 0, 0

    try:
        train_dataset = GlucoseDataset(X_train.astype(np.float32), Y_train.astype(np.float32), device=device)
        valid_dataset = GlucoseDataset(X_valid.astype(np.float32), Y_valid.astype(np.float32), device=device)
        test_dataset = GlucoseDataset(X_test.astype(np.float32), Y_test.astype(np.float32), device=device)

        # Apply normalization if requested.
        # IMPORTANT: Use training set statistics for all splits to avoid data leakage.
        if config.use_feature_normalization:
            train_dataset.normalize_features()
            # Normalize valid/test using TRAINING set statistics
            valid_dataset.normalize_features_with(train_dataset.mean_x, train_dataset.std_x)
            test_dataset.normalize_features_with(train_dataset.mean_x, train_dataset.std_x)
            logger.debug(f"Person {person_id}: Applied feature normalization (train stats)")

        if config.use_target_normalization:
            train_dataset.normalize_targets()
            # Normalize valid/test using TRAINING set statistics
            valid_dataset.normalize_targets_with(train_dataset.mean_y, train_dataset.std_y)
            test_dataset.normalize_targets_with(train_dataset.mean_y, train_dataset.std_y)
            logger.debug(f"Person {person_id}: Applied target normalization (train stats)")

        train_loader = DataLoader(
            train_dataset,
            batch_size=min(train_batch_size, len(train_dataset)),
            sampler=RandomSampler(train_dataset),
            drop_last=True if len(train_dataset) > train_batch_size else False
        )

        valid_loader = DataLoader(
            valid_dataset,
            batch_size=min(val_batch_size, len(valid_dataset)),
            shuffle=False
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=min(test_batch_size, len(test_dataset)),
            shuffle=False
        )

        Y_test_renorm = Y_test * config.normalize_para

        model_input_size_d1 = X_train.shape[-1]  # Features dimension
        model_input_size_d2 = X_train.shape[-2]  # Time steps dimension

        train_stats = train_dataset.get_statistics()
        logger.debug(f"Person {person_id} training data stats: {train_stats}")

        return train_loader, valid_loader, test_loader, Y_test_renorm, model_input_size_d1, model_input_size_d2

    except Exception as e:
        logger.error(f"Person {person_id}: Error creating data loaders: {e}")
        return None, None, None, None, 0, 0
