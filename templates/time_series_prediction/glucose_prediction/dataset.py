"""
dataset.py - PyTorch Dataset for glucose prediction time-series data.

Wraps numpy ``(X, y)`` arrays as a PyTorch ``Dataset`` for glucose
prediction, with shape validation, device placement, and per-dataset
z-score normalisation / denormalisation utilities. Feature normalisation
must be applied to validation / test sets using the training-set
statistics to avoid leakage; ``normalize_features_with`` /
``normalize_targets_with`` exist for that purpose.

Key Classes:
    GlucoseDataset - Map-style dataset with feature / target normalisation.
"""
import torch
from torch.utils.data import Dataset
import numpy as np

from flockit_logger import get_logger

logger = get_logger(__name__)


class GlucoseDataset(Dataset):
    """
    Custom PyTorch Dataset for glucose prediction time series data.

    This dataset handles time series input-output pairs for glucose prediction,
    providing proper tensor conversions and data validation.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, device: str = 'cpu'):
        """
        Initialize the dataset with input features and target values.

        Args:
            X: Input features of shape (n_samples, sequence_length, n_features)
            y: Target values of shape (n_samples, 1) or (n_samples,)
            device: Device to place tensors on ('cpu' or 'cuda')
        """
        if len(X.shape) != 3:
            logger.error(f"GlucoseDataset init failed: X must be 3D, got shape {X.shape}")
            raise ValueError(f"X must be 3D array (n_samples, seq_len, n_features), got shape {X.shape}")

        if len(y.shape) == 1:
            y = y.reshape(-1, 1)
        elif len(y.shape) != 2 or y.shape[1] != 1:
            logger.error(f"GlucoseDataset init failed: y shape invalid, got {y.shape}")
            raise ValueError(f"y must be 1D or 2D with shape (n_samples, 1), got shape {y.shape}")

        if X.shape[0] != y.shape[0]:
            logger.error(f"GlucoseDataset init failed: sample count mismatch X={X.shape[0]}, y={y.shape[0]}")
            raise ValueError(f"X and y must have same number of samples: X={X.shape[0]}, y={y.shape[0]}")

        self.X = torch.FloatTensor(X).to(device)
        self.y = torch.FloatTensor(y).to(device)

        self.mean_x = torch.mean(self.X, dim=(0, 1), keepdim=True)
        self.std_x = torch.std(self.X, dim=(0, 1), keepdim=True)
        self.mean_y = torch.mean(self.y)
        self.std_y = torch.std(self.y)

        logger.debug(
            f"GlucoseDataset created: samples={self.X.shape[0]} seq_len={self.X.shape[1]} "
            f"features={self.X.shape[2]} device={device} "
            f"target_range=[{self.y.min().item():.4f}, {self.y.max().item():.4f}]"
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample from the dataset.

        Args:
            idx: Index of the sample to retrieve

        Returns:
            Tuple of (input_tensor, target_tensor)
        """
        return self.X[idx], self.y[idx]

    def normalize_features(self, eps: float = 1e-8) -> None:
        """
        Normalize input features using z-score normalization with own statistics.

        Args:
            eps: Small value to prevent division by zero.
        """
        self.X = (self.X - self.mean_x) / (self.std_x + eps)

    def normalize_features_with(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-8) -> None:
        """
        Normalize input features using externally-provided statistics.

        Used for validation / test sets to avoid data leakage (use training
        set mean and std).

        Args:
            mean: Mean from the training set.
            std: Standard deviation from the training set.
            eps: Small value to prevent division by zero.
        """
        self.X = (self.X - mean) / (std + eps)

    def normalize_targets(self, eps: float = 1e-8) -> None:
        """
        Normalize target values using z-score normalization with own statistics.

        Args:
            eps: Small value to prevent division by zero.
        """
        self.y = (self.y - self.mean_y) / (self.std_y + eps)

    def normalize_targets_with(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-8) -> None:
        """
        Normalize target values using externally-provided statistics.

        Args:
            mean: Mean from the training set.
            std: Standard deviation from the training set.
            eps: Small value to prevent division by zero.
        """
        self.y = (self.y - mean) / (std + eps)

    def denormalize_targets(self, normalized_targets: torch.Tensor) -> torch.Tensor:
        """
        Convert normalized target predictions back to original scale.

        Args:
            normalized_targets: Predictions in normalized scale

        Returns:
            Predictions in original scale
        """
        return normalized_targets * self.std_y + self.mean_y

    def get_statistics(self) -> dict:
        """
        Get dataset statistics for logging and monitoring.

        Returns:
            Dictionary containing dataset statistics
        """
        return {
            'n_samples': len(self),
            'sequence_length': self.X.shape[1],
            'n_features': self.X.shape[2],
            'feature_mean': self.mean_x.cpu().numpy(),
            'feature_std': self.std_x.cpu().numpy(),
            'target_mean': self.mean_y.item(),
            'target_std': self.std_y.item(),
            'target_min': torch.min(self.y).item(),
            'target_max': torch.max(self.y).item()
        }
