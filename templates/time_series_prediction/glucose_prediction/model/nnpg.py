"""
nnpg.py - Neural Network for Prediction of Glucose (NNPG).

Simple feed-forward baseline that flattens the time-series input window and
runs it through a small MLP (``input_size -> 32 -> 8 -> 1``) to predict the
next glucose value. Used as a lightweight reference model alongside the
LSTM variants.

Key Classes:
    NNPG - Feed-forward NNPG glucose prediction model.
"""
import torch
from torch import nn


class NNPG(nn.Module):
    """
    Neural Network for Prediction of Glucose (NNPG).

    A simple feed-forward neural network for glucose level prediction
    from flattened time series data.
    """

    def __init__(self, input_size: int):
        """
        Initialize the NNPG model.

        Args:
            input_size: Size of the flattened input features
        """
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the NNPG model.

        Args:
            x: Input tensor of shape (batch_size, time_steps, features)

        Returns:
            torch.Tensor: Predicted glucose values of shape (batch_size, 1)
        """
        # Flatten the input tensor except for the batch dimension
        flattened = x.view(x.shape[0], -1)
        return self.model(flattened)
