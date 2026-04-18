"""
glucose_lstm.py - LSTM models for glucose prediction.

Bidirectional LSTM models for predicting glucose levels from time-series
input windows. ``GlucoseLSTM`` is the original simple architecture; the
enhanced ``GlucoseLSTMAttention`` adds an input projection, optional
multi-head attention with residual + layer norm, and a configurable
prediction head. The forget-gate bias is initialised to 1 (a common
practice that empirically improves long-range LSTM training).

Key Classes:
    GlucoseLSTM          - Basic 1-layer bidirectional LSTM regressor.
    MultiHeadAttention   - Standard scaled-dot-product multi-head attention.
    GlucoseLSTMAttention - Bi-LSTM with optional attention + layer norm.
"""
import torch
from torch import nn
import math


class GlucoseLSTM(nn.Module):
    """
    Original Bidirectional LSTM model for glucose prediction.

    This model uses a bidirectional LSTM followed by fully connected layers
    to predict glucose levels from time series data.
    """

    def __init__(self, input_size: int, hidden_size: int = 64):
        """
        Initialize the GlucoseLSTM model.

        Args:
            input_size: Number of features in the input
            hidden_size: Size of the hidden state in the LSTM
        """
        super(GlucoseLSTM, self).__init__()

        # Bidirectional LSTM layer
        # The output will have 2*hidden_size features due to bidirectionality
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            bidirectional=True,
            batch_first=True
        )

        # Output layers for regression
        self.output = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

        self.hidden_size = hidden_size

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the LSTM model.

        Args:
            X: Input tensor of shape (batch_size, sequence_length, features)

        Returns:
            torch.Tensor: Predicted glucose values of shape (batch_size, 1)
        """
        B, T, C = X.shape  # Batch size, Time steps, Channels/Features

        # Initialize hidden state and cell state as None (zeros by default)
        hc = None

        # Pass input through the LSTM
        # res shape: [batch_size, seq_len, num_directions * hidden_size]
        res, hc = self.lstm(X, hc)

        # Reshape to separate forward and backward directions
        # res shape after view: [batch_size, seq_len, num_directions, hidden_size]
        res = res.view(B, T, 2, self.hidden_size)

        # Concatenate the last forward state and the first backward state
        # This combines information from the entire sequence in both directions
        out = torch.cat([res[:, -1, 0, :], res[:, 0, 1, :]], dim=-1)

        pred = self.output(out)

        return pred


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism for sequence modeling.
    """

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len = query.size(0), query.size(1)

        Q = self.w_q(query).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        context = torch.matmul(attention_weights, V)

        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )

        output = self.w_o(context)
        return output


class GlucoseLSTMAttention(nn.Module):
    """
    Enhanced Bidirectional LSTM model with multi-head attention for glucose prediction.

    This model uses a bidirectional LSTM with attention mechanism,
    dropout regularization, and configurable architecture for glucose level prediction.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_attention_heads: int = 8,
        use_attention: bool = True,
        use_layer_norm: bool = True,
        prediction_head_layers: list[int] | None = None
    ):
        """
        Initialize the enhanced GlucoseLSTMAttention model.

        Args:
            input_size: Number of features in the input
            hidden_size: Size of the hidden state in the LSTM
            num_layers: Number of LSTM layers
            dropout: Dropout probability for regularization
            num_attention_heads: Number of attention heads (must divide hidden_size * 2)
            use_attention: Whether to use attention mechanism
            use_layer_norm: Whether to use layer normalization
            prediction_head_layers: List of hidden sizes for prediction head
        """
        super(GlucoseLSTMAttention, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_attention = use_attention
        self.use_layer_norm = use_layer_norm

        # Input projection layer for better feature representation
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Bidirectional LSTM layers
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Layer normalization
        if use_layer_norm:
            self.layer_norm = nn.LayerNorm(hidden_size * 2)

        # Attention mechanism
        if use_attention:
            self.attention = MultiHeadAttention(
                d_model=hidden_size * 2,
                num_heads=num_attention_heads,
                dropout=dropout
            )
            self.attention_dropout = nn.Dropout(dropout)

        # Default prediction head architecture
        if prediction_head_layers is None:
            prediction_head_layers = [hidden_size, hidden_size // 2]

        layers = []
        input_dim = hidden_size * 2

        for hidden_dim in prediction_head_layers:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(hidden_dim)
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 1))

        self.prediction_head = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        """Initialize model weights using Xavier initialization."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                torch.nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                torch.nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
                if 'bias_ih' in name:
                    # Set forget gate bias to 1
                    n = param.size(0)
                    start, end = n // 4, n // 2
                    param.data[start:end].fill_(1.)

    def forward(self, X: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """
        Forward pass of the enhanced LSTM model.

        Args:
            X: Input tensor of shape (batch_size, sequence_length, features)
            return_attention: Whether to return attention weights

        Returns:
            torch.Tensor: Predicted glucose values of shape (batch_size, 1)
            If return_attention=True, returns tuple (predictions, attention_weights)
        """
        B, T, C = X.shape  # Batch size, Time steps, Channels/Features

        X_proj = self.input_projection(X)  # [B, T, hidden_size]

        lstm_out, (hidden, cell) = self.lstm(X_proj)  # [B, T, hidden_size * 2]

        if self.use_layer_norm:
            lstm_out = self.layer_norm(lstm_out)

        if self.use_attention:
            attended_out = self.attention(lstm_out, lstm_out, lstm_out)
            attended_out = self.attention_dropout(attended_out)

            # Combine LSTM output with attention (residual connection)
            combined_out = lstm_out + attended_out

            # Global average pooling with attention weights
            attention_weights = torch.softmax(
                torch.mean(attended_out, dim=-1), dim=1
            )  # [B, T]

            # Weighted average of sequence
            pooled_out = torch.sum(
                combined_out * attention_weights.unsqueeze(-1), dim=1
            )  # [B, hidden_size * 2]

        else:
            # Use the traditional approach: concatenate last forward and first backward
            lstm_out_reshaped = lstm_out.view(B, T, 2, self.hidden_size)
            pooled_out = torch.cat([
                lstm_out_reshaped[:, -1, 0, :],
                lstm_out_reshaped[:, 0, 1, :]
            ], dim=-1)
            attention_weights = None

        predictions = self.prediction_head(pooled_out)

        if return_attention and self.use_attention:
            return predictions, attention_weights
        else:
            return predictions

    def get_model_info(self) -> dict:
        """
        Get model architecture information.

        Returns:
            dict: Model configuration and parameter count
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'model_name': 'Enhanced Glucose LSTM with Attention',
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'use_attention': self.use_attention,
            'use_layer_norm': self.use_layer_norm,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming float32
        }
