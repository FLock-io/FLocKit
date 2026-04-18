"""
simple_gcn.py - Reference Graph Convolutional Network in PyTorch.

Reference 2-layer GCN implementation following Kipf & Welling (2017),
"Semi-Supervised Classification with Graph Convolutional Networks"
(https://arxiv.org/abs/1609.02907). Each layer realises
``H^(l+1) = σ(D^(-1/2) A D^(-1/2) H^(l) W^(l))`` with the normalised
adjacency matrix supplied externally.

Key Classes:
    GraphConvolutionLayer       - Single GCN layer (``A @ X W + b``).
    SimpleGCN                   - 2-layer GCN for node classification.

Key Functions:
    create_gcn_model            - Plain factory for ``SimpleGCN``.
    create_gcn_model_from_config - Factory that reads dimensions from a config.
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolutionLayer(nn.Module):
    """
    Simple Graph Convolution Layer implementation.

    Implements the basic GCN layer as described in Kipf & Welling (2017):
    H^(l+1) = σ(D^(-1/2) A D^(-1/2) H^(l) W^(l))
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        """
        Initialize Graph Convolution Layer.

        Args:
            in_features: Size of input features
            out_features: Size of output features
            bias: Whether to use bias term
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters using Xavier uniform initialization."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of graph convolution.

        Args:
            input_features: Input node features [num_nodes, in_features]
            adjacency: Normalized adjacency matrix [num_nodes, num_nodes]

        Returns:
            Output node features [num_nodes, out_features]
        """
        # Linear transformation: XW
        support = torch.mm(input_features, self.weight)

        # Graph convolution: AXW
        output = torch.mm(adjacency, support)

        if self.bias is not None:
            output = output + self.bias

        return output


class SimpleGCN(nn.Module):
    """
    Simple 2-layer Graph Convolutional Network for node classification.

    This is a basic GCN implementation suitable for federated learning
    without complex features or encryption.
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.5,
        num_layers: int = 2,
        use_bias: bool = True,
        activation: str = "relu"
    ):
        """
        Initialize Simple GCN model.

        Args:
            num_features: Number of input node features
            hidden_dim: Hidden layer dimension
            num_classes: Number of output classes
            dropout: Dropout rate
            num_layers: Number of GCN layers (currently supports 2)
            use_bias: Whether to use bias in layers
            activation: Activation function name
        """
        super().__init__()

        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout
        self.num_layers = num_layers
        if num_layers != 2:
            warnings.warn(
                f"SimpleGCN currently only supports 2 layers, but num_layers={num_layers} was "
                f"requested. The model will use 2 layers regardless.",
                stacklevel=2,
            )

        _ACTIVATIONS = {"relu": F.relu, "tanh": torch.tanh, "sigmoid": torch.sigmoid}
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation '{activation}'. Choose from: {list(_ACTIVATIONS.keys())}"
            )
        self.activation = _ACTIVATIONS[activation]

        self.gc1 = GraphConvolutionLayer(num_features, hidden_dim, bias=use_bias)
        self.gc2 = GraphConvolutionLayer(hidden_dim, num_classes, bias=use_bias)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of the GCN model.

        Args:
            features: Node features [num_nodes, num_features]
            adjacency: Normalized adjacency matrix [num_nodes, num_nodes]

        Returns:
            Node predictions [num_nodes, num_classes]
        """
        x = self.gc1(features, adjacency)
        x = self.activation(x)
        x = self.dropout_layer(x)

        x = self.gc2(x, adjacency)

        return x

    def predict(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor
    ) -> torch.Tensor:
        """
        Make predictions with the model.

        Args:
            features: Node features
            adjacency: Adjacency matrix

        Returns:
            Predicted class probabilities
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(features, adjacency)
            probabilities = F.softmax(logits, dim=1)
        return probabilities

    def get_embeddings(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor
    ) -> torch.Tensor:
        """
        Get node embeddings from the hidden layer.

        Args:
            features: Node features
            adjacency: Adjacency matrix

        Returns:
            Node embeddings from hidden layer
        """
        self.eval()
        with torch.no_grad():
            x = self.gc1(features, adjacency)
            x = self.activation(x)
        return x


def create_gcn_model(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_layers: int = 2,
    dropout: float = 0.5,
    activation: str = "relu",
    use_bias: bool = True
) -> SimpleGCN:
    """
    Factory function to create a GCN model with specified parameters.

    Args:
        input_dim: Number of input features
        hidden_dim: Hidden layer dimension
        output_dim: Number of output classes
        num_layers: Number of GCN layers
        dropout: Dropout rate
        activation: Activation function name
        use_bias: Whether to use bias in layers

    Returns:
        Initialized SimpleGCN model
    """
    model = SimpleGCN(
        num_features=input_dim,
        hidden_dim=hidden_dim,
        num_classes=output_dim,
        dropout=dropout,
        num_layers=num_layers,
        use_bias=use_bias,
        activation=activation
    )

    return model


def create_gcn_model_from_config(config) -> SimpleGCN:
    """
    Factory function to create a GCN model from configuration object.

    Only data-dependent dimensions (input_dim, output_dim) are read from config.
    Architecture defaults (hidden_dim, dropout, etc.) are defined in SimpleGCN itself.

    Args:
        config: Model configuration object with data_args.num_features and data_args.num_classes

    Returns:
        Initialized SimpleGCN model
    """
    return create_gcn_model(
        input_dim=config.data_args.num_features,
        hidden_dim=16,
        output_dim=config.data_args.num_classes,
    )
