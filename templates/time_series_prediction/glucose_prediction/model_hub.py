"""
model_hub.py - Factory and registry for PyTorch glucose prediction models.

Single dispatch point for instantiating the PyTorch glucose-prediction
models. Architecture defaults (hidden size, layers, dropout, etc.) live in
the model classes themselves; only the data-dependent ``input_size`` is
passed through here. Two helpers expose model metadata for tooling and
documentation.

Key Functions:
    get_model              - Factory dispatching on model name + ``input_size``.
    get_available_models   - Metadata describing every supported model.
    create_default_config  - Default hyper-parameter dictionaries per model.
"""
import torch

from .model.glucose_lstm import GlucoseLSTM, GlucoseLSTMAttention
from .model.nnpg import NNPG


def get_model(model_name: str, input_size: int) -> torch.nn.Module:
    """
    Factory function to create and return a model by name.

    Architecture defaults (hidden_size, num_layers, dropout, etc.) are defined
    directly in each model class. Only data-dependent ``input_size`` is passed here.

    Args:
        model_name: Name of the model to create.
            Options: "lstm", "glucose_lstm", "glucose_lstm_attention", "nnpg".
        input_size: Size of the input features (data-dependent).

    Returns:
        torch.nn.Module: Instantiated model

    Raises:
        ValueError: If the model name is not recognized
    """
    models = {
        # Architecture defaults: hidden_size=64, 1 bidirectional layer
        'glucose_lstm': lambda: GlucoseLSTM(input_size=input_size),
        # Architecture defaults: hidden_size=64, num_layers=2, dropout=0.2,
        # num_attention_heads=8, use_attention=True, use_layer_norm=True
        'glucose_lstm_attention': lambda: GlucoseLSTMAttention(input_size=input_size),
        'nnpg': lambda: NNPG(input_size=input_size),
    }

    # Add "lstm" as an alias for "glucose_lstm"
    models['lstm'] = models['glucose_lstm']

    model_constructor = models.get(model_name.lower())
    if model_constructor is None:
        available_models = list(models.keys())
        raise ValueError(f"Unknown model name '{model_name}'. Available models: {available_models}")

    return model_constructor()


def get_available_models() -> dict[str, dict[str, object]]:
    """
    Get information about all available models.

    Returns:
        dict: Dictionary containing model information
    """
    return {
        'glucose_lstm': {
            'name': 'Original Glucose LSTM',
            'description': 'Simple bidirectional LSTM for glucose prediction (original structure)',
            'parameters': {
                'input_size': 'Number of input features',
                'hidden_size': 'LSTM hidden dimension (default: 64)'
            }
        },
        'lstm': {
            'name': 'Original Glucose LSTM (alias)',
            'description': 'Same as glucose_lstm model',
            'parameters': 'Same as glucose_lstm model'
        },
        'glucose_lstm_attention': {
            'name': 'Enhanced Glucose LSTM with Attention',
            'description': 'Bidirectional LSTM with multi-head attention mechanism for glucose prediction',
            'parameters': {
                'input_size': 'Number of input features',
                'hidden_size': 'LSTM hidden dimension (default: 64)',
                'num_layers': 'Number of LSTM layers (default: 2)',
                'dropout': 'Dropout probability (default: 0.2)',
                'use_attention': 'Whether to use attention mechanism (default: True)',
                'use_layer_norm': 'Whether to use layer normalization (default: True)',
                'prediction_head_layers': 'List of hidden sizes for prediction head'
            }
        },
        'nnpg': {
            'name': 'Neural Network for Prediction of Glucose',
            'description': 'Simple feedforward neural network for glucose prediction',
            'parameters': {
                'input_size': 'Size of flattened input features'
            }
        }
    }


def create_default_config() -> dict[str, object]:
    """
    Create default configuration for glucose prediction models.

    Returns:
        dict: Default model configuration
    """
    return {
        'glucose_lstm': {
            'hidden_size': 64
        },
        'lstm': {
            'hidden_size': 64
        },
        'glucose_lstm_attention': {
            'hidden_size': 64,
            'num_layers': 2,
            'dropout': 0.2,
            'num_attention_heads': 8,
            'use_attention': True,
            'use_layer_norm': True,
            'prediction_head_layers': [64, 32]
        },
        'nnpg': {
            'hidden_layers': [32, 8]
        }
    }

