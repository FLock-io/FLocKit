# Time Series Prediction Templates

<p align="center">
<b>A suite of federated learning templates for collaborative time series prediction tasks across distributed data sources.</b>
</p>

<p align="center">
<img src="https://img.shields.io/badge/python-3.11-blue?style=round-square&logo=Python&color=3776AB" alt="Python" >
<img src="https://img.shields.io/badge/pytorch-latest-orange?style=round-square&logo=PyTorch&color=EE4C2C" alt="Pytorch" >
</p>

## Overview

This template provides implementations for federated learning on time series prediction tasks. It demonstrates how to collaboratively train models across distributed data sources while preserving data privacy.

## Available Templates

### Glucose Prediction

A template for predicting glucose levels based on historical measurements and related features. This can be used for applications in healthcare monitoring and diabetes management.

## Configuration

Each template includes YAML configuration files that control:
- Data loading and preprocessing parameters
- Model architecture and hyperparameters
- Training settings
- Federated learning parameters

See the `configs/README.md` in each template directory for detailed parameter explanations.

## Usage

To run a template, use:

```bash
python main.py --conf templates/time_series_prediction/glucose_prediction/configs/glucose_prediction.yaml
```

## Model Architecture

Templates use PyTorch-based models designed for time series prediction, including:
- **GlucoseLSTM** — Bidirectional LSTM for glucose level forecasting
- **GlucoseLSTMAttention** — Enhanced LSTM with multi-head attention
- **NNPG** — Simple feedforward neural network baseline

## Customization

You can customize these templates by:
1. Modifying configuration files
2. Adding new model architectures in the `model/` directory
3. Updating data preprocessing in `data_utils.py`
4. Creating new specialized templates for different time series domains 