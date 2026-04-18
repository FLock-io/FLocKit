# Glucose Prediction Model Guide

This guide explains the different model architectures available for glucose prediction and helps you choose the right model for your use case.

## Available Models

### 1. Original Glucose LSTM (`glucose_lstm` or `lstm`)

**Description**: Simple bidirectional LSTM model that preserves the original architecture.

**Architecture**:
- Single-layer bidirectional LSTM
- Simple fully connected prediction head
- Concatenates final forward and backward hidden states
- Minimal parameters and computational overhead

**Use Cases**:
- When you want to maintain the original model structure
- Limited computational resources
- Quick prototyping and baseline experiments
- Federated learning scenarios with resource constraints

**Configuration**:
```yaml
model_args:
  model_name: "glucose_lstm"  # or "lstm"
```

> **Note**: Architecture parameters (e.g. `hidden_size`) use built-in defaults defined in
> `model/glucose_lstm.py`. To customize them, modify the model class constructor defaults
> or extend `model_hub.py` to pass them from config.

**Parameters**: ~50K (depending on input size and hidden size)

### 2. Enhanced Glucose LSTM with Attention (`glucose_lstm_attention` or `lstm_attention`)

**Description**: Advanced bidirectional LSTM with multi-head attention mechanism and enhanced features.

**Architecture**:
- Multi-layer bidirectional LSTM with configurable depth
- Multi-head self-attention mechanism
- Input projection and layer normalization
- Configurable prediction head with dropout and batch normalization
- Residual connections and attention-weighted pooling

**Key Features**:
- **Multi-head Attention**: Captures long-range dependencies and temporal patterns
- **Layer Normalization**: Improves training stability
- **Dropout Regularization**: Prevents overfitting
- **Advanced Weight Initialization**: Xavier/Orthogonal initialization
- **Flexible Architecture**: Configurable layers and prediction head

**Use Cases**:
- When you need better prediction accuracy
- Sufficient computational resources available
- Complex temporal patterns in glucose data
- Research and advanced applications

**Configuration**:
```yaml
model_args:
  model_name: "glucose_lstm_attention"
```

> **Note**: Architecture parameters (`hidden_size`, `num_layers`, `dropout`, `use_attention`,
> `use_layer_norm`, `prediction_head_layers`) use built-in defaults defined in the
> `GlucoseLSTMAttention` class. To customize them, modify the class constructor defaults
> or extend `model_hub.py` to pass them from config.

**Parameters**: ~200K-500K (depending on configuration)

### 3. Neural Network for Prediction of Glucose (`nnpg`)

**Description**: Simple feedforward neural network for baseline comparisons.

**Architecture**:
- Flattens time series input
- Simple fully connected layers
- No temporal modeling

**Use Cases**:
- Baseline comparisons
- Very limited computational resources
- Non-temporal prediction tasks

## Model Comparison

| Feature | Original LSTM | LSTM with Attention | NNPG |
|---------|---------------|-------------------|------|
| **Complexity** | Low | High | Very Low |
| **Parameters** | ~50K | ~200K-500K | ~10K |
| **Training Time** | Fast | Slower | Very Fast |
| **Memory Usage** | Low | Higher | Very Low |
| **Accuracy** | Good | Better | Basic |
| **Temporal Modeling** | Yes | Yes (Enhanced) | No |
| **Attention Mechanism** | No | Yes | No |
| **Configurable Depth** | No | Yes | No |

## Configuration Examples

### Basic Original Model
```yaml
model_args:
  model_name: "glucose_lstm"

train_args:
  proposer_train_batch_size: 64
  proposer_num_epochs: 10
  proposer_learning_rate: 0.001
```

### Advanced Attention Model
```yaml
model_args:
  model_name: "glucose_lstm_attention"

train_args:
  proposer_train_batch_size: 16  # Smaller batch for larger model
  proposer_num_epochs: 15
  proposer_learning_rate: 0.0005  # Lower LR for stability
  proposer_train_weight_decay: 0.05
```

> Architecture-level parameters (`hidden_size`, `num_layers`, etc.) are currently
> set via class defaults. See `model/glucose_lstm.py` to adjust them.

## Choosing the Right Model

### Use Original LSTM when:
- ✅ You want to preserve the original model structure
- ✅ You have limited computational resources
- ✅ You need fast training and inference
- ✅ You're working with smaller datasets
- ✅ You want reproducible results with the original architecture

### Use LSTM with Attention when:
- ✅ You want the best possible prediction accuracy
- ✅ You have sufficient computational resources
- ✅ You're working with complex temporal patterns
- ✅ You need to capture long-range dependencies
- ✅ You're conducting research or advanced applications

### Migration Path

If you're currently using the original model and want to try the attention version:

1. **Start with your current configuration** using `glucose_lstm`
2. **Benchmark your baseline** performance
3. **Switch to attention model** by changing `model_name` to `glucose_lstm_attention`
4. **Gradually increase complexity** by adjusting `num_layers`, `hidden_size`, etc.
5. **Compare results** and choose the best performing configuration

## Performance Tips

### For Original LSTM:
- Keep `hidden_size` between 32-128 for best balance
- Use higher learning rates (0.001-0.003)
- Larger batch sizes work well (64-128)

### For Attention LSTM:
- Start with `hidden_size` of 64-128
- Use 2-4 layers for optimal performance
- Apply dropout (0.2-0.4) to prevent overfitting
- Use lower learning rates (0.0003-0.001)
- Smaller batch sizes (16-32) often work better
- Enable layer normalization for stability

## Advanced Features (Attention Model Only)

### Custom Prediction Head
The `GlucoseLSTMAttention` constructor accepts a `prediction_head_layers` parameter:
```python
model = GlucoseLSTMAttention(input_size=24, prediction_head_layers=[256, 128, 64, 32])
```

### Attention Visualization
The attention model supports returning attention weights for visualization:
```python
predictions, attention_weights = model(X, return_attention=True)
```

### Model Information
Get detailed model information:
```python
model_info = model.get_model_info()
print(f"Total parameters: {model_info['total_parameters']:,}")
print(f"Model size: {model_info['model_size_mb']:.2f} MB")
```

## Troubleshooting

### Common Issues:

1. **Out of Memory with Attention Model**:
   - Reduce `hidden_size` or `num_layers`
   - Decrease batch size
   - Reduce sequence length

2. **Training Instability**:
   - Enable layer normalization
   - Reduce learning rate
   - Increase dropout

3. **Poor Convergence**:
   - Check data quality and normalization
   - Adjust learning rate schedule
   - Verify model configuration

### Best Practices:

- Always start with the original model as baseline
- Use validation loss to guide model selection
- Monitor clinical metrics (TIR, Clarke Grid) for medical relevance
- Consider computational constraints in federated learning scenarios 