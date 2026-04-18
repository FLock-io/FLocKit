<div align="center">

# Glucose Prediction Configuration Reference

</div>

This document describes all configuration parameters for the **Time Series Prediction** template (glucose prediction). See [`glucose_prediction.yaml`](glucose_prediction.yaml) for a complete working example.

|         Category          | Parameter                            | Default                        |   Type    | Options                                          | Description                                                       |
|:-------------------------:|:-------------------------------------|:-------------------------------|:---------:|:-------------------------------------------------|:------------------------------------------------------------------|
|       common_args         | template_name                        | `"time_series_prediction"`     |    str    | -                                                | Template registry key (must match exactly)                        |
|                           | project_name                         | `"FLock_glucose_prediction"`   |    str    | -                                                | Project name for experiment tracking                              |
|                           | run_mode                             | `"simulation"`                 |    str    | `"simulation"`, `"production"`                   | Execution mode                                                    |
|                           | random_seed                          | `42`                           |    int    | -                                                | Global random seed for reproducibility                            |
|        data_args          | data_path                            | `"data/adults5.csv"`           |    str    | -                                                | Path to CSV listing per-patient data file paths                   |
|                           | num_previous_steps                   | `24`                           |    int    | -                                                | Number of past time steps used as model input                     |
|                           | prediction_window                    | `6`                            |    int    | -                                                | How many steps ahead to predict                                   |
|                           | train_ratio                          | `0.7`                          |   float   | 0.0–1.0                                         | Fraction of data for training + validation                        |
|                           | validation_split                     | `0.05`                         |   float   | 0.0–1.0                                         | Fraction of training portion reserved for validation              |
|                           | normalize_para                       | `100.0`                        |   float   | -                                                | Legacy normalization divisor for raw glucose values                |
|                           | use_feature_normalization            | `true`                         |   bool    | `true` / `false`                                 | Zero-mean, unit-variance normalization on input features          |
|                           | use_target_normalization             | `false`                        |   bool    | `true` / `false`                                 | Whether to normalize target values                                |
|                           | enable_data_quality_validation       | `false`                        |   bool    | `true` / `false`                                 | Enable strict data quality checks (missing values, range, variance)|
|                           | min_sequence_length                  | `30`                           |    int    | -                                                | Minimum required sequence length per patient                      |
|       model_args          | model_name                           | `"glucose_lstm"`               |    str    | `"glucose_lstm"`, `"glucose_lstm_attention"`, `"nnpg"` | Model architecture to use                                  |
|                           | model_source                         | `"init"`                       |    str    | `"init"`, `"local"`, `"huggingface"`             | Create new model, load from disk, or download from HuggingFace    |
|                           | device                               | `"auto"`                       |    str    | `"auto"`, `"cuda:0"`, `"cpu"`                    | Compute device for training                                       |
|       train_args          | proposer_train_batch_size            | `32`                           |    int    | -                                                | Training batch size per patient                                   |
|                           | proposer_val_batch_size              | `64`                           |    int    | -                                                | Validation batch size                                             |
|                           | proposer_test_batch_size             | `64`                           |    int    | -                                                | Test batch size                                                   |
|                           | proposer_num_epochs                  | `10`                           |    int    | -                                                | Local training epochs per FL round                                |
|                           | proposer_learning_rate               | `0.001`                        |   float   | -                                                | Learning rate                                                     |
|                           | proposer_train_optimizer_name        | `"adamw"`                      |    str    | `"adam"`, `"adamw"`, `"sgd"`                     | Optimizer for local training                                      |
|                           | proposer_train_weight_decay          | `0.01`                         |   float   | -                                                | L2 weight decay                                                   |
|                           | proposer_train_lr_scheduler_type     | `"cosine"`                     |    str    | `"constant"`, `"cosine"`, `"step"`               | Learning rate scheduler type                                      |
|                           | lr_scheduler_gamma                   | `0.5`                          |   float   | -                                                | Decay factor for StepLR (only used with `"step"` scheduler)       |
|                           | lr_scheduler_step_ratio              | `3.0`                          |   float   | -                                                | Step size = max(1, epochs / ratio) (only for `"step"` scheduler)  |
|                           | grad_clip_norm                       | `1.0`                          |   float   | -                                                | Maximum gradient norm for clipping                                |
|                           | federated_optimizer_name             | `"fedavg"`                     |    str    | `"fedavg"`                                       | Federated aggregation method                                      |
|     evaluation_args       | voter_val_set_size                   | `5`                            |    int    | -                                                | Number of validation voters (framework parameter)                 |
|      tracking_args        | output_root                          | `"output"`                     |    str    | -                                                | Root directory for all output files                               |
|                           | checkpoint_save_dir                  | `"checkpoints/glucose_prediction"` |  str  | -                                                | Directory for saving model checkpoints                            |
|                           | proposer_train_gradient_checkpointing| `true`                         |   bool    | `true` / `false`                                 | Recorded in config and logs today; not yet applied inside the glucose training loop |
|                           | proposer_train_logging_steps         | `5`                            |    int    | -                                                | Log training loss every N epochs                                  |
|                           | proposer_model_save_steps            | `10`                           |    int    | -                                                | Save model checkpoint every N epochs                              |

## Usage

```bash
python main.py --conf templates/time_series_prediction/glucose_prediction/configs/glucose_prediction.yaml
```
