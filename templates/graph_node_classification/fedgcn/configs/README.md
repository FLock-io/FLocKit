<div align="center">

# FedGCN Configuration Reference

</div>

This document describes the configuration parameters for the **Graph Node Classification** template (FedGCN). See [`fedgcn.yaml`](fedgcn.yaml) for a complete working example.

## Key Parameters

|       Category        | Parameter                       | Default                | Type   | Description                                                  |
|:---------------------:|:--------------------------------|:-----------------------|:------:|:-------------------------------------------------------------|
|     common_args       | template_name                   | `"graph_node_classification"` | str | Template registry key (must match exactly)              |
|                       | project_name                    | `"FLock_fedgcn"`       | str    | Project name for experiment tracking                         |
|                       | run_mode                        | `"simulation"`         | str    | `"simulation"` or `"production"`                             |
|                       | random_seed                     | `42`                   | int    | Global random seed                                           |
|                       | enable_seed                     | `false`                | bool   | Enable deterministic seeding                                 |
|      data_args        | data_path                       | `"data/cora"`          | str    | Path to graph dataset (directory or file)                    |
|                       | class_labels                    | (Cora labels)          | list   | Canonical class label list for consistent label mapping      |
|                       | num_classes                     | `7`                    | int    | Total number of classes                                      |
|                       | train_ratio                     | `0.6`                  | float  | Fraction of nodes for training                               |
|                       | val_ratio                       | `0.2`                  | float  | Fraction of nodes for validation                             |
|                       | test_ratio                      | `0.2`                  | float  | Fraction of nodes for testing                                |
|     model_args        | model_name                      | `"simple_gcn"`         | str    | GCN model type                                               |
|                       | device                          | `"auto"`               | str    | Compute device: `"auto"`, `"cuda"`, `"cpu"`                  |
|     train_args        | proposer_num_epochs             | `2`                    | int    | Local training epochs per FL round                           |
|                       | proposer_learning_rate          | `0.005`                | float  | Learning rate                                                |
|                       | proposer_train_optimizer_name   | `"adam"`               | str    | Optimizer: `"adam"`, `"adamw"`, `"sgd"`                      |
|                       | proposer_train_weight_decay     | `5e-4`                 | float  | L2 weight decay                                              |
|                       | federated_optimizer_name        | `"fedavg"`             | str    | Federated aggregation method                                 |
|  evaluation_args      | voter_val_set_size              | `5`                    | int    | Number of validation voters                                  |
|                       | eval_metric                     | `"accuracy"`           | str    | Evaluation metric: `"accuracy"` or `"loss"`                  |
|   tracking_args       | output_root                     | `"output"`             | str    | Root directory for output files                              |
|                       | checkpoint_save_dir             | `"checkpoints/fedgcn"` | str   | Checkpoint save directory                                    |

## Usage

```bash
python main.py --conf templates/graph_node_classification/fedgcn/configs/fedgcn.yaml
```
