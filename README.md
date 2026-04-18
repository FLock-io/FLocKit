<div align="center">

<img src="assets/flock_logo_full.svg" alt="FLocKit" width="280" />

# FLocKit

_A [FLock.io](https://flock.io) project._

**Production-Grade Federated Learning Toolkit for the FLock Protocol**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![MLX](https://img.shields.io/badge/MLX-Apple%20Silicon-000000?logo=apple&logoColor=white)](https://ml-explore.github.io/mlx/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://docker.com)

---

**FLocKit** is a modular, template-based toolkit for building federated learning systems on the [FLock](https://flock.io) network.  
Pick a template, point it at your data, and deploy as a FLock node quickly.

[Getting Started](#-getting-started) · [Templates](#-templates) · [Architecture](#-architecture) · [Deployment](#-deployment) · [Extend](#-creating-a-new-template)

</div>

---

## Highlights

| | Feature | Description |
|:---:|---|---|
| **🔌** | **Plug-and-Play Templates** | Self-contained implementations for LLM, ASR, Time Series, and Graph tasks — ready to train |
| **⚙️** | **Configuration-Driven** | All tuning knobs live in YAML. Zero code changes between experiments |
| **🍎** | **Multi-Backend** | PyTorch (CUDA / CPU) and Apple MLX — auto-detected at runtime |
| **🔗** | **FLock Native** | Built-in Flask server speaks the FLock protocol out of the box |
| **📦** | **Shared Infrastructure** | FedAvg aggregation, serialisation, optimiser factory, device management — write once, use everywhere |
| **📋** | **Structured Logging** | `loguru`-based logging with `FLOCKIT_LOG_*` env-driven sinks (level / file / rotation / retention) and a `log_duration` helper for timed FL round events |
| **🐳** | **Docker-Ready** | Single `Dockerfile` for convenient containerised deployment |

---

## How It Works

<div align="center">
  <img src="assets/workflow_overview.png" alt="FLocKit Workflow" width="560" />
  <br/>
  <sub>Each client trains locally, exchanges model updates through the FLock protocol, and earns incentives.</sub>
</div>

<br/>

```
┌─────────────────────────────────────────────────────────────────┐
│                     FLock Network (Blockchain)                  │
│                                                                 │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐                 │
│   │ Client A │    │ Client B │    │ Client C │   ...            │
│   └────┬─────┘    └────┬─────┘    └────┬─────┘                 │
│        │               │               │                        │
│   ┌────▼───────────────▼───────────────▼────┐                  │
│   │          FlockSDK  (Flask HTTP)         │                  │
│   │   POST /call  { train | evaluate |      │                  │
│   │              aggregate | get_model_info }│                  │
│   └────────────────────┬────────────────────┘                  │
│                        │                                        │
│   ┌────────────────────▼────────────────────┐                  │
│   │       FlockModel  (Abstract Interface)  │                  │
│   │  init_dataset · train · evaluate ·      │                  │
│   │  aggregate · get_model_info             │                  │
│   └────────────────────┬────────────────────┘                  │
│                        │                                        │
│   ┌────────────────────▼────────────────────┐                  │
│   │         Template Implementation         │                  │
│   │  (LLM / ASR / TimeSeries / Graph)       │                  │
│   └─────────────────────────────────────────┘                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.11+**
- CUDA-capable GPU (recommended) or Apple Silicon Mac
- [HuggingFace account](https://huggingface.co) (for model/dataset access)

### 1. Install

```bash
git clone https://github.com/FLock-io/FLocKit.git
cd FLocKit

# Option A: using uv (recommended)
uv sync

# Option B: using pip
pip install -r requirements.txt
```

### 2. Choose a Template & Run

```bash
# LLM Fine-tuning (LoRA / QLoRA)
python main.py --conf templates/llm_finetuning/configs/qwen2_5_7B_instruct_aya_zsm.yaml

# Automatic Speech Recognition (Whisper)
python main.py --conf templates/automatic_speech_recognition/configs/asr_whisper_small_sarawakmalay_fedavg.yaml

# Time Series Prediction (Glucose LSTM)
python main.py --conf templates/time_series_prediction/glucose_prediction/configs/glucose_prediction.yaml

# Graph Node Classification (FedGCN)
python main.py --conf templates/graph_node_classification/fedgcn/configs/fedgcn.yaml
```

### 3. Override Any Parameter from CLI

```bash
python main.py \
    --conf templates/llm_finetuning/configs/qwen2_5_7B_finetune.yaml \
    common_args.run_mode=simulation \
    train_args.proposer_num_epochs=5 \
    train_args.proposer_learning_rate=2e-5
```

---

## 📦 Templates

FLocKit ships with four production-ready templates:

### LLM Fine-tuning

> `templates/llm_finetuning/`

Fine-tune large language models with **LoRA / QLoRA** in a federated setting. Supports any HuggingFace causal LM.

| Capability | Details |
|---|---|
| Models | LLaMA 3, Qwen2.5, Mixtral, TinyLlama, and any HuggingFace causal LM |
| Methods | LoRA, QLoRA (4-bit / 8-bit quantisation via `bitsandbytes`) |
| Backends | PyTorch (CUDA) and **MLX** (Apple Silicon — auto-detected) |
| Data | HuggingFace datasets, local JSONL, instruction-tuning formats |
| Prompters | Alpaca, ChatML, Vicuna, and custom prompt templates |
| Configs | 6 ready-to-use YAML configurations |

### Automatic Speech Recognition

> `templates/automatic_speech_recognition/`

Federated fine-tuning of OpenAI **Whisper** models with WER/CER evaluation.

| Capability | Details |
|---|---|
| Models | Whisper (small, medium, large) via HuggingFace |
| Methods | Full fine-tuning or decoder-only, with optional PEFT/LoRA |
| Evaluation | Word Error Rate (WER) and Character Error Rate (CER) |
| Data | HuggingFace audio datasets, Sarawak Malay speech data |
| Configs | 3 ready-to-use YAML configurations (FedAvg, conservative, decoder-only) |

### Time Series Prediction

> `templates/time_series_prediction/glucose_prediction/`

LSTM-based glucose prediction for healthcare federated learning.

| Capability | Details |
|---|---|
| Models | `GlucoseLSTM`, `GlucoseLSTMAttention` (with multi-head attention) |
| Methods | Full model training with LR scheduling and gradient clipping |
| Evaluation | RMSE on sliding-window glucose prediction |
| Data | OhioT1DM and compatible glucose monitoring datasets |
| Configs | 1 ready-to-use YAML configuration |

### Graph Node Classification

> `templates/graph_node_classification/fedgcn/`

Federated Graph Convolutional Networks for node classification tasks.

| Capability | Details |
|---|---|
| Models | `SimpleGCN` (multi-layer graph convolution) |
| Methods | FedGCN — federated training on partitioned graph data |
| Evaluation | Accuracy on node classification |
| Data | Cora, CiteSeer, and custom graph datasets (PKL / NPZ / edge-list) |
| Configs | 1 ready-to-use YAML configuration |

---

## 🏗 Architecture

```
FLocKit/
│
├── main.py                          # Entry point — parse config → init → serve
├── bootstrap.py                     # Template initialisation orchestrator
├── arguments.py                     # CLI + YAML argument loader (OmegaConf)
├── constants.py                     # Project-wide constants & template registry keys
├── flockit_logger.py                # Centralised logging (loguru wrapper)
│
├── flock_sdk/                       # ─── SDK Layer (stable API) ───
│   ├── flock_model.py               #   FlockModel abstract base class
│   └── flock_sdk.py                 #   Flask HTTP server for FLock protocol
│
├── templates/                       # ─── Template Layer ───
│   ├── llm_finetuning/              #   LLM fine-tuning (LoRA / QLoRA / MLX)
│   ├── automatic_speech_recognition/#   Whisper ASR
│   ├── time_series_prediction/      #   Glucose LSTM prediction
│   ├── graph_node_classification/   #   FedGCN node classification
│   └── utils/                       #   Shared utilities
│       ├── aggregation.py           #     FedAvg aggregation (PyTorch + NumPy)
│       ├── serialization.py         #     State dict (de)serialisation
│       ├── optimizer_factory.py     #     Adam / AdamW / SGD factory
│       ├── device.py                #     Hardware detection & device mapping
│       ├── client_splits.py         #     Per-client dataset path / index helpers
│       ├── file_operations.py       #     tar.gz compression & extraction
│       ├── output_manager.py        #     Centralised output / checkpoint paths
│       ├── s3_storage_manager.py    #     AWS S3 integration
│       └── nami_cloud_manager.py    #     NAMI Cloud (S3-compatible) integration
│
├── local_tests/                     # Local FL simulation test scripts
├── scripts/                         # Data preparation & deployment utilities
└── Dockerfile                       # Production container image
```

### Layer Model

| Layer | Modules | Responsibility |
|-------|---------|----------------|
| **Entry** | `main.py`, `bootstrap.py`, `arguments.py` | Parse config, seed RNGs, resolve template, start server |
| **SDK** | `flock_sdk/` | Stable interface — `FlockModel` ABC + Flask HTTP bridge |
| **Templates** | `templates/<task>/` | Self-contained FL implementations per ML task |
| **Shared Utils** | `templates/utils/` | Task-agnostic infra: aggregation, serialisation, optimisers, device, output paths, client splits, file ops, S3 / NAMI cloud |

---

## ⚙️ Configuration

Every operational parameter is defined in YAML — no magic defaults buried in code.

```yaml
# Example: templates/llm_finetuning/configs/qwen2_5_7B_finetune.yaml

common_args:
  template_name: "llm_finetuning"
  project_name: "FLockLLM_finetune"
  run_mode: "simulation"               # "simulation" | "production"
  random_seed: 42

model_args:
  foundation_model_name: "Qwen/Qwen2.5-7B-Instruct"
  foundation_model_source: "huggingface"
  finetune_adapter: "qlora"            # "lora" | "qlora"
  lora_r: 16
  lora_alpha: 32

data_args:
  data_source: "huggingface"           # "huggingface" | "local"
  huggingface_dataset_name: "malaysia-ai/filtered-aya-dataset-zsm"

train_args:
  proposer_num_epochs: 1
  proposer_learning_rate: 0.0001
  proposer_train_batch_size: 16
  federated_optimizer_name: "fedavg"

evaluation_args:
  voter_val_set_size: 5
```

---

## 🐳 Deployment

### Docker

```bash
# Build
docker build -t flockit .

# Run with GPU support
docker run --gpus all -p 5000:5000 \
    -e HF_TOKEN=hf_your_token \
    -e FLOCKIT_CONF=templates/llm_finetuning/configs/qwen2_5_7B_finetune.yaml \
    flockit
```

> Production note: the default `main.py` server uses Flask's built-in runtime. For internet-facing production deployments, run behind a process manager / reverse proxy.

### FLock Network

Once the SDK server is running, it exposes a single HTTP endpoint that the FLock protocol coordinator calls:

```
POST /call
Content-Type: application/json

{
  "method": "train" | "evaluate" | "aggregate" | "get_model_info",
  "parameters": "<base64-encoded model weights>"
}
```

The `FlockSDK` handles serialisation, error recovery, and loss validation automatically.

### Pure Local / Offline Mode (FL-Alliance-Client)

When deploying to a **fully local** environment (no internet, air-gapped or LAN-only), you use [FL-Alliance-Client](https://github.com/FLock-io/FL-Alliance-Client) to run the local chain and clients. A key requirement is `MODEL_DEFINITION_HASH`, which is defined and used in the FL-Alliance-Client repo.

**What is `MODEL_DEFINITION_HASH`?**  
It is the SHA-256 hash of your model archive (`model.tar.gz`). The FL-Alliance-Client deployer writes this hash into the FlockTask contract; clients then load the model from `data/shared/models/{hash}`.

**How to obtain it from FLocKit:**

1. **Adapt the task** by setting `FLOCKIT_CONF` to your desired config:

   ```bash
   # Example: pick a different template config at runtime
   docker run --gpus all -p 5000:5000 \
     -e FLOCKIT_CONF=templates/time_series_prediction/glucose_prediction/configs/glucose_prediction.yaml \
     flockit
   ```

2. **Package the entire FLocKit** (not just a single model) into `model.tar.gz`:

   The archive root should contain `main.py`, `templates/`, and the rest of the
   project files directly. Do **not** wrap them under an extra `FLocKit/`
   directory in the archive.

   Output must go **outside** the source directory to avoid "Can't add archive to itself":

   ```bash
   # From the FLocKit repo root — output to parent directory
   cd FLocKit/
   tar -czf ../model.tar.gz .
   # model.tar.gz is created in the parent directory
   ```

   > **Dev mode (S3)**: Use `python scripts/build_and_upload_s3.py --storage s3` — it always packages the full FLocKit repository root (archive root starts at `main.py`, not `FLocKit/main.py`) and uploads to S3, then prints the hash for `make chain`. You can run it from any working directory; use `--source-dir` only if you need to override the source path explicitly.

3. **Compute the SHA-256 hash** (from parent dir, since `model.tar.gz` is there):

   ```bash
   cd ..
   # Linux
   sha256sum model.tar.gz
   # macOS
   shasum -a 256 model.tar.gz
   # Example output: 6c13c6659f3865ef176cc9cc695c99cd901c78b1bf150f6bb6cd7b4703fa1489  model.tar.gz
   ```

4. **Use the hash in FL-Alliance-Client** when starting the local chain:

   ```bash
   # In FL-Alliance-Client repo
   make chain MODEL_DEFINITION_HASH=6c13c6659f3865ef176cc9cc695c99cd901c78b1bf150f6bb6cd7b4703fa1489
   ```

5. **For offline mode**, place the archive in shared storage **before** starting clients:

   ```bash
   mkdir -p data/shared/models
   cp model.tar.gz data/shared/models/<hash>   # filename = hash, no extension
   ```

For full details (Dev vs Offline mode, shared storage setup, LAN deployment), see the [FL-Alliance-Client Local Chain Simulation](https://github.com/FLock-io/FL-Alliance-Client/blob/main/docs/local-chain-simulation.md) documentation.

---

## 🧪 Local Testing

Simulate federated learning locally before deploying to the FLock network:

```bash
# Run any template with 3 clients for 3 rounds
python local_tests/test_llm.py
python local_tests/test_asr.py
python local_tests/test_time_series.py
python local_tests/test_gnn.py

# Custom configuration
python local_tests/run_local_test.py \
    --config templates/llm_finetuning/configs/qwen2_5_7B_finetune.yaml \
    --num_clients 5 \
    --num_rounds 10
```

---

## 🔧 Creating a New Template

Extend FLocKit with your own ML task in five steps:

**1. Scaffold the directory**

```
templates/my_task/
├── __init__.py
├── setup.py                 # Template init function
├── flock_model_my_task.py   # FlockModel implementation
└── configs/
    └── default.yaml
```

**2. Implement the `FlockModel` interface**

```python
from flock_sdk import FlockModel

class FLockModelMyTask(FlockModel):
    def init_dataset(self, dataset_path: str) -> None:
        """Load and prepare local data."""
        ...

    def train(self, parameters: bytes | None, *, comm_round_idx: int | None = None) -> bytes:
        """Run one round of local training. Return updated weights."""
        ...

    def evaluate(self, parameters: bytes | None) -> float:
        """Evaluate global parameters locally. Return loss."""
        ...

    def aggregate(self, parameters_list: list[bytes], *, comm_round_idx: int | None = None) -> bytes:
        """Merge client updates (e.g. FedAvg). Return merged weights."""
        ...
```

**3. Create the setup function**

```python
# templates/my_task/setup.py
def my_task_init(args):
    from .flock_model_my_task import FLockModelMyTask
    return FLockModelMyTask(args, verbose=True)
```

**4. Register the template**

```python
# templates/__init__.py
TEMPLATE_REGISTRY["my_task"] = "templates.my_task.setup.my_task_init"
```

**5. Use shared utilities** — don't reinvent the wheel:

```python
from templates.utils.aggregation import fedavg_aggregate_torch
from templates.utils.serialization import serialize_torch_state, deserialize_torch_state
from templates.utils.optimizer_factory import create_optimizer
from templates.utils.device import resolve_torch_device
```

---

## 📁 Data Preparation

Pre-built scripts for partitioning datasets across federated clients:

```bash
# LLM — partition Aya ZSM dataset into 8 IID clients
python scripts/prepare_llm_aya_zsm_client_ids.py --num_clients 8 --mode iid --out_dir ./data_splits/aya

# ASR — partition Sarawak Malay speech data
python scripts/prepare_asr_sarawakmalay_whisper_format_client_ids.py --num_clients 4 --out_dir ./data_splits/asr

# LLM — partition Malay dialect instruction data
python scripts/prepare_llm_malay_dialect_sarawak_client_ids.py --num_clients 4 --mode iid --out_dir ./data_splits/sarawak
```

---

## License

FLocKit is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for the full text.

---

<div align="center">
  <sub>Built with care by the <a href="https://flock.io">FLock.io</a> team.</sub>
</div>
