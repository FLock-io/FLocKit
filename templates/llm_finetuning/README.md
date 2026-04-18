# LLM Fine-tuning Template
<p align="center">
<a href=""><img src="../../assets/workflow_overview.png" alt="Workflow" width="350px"></a>
</p>

<p align="center">
<b> FLocKit LLM Fine-tuning enables decentralized fine-tuning of large language models via the FLock protocol, with on-device data privacy and rewards for individual contributions.</b>
</p>

<p align="center">
<img src="https://img.shields.io/badge/python-3.11-blue?style=round-square&logo=Python&color=3776AB" alt="Python" >
<img src="https://img.shields.io/badge/pytorch-latest-orange?style=round-square&logo=PyTorch&color=EE4C2C" alt="Pytorch" >
<a href="https://timothyshen1.gitbook.io/flock.io/"><img src="https://img.shields.io/badge/document-English-blue.svg" alt="EN doc"></a>
</p>

This template provides functionality for fine-tuning large language models
(LLMs) using the FLocKit framework. It supports federated learning with
LoRA / QLoRA across CUDA, CPU, and Apple Silicon (MLX) hosts.

## Features

- HuggingFace causal-LM backbones (LLaMA-3, Qwen2.5, Mistral / Mixtral, TinyLlama, …)
- Parameter-efficient finetuning via **LoRA** (PyTorch + MLX) and **QLoRA**
  (PyTorch CUDA only, 4-bit `bitsandbytes`)
- SFT loss masking on prompt tokens (chat template aware) on **both**
  PyTorch and MLX backends
- Real **gradient accumulation** on PyTorch *and* MLX, so effective batch
  size is identical regardless of host hardware
- FedAvg aggregation over LoRA adapter weights
- Auto-discovered LoRA target modules following the QLoRA convention
  (`lm_head` excluded by default; opt in via `lora_include_lm_head`)
- Adapter checkpointing per FL round

## Apple Silicon Acceleration (MLX)

When running on an Apple Silicon Mac with the MLX runtime installed, the
template auto-selects the MLX backend (controlled by `common_args.prefer_mlx`,
default `true`).

### What MLX gives you

- **Native Metal execution** — no PyTorch / MPS detour; direct use of Apple's
  Metal compute kernels via the MLX framework
- **Unified memory** — much higher achievable batch sizes for the same
  device VRAM compared to MPS
- **LoRA parity** — the MLX trainer now mirrors the PyTorch trainer's
  semantics: SFT label masking, gradient accumulation, and per-token loss
  averaging all match. Eval loss is numerically comparable across backends.

### Requirements

1. Apple Mac with M-series chip (M1 / M2 / M3 / …)
2. macOS 12 (Monterey) or newer
3. `mlx` and `mlx-lm` installed (auto-installed on compatible hardware via
   `requirements.txt`)

## Configuration

Minimum LoRA finetuning config (see `configs/README.md` for the full
reference, and the YAML files in `configs/` for working examples):

```yaml
common_args:
  template_name: llm_finetuning
  prefer_mlx: true        # ignored on non-Apple-Silicon hosts

data_args:
  data_source: huggingface
  huggingface_dataset_name: malaysia-ai/filtered-aya-dataset-zsm

model_args:
  foundation_model_name: mistralai/Mistral-7B-v0.1
  finetune_adapter: lora
  lora_r: 8
  lora_alpha: 16
  lora_dropout: 0.1
  lora_target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
  lora_include_lm_head: false   # QLoRA convention; set true to opt in

train_args:
  proposer_train_batch_size: 64        # effective batch
  proposer_train_micro_batch_size: 1   # forward/backward unit
  proposer_num_epochs: 3
  proposer_learning_rate: 2e-4
```

`gradient_accumulation_steps` is derived automatically as
`proposer_train_batch_size / proposer_train_micro_batch_size` and is honoured
by both the PyTorch (`SFTTrainer`) and MLX backends.

## Implementation Notes

- **Trainer selection** lives in `factory.py`. The factory picks `MLXTrainer`
  when MLX is available *and* the user hasn't disabled it; otherwise it
  returns the PyTorch `Trainer` wrapping `trl.SFTTrainer`.
- **`MLXLoRALinear`** (aliased from `mlx_utils.models.LoRALinear`) is the
  core LoRA adapter layer for MLX linear projections.
- **`MLXTrainer`** (`mlx_trainer.py`) implements the MLX training loop with
  proper gradient accumulation and SFT-aware loss masking.
- **`DeviceManager`** / `is_mlx_runtime_available` detect Apple Silicon and
  validate MLX readiness at runtime.
- **Tokenisation labels** are produced by
  `data_utils.tokenization.tokenize_and_build_labels`, which masks the
  prompt span using the longest common token prefix between
  `prompt-only` and `prompt+response` encodings — robust to chat-template
  driven tokeniser drift.

## Usage

The PyTorch backend is selected automatically on CUDA / CPU hosts:

```bash
python main.py --conf templates/llm_finetuning/configs/qwen2_5_7B_finetune.yaml
```

On Apple Silicon, an MLX-oriented LoRA config is recommended:

```bash
python main.py --conf templates/llm_finetuning/configs/llama7b_finetune_mlx.yaml
```

> **Caveat (MLX + QLoRA):** if a config requests `finetune_adapter: qlora`
> on Apple Silicon, the runtime emits a warning and downgrades to `lora`
> because 4-bit QLoRA depends on CUDA-only `bitsandbytes`.

## Known Limitations

- **QLoRA is CUDA-only.** The MLX path silently downgrades `qlora` to
  `lora` and the CPU-only path raises if `bitsandbytes` cannot find a CUDA
  build. Use `finetune_adapter: lora` on non-CUDA hosts.
- **Multi-turn chat datasets are flattened to a single turn.** Datasets
  with `messages` / `conversations` schemas are normalised into a single
  user / assistant pair by `chat_normalizer.extract_single_turn`. True
  multi-turn SFT is not yet implemented.
- **Aggregation is plain FedAvg.** No FedProx, FedYogi, secure aggregation,
  DoRA, or LoRA-merge-then-average yet — these are on the roadmap.
- **Sequence packing is disabled** in `SFTConfig` to keep label-mask
  alignment trivially correct. This trades some throughput for correctness.
