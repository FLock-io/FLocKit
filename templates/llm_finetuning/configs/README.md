<div align="center">

# LLM Fine-tuning Configuration Reference

</div>

This document describes every configuration parameter accepted by the
**LLM Fine-tuning** template. The list is generated from the live code paths
(`setup.py`, `flock_model_llm_finetune.py`, `model_loader.py`,
`data_utils/loader.py`, `trainer.py`, `mlx_trainer.py`) and is kept in
sync with the YAML files in this directory.

## Available Configurations

| Configuration | Backbone | Adapter | Notes |
|---|---|---|---|
| `qwen2_5_7B_finetune.yaml` | `Qwen/Qwen2.5-7B-Instruct` | QLoRA | Aya ZSM (Malay) |
| `qwen2_5_7B_instruct_aya_zsm.yaml` | `Qwen/Qwen2.5-7B-Instruct` | QLoRA | Aya ZSM (Malay) |
| `qwen2_5_72B_finetune.yaml` | `Qwen/Qwen2.5-72B-Instruct` | QLoRA | Multi-GPU |
| `qwen2_7B_finetune.yaml` | `Qwen/Qwen2-7B` | QLoRA | – |
| `llama3_8B_instruct_malay_dialect_sarawak.yaml` | `meta-llama/Meta-Llama-3-8B-Instruct` | QLoRA | Sarawak Malay |
| `llama7b_finetune_mlx.yaml` | LLaMA-7B | LoRA | Apple Silicon (MLX) |

## Parameter Reference

### `common_args`

| Parameter | Default | Type | Options | Description |
|---|---|---|---|---|
| `template_name` | `"llm_finetuning"` | str | – | Template registry key (must match) |
| `project_name` | `"FLockLLM_finetune"` | str | – | Experiment / project name |
| `tokenizers_parallelism` | `false` | bool | `true` / `false` | Sets `TOKENIZERS_PARALLELISM` to silence HF fork warnings |
| `run_mode` | `"simulation"` | str | `"simulation"`, `"production"` | Local simulation vs FLock network deployment |
| `random_seed` | `42` | int | – | Global seed used when seeding is enabled |
| `prefer_mlx` | `true` | bool | – | When on Apple Silicon, auto-select the MLX backend if usable |

### `data_args`

| Parameter | Default | Type | Options | Description |
|---|---|---|---|---|
| `data_source` | `"huggingface"` | str | `"huggingface"`, `"local"` | Where to load the dataset from |
| `data_path` | `""` | str | – | Local JSON/JSONL path or directory (used when `data_source="local"`) |
| `data_indices_path` | `""` | str | – | Optional JSON/JSONL of row indices for client-split selection |
| `huggingface_dataset_name` | `""` | str | – | HF dataset id (used when `data_source="huggingface"`) |
| `huggingface_dataset_config` | `null` | str | – | Optional HF subset/config name |
| `huggingface_dataset_split` | `"train"` | str | `"train"`, `"validation"`, `"test"`, … | HF split to load |
| `huggingface_dataset_data_files` | `null` | str/list/dict | – | HF `data_files` selector (e.g. `["sarawak-*.jsonl"]`) |
| `dataset_filter_column` | `null` | str | – | Optional column name for row-level filtering |
| `dataset_filter_value` | `null` | str | – | Required value for `dataset_filter_column` (case-insensitive) |
| `prefer_ms_for_malay` | `false` | bool | – | Prefer Malay (`*_ms`) columns when both English and Malay are present |

> **Note on schema drift**: some community datasets expose inconsistent
> column sets across files (e.g. `question/answer` vs `question_ms/answer_ms`,
> or mixed flat/chat formats). `DatasetLoader` normalises these where
> possible and refuses to flat-cast nested chat columns
> (`messages` / `conversations`).

### `model_args`

| Parameter | Default | Type | Options | Description |
|---|---|---|---|---|
| `foundation_model_name` | – | str | any HF causal-LM id | Foundation model identifier |
| `foundation_model_source` | `"huggingface"` | str | `"huggingface"` | Only HuggingFace is currently implemented (`setup.py` raises on others) |
| `foundation_model_trust_remote_code` | `true` | bool | – | Forwarded to `AutoModelForCausalLM.from_pretrained` |
| `device_map` | `"auto"` | str / dict | `"auto"`, `"cuda:0"`, `"cpu"`, `"mps"`, `{"" : 0}`, … | HuggingFace device map override |
| `device` | `null` | str | – | Convenience alias for single-device runs (resolved by `DeviceManager`) |
| `bnb_4bit_cpu_offload` | `false` | bool | – | Enable bitsandbytes CPU offload (only useful when GPU VRAM is tight) |
| `finetune_adapter` | `"qlora"` | str | `"lora"`, `"qlora"`, `"none"`, `"base"` | LoRA / 4-bit QLoRA / no adapter (inference only) |
| `lora_r` | `16` | int | – | LoRA rank |
| `lora_alpha` | `32` | int | – | LoRA scaling |
| `lora_dropout` | `0.05` | float | – | LoRA dropout |
| `lora_target_modules` | `[]` | list[str] | e.g. `["q_proj","k_proj","v_proj","o_proj"]` | Empty list ⇒ auto-discover all quantised linears |
| `lora_include_lm_head` | `false` | bool | – | When auto-discovering, also attach LoRA to `lm_head`. Defaults to **false** to follow the QLoRA convention (Dettmers et al. 2023). |
| `resume_adapter_file` | `""` | str | – | Path to a previously trained adapter to resume from (`""` to skip) |
| `tokenizer_settings.use_pretrained_tokenizer` | `true` | bool | – | **Deprecated.** No-op since the loader now always uses `AutoTokenizer.from_pretrained`. Retained for backward config compatibility. |
| `tokenizer_settings.pretrained_tokenizer_name` | – | str | – | Reserved metadata; current loader always tokenises from `foundation_model_name`. |
| `tokenizer_settings.chat_format` | `null` | str | – | Only used when reloading a pretrained LoRA via `lora_name`; for normal training the model's bundled chat template (e.g. ChatML for Qwen, Llama-3 template for Llama) is used as-is. |

> **CUDA device selection**: for single-process k-bit training, prefer
> `CUDA_VISIBLE_DEVICES=...` before launching `main.py` over hand-rolled
> `device_map` overrides — the loader will already pin a single device when
> `bnb_4bit_*` / k-bit is active.

### `train_args`

| Parameter | Default | Type | Options | Description |
|---|---|---|---|---|
| `proposer_train_batch_size` | `16` | int | – | Effective per-client batch size (drives `gradient_accumulation_steps = batch / micro_batch`) |
| `proposer_train_micro_batch_size` | `1` | int | – | Per-device micro-batch size (forward/backward unit) |
| `proposer_num_epochs` | `1` | int | – | Local epochs per FL round |
| `proposer_learning_rate` | `1e-4` | float | – | Base learning rate |
| `proposer_val_set_size` | `16` | int | – | Validation set size (legacy; eval split is now driven by `proposer_train_eval_split_ratio`) |
| `proposer_save_steps` | `3` | int | – | Reserved by the framework |
| `proposer_train_eval_split_ratio` | `0.1` | float | `[0.0, 1.0)` | Fraction of the local dataset reserved for evaluation; `0` ⇒ no eval split |
| `proposer_train_group_by_length` | `false` | bool | – | Length bucketing for fewer pad tokens |
| `proposer_train_optimizer_name` | `"paged_adamw_8bit"` | str | `"adamw"`, `"paged_adamw_8bit"`, `"adamw_8bit"`, `"adam"`, `"sgd"`, `"adafactor"` | `paged_adamw_8bit` requires CUDA + bitsandbytes; the MLX backend transparently falls back to AdamW when an 8-bit optimiser is requested |
| `proposer_train_lr_scheduler_type` | `"constant"` | str | `"constant"`, `"linear"`, `"cosine"` | LR schedule |
| `proposer_train_warmup_steps` | `1` | int | – | Warm-up steps |
| `proposer_train_weight_decay` | `0.01` | float | – | L2 weight decay |
| `block_size` | `1024` | int | – | Tokeniser truncation length used by `tokenize_and_build_labels` and `SFTConfig.max_seq_length` |
| `cutoff_len` | `1024` | int | – | Hard truncation cap used by the MLX path |
| `federated_optimizer_name` | `"fedavg"` | str | `"fedavg"` | Federated aggregation method (only FedAvg is implemented) |

### `evaluation_args`

| Parameter | Default | Type | Options | Description |
|---|---|---|---|---|
| `voter_val_set_size` | `5` | int | – | Voter-side validation size |
| `eval_every_round` | `true` | bool | – | Whether the framework runs `evaluate()` after each round |
| `global_eval_micro_batch_size` | `1` | int | `>= 1` | Per-device micro-batch size for global eval (VRAM-sensitive) |

### `tracking_args`

| Parameter | Default | Type | Options | Description |
|---|---|---|---|---|
| `output_root` | `"output"` | str | – | Root directory for outputs / artefacts |
| `finetune_adapter_checkpoint_save_dir` | – | str | – | Where aggregated adapter checkpoints are written each round |
| `proposer_train_gradient_checkpointing` | `true` | bool | – | Forwarded to the trainer; saves memory at the cost of ~30% step time |
| `proposer_train_logging_steps` | `10` | int | – | Logging cadence |
| `proposer_model_save_steps` | `40` | int | – | Step interval for in-round checkpoint saves |
| `save_total_limit` | `3` | int | – | Maximum number of in-round checkpoints to keep |

### `prompter_args`

| Parameter | Default | Type | Options | Description |
|---|---|---|---|---|
| `prompter_type` | `"basic"` | str | `"basic"`, `"template"`, `"chat"` | Selects `BasicPrompter`, `TemplatePrompter`, or `ChatPrompter` |
| `prompt_template_name` | `""` | str | e.g. `"alpaca"`, `"alpaca_short"`, `"vigogne"`, `"alpaca_legacy"` | Required when `prompter_type="template"`; matches a JSON file under `prompters/prompt_templates/` |

> The dataset-level chat template (when the tokeniser ships one, e.g. Qwen
> ChatML or Llama-3) is always preferred over the prompter for SFT
> formatting; the prompter only kicks in for plain instruction/QA / chat
> datasets that do not have a tokeniser-side template.

## Backend Notes

* **Mixed precision** is auto-selected per host: bf16 on CUDA Ampere+, fp16
  on older CUDA, fp32 on CPU/MPS. There is no `fp16` / `bf16` config knob —
  the trainer enforces what the runtime can actually support.
* **MLX** auto-activates on Apple Silicon when `prefer_mlx` is true and the
  MLX runtime is installed. The MLX trainer now honours
  `gradient_accumulation_steps` and the SFT label mask, so absolute losses
  are numerically comparable with the PyTorch backend.
* **QLoRA on MLX** is not supported (4-bit bitsandbytes is CUDA-only). The
  template silently downgrades `qlora` ⇒ `lora` on Apple Silicon and
  emits a warning.

## Usage

```bash
python main.py --conf templates/llm_finetuning/configs/qwen2_5_7B_finetune.yaml
```
