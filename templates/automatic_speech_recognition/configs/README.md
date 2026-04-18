<div align="center">

# ASR Whisper Configuration Reference

</div>

This document describes the configuration parameters for the **Automatic Speech Recognition** template (Whisper fine-tuning). See the YAML files in this directory for complete working examples.

## Available Configurations

| Configuration                                    | Description                                      |
|--------------------------------------------------|--------------------------------------------------|
| `asr_whisper_small_sarawakmalay_fedavg.yaml`     | Whisper-small + FedAvg with LoRA                 |
| `asr_whisper_small_sarawakmalay_conservative.yaml`| Conservative training settings for stability     |
| `asr_whisper_small_sarawakmalay_fedavg_decoder.yaml` | Decoder-only fine-tuning variant             |

## Key Parameters

|       Category        | Parameter                  | Type   | Description                                                  |
|:---------------------:|:---------------------------|:------:|:-------------------------------------------------------------|
|     common_args       | template_name              | str    | Must be `"automatic_speech_recognition"`                     |
|                       | datasets_audio_backend     | str    | Audio backend: `"soundfile"`, `"sox"`, or `""`               |
|                       | run_mode                   | str    | `"simulation"` or `"production"`                             |
|      data_args        | data_source                | str    | `"huggingface"` or `"local"`                                 |
|                       | dataset_name               | str    | HuggingFace dataset identifier                               |
|                       | data_indices_path          | str    | Client-split index JSON file path                            |
|                       | sampling_rate              | int    | Target audio sample rate (Whisper expects 16000)             |
|                       | max_audio_len_seconds      | int    | Max audio clip length (longer clips are skipped)             |
|     model_args        | model_name                 | str    | Whisper model ID (e.g. `"openai/whisper-small"`)             |
|                       | language                   | str    | ISO 639-1 language code (e.g. `"ms"`, `"en"`)               |
|                       | freeze_encoder             | bool   | Freeze encoder to prevent catastrophic forgetting            |
|                       | finetune_method            | str    | `"full"` or `"lora"`                                        |
|                       | lora_r                     | int    | LoRA rank                                                    |
|                       | lora_alpha                 | int    | LoRA scaling factor                                          |
|     train_args        | learning_rate              | float  | Base learning rate                                           |
|                       | batch_size                 | int    | Training batch size per device                               |
|                       | num_epochs                 | int    | Local training epochs per FL round                           |
|                       | federated_optimizer_name   | str    | Aggregation method (`"fedavg"`)                              |
|  evaluation_args      | eval_batch_size            | int    | Evaluation batch size                                        |
|                       | best_metric                | str    | Reserved metadata field for downstream tooling; current ASR runtime does not consume it directly |

## Usage

```bash
python main.py --conf templates/automatic_speech_recognition/configs/asr_whisper_small_sarawakmalay_fedavg.yaml
```
