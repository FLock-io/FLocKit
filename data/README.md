# Data Directory

This directory is the default location for local datasets used by FLocKit templates. It is **not** committed to version control (contents are git-ignored) — only this README is tracked.

## Expected Layout

Place your data files here according to the template you are using:

| Template                    | Expected Data                                          | Example Path                 |
|-----------------------------|--------------------------------------------------------|------------------------------|
| **Time Series (Glucose)**   | Single-column CSV listing per-patient data file paths  | `data/adults5.csv`           |
| **Graph Node Classification** | Cora / CiteSeer graph datasets (PKL / NPZ / edge-list) | `data/cora/`               |
| **LLM Fine-tuning**        | Typically loaded from HuggingFace; local JSONL optional | `data/my_dataset.jsonl`     |
| **ASR**                     | Typically loaded from HuggingFace; client ID splits     | `data/asr_client_ids.json`  |

## Federated Client Splits

Data preparation scripts in `scripts/` generate client-split index files (JSON) that partition datasets across federated clients. These index files are also stored here or in a `data_splits/` subdirectory.

## Offline / Local Deployment

When using [FL-Alliance-Client](https://github.com/FLock-io/FL-Alliance-Client) in offline mode, model archives are stored under `data/shared/models/{hash}`. See the main [README](../README.md#pure-local--offline-mode-fl-alliance-client) for details.
