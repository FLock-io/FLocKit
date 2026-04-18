# MLX LLM Implementations

This directory contains FLocKit's own MLX-based implementations for running LLMs on Apple Silicon. These are self-contained and do not depend on the external `mlx-lm` package.

## Contents

| Directory             | Description                                           |
|-----------------------|-------------------------------------------------------|
| `llama/`              | LLaMA model implementation and weight conversion      |
| `mistral/`            | Mistral model implementation and weight conversion    |
| `mixtral/`            | Mixtral (Mixture-of-Experts) implementation           |
| `gguf_llm/`          | GGUF format model loading and generation              |
| `speculative_decoding/` | Speculative decoding for faster inference           |

## Note

These implementations were originally adapted from the [MLX Examples repository](https://github.com/ml-explore/mlx-examples). The upstream `mlx-lm` package has since moved to a [separate repo](https://github.com/ml-explore/mlx-lm), but FLocKit maintains its own versions for tighter integration with the federated training pipeline.
