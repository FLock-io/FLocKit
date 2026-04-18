"""
setup.py - Initialisation entry point for the LLM fine-tuning template.

Registered in the template registry as the bootstrap function. Handles
HuggingFace authentication, resolves the foundation model path, and
returns an initialised ``FLockModelLLMFinetune`` instance.

Public API:
    llm_finetuning_init         - Create and return the LLM fine-tuning model.

Environment:
    HF_TOKEN                    - Optional HuggingFace token used for
                                  authentication when downloading models.
"""

from __future__ import annotations

import os

from flockit_logger import get_logger

logger = get_logger(__name__)


def llm_finetuning_init(args):
    """
    Initialise the LLM fine-tuning task model.

    Args:
        args: OmegaConf DictConfig containing all configuration sections.

    Returns:
        An initialised ``FLockModelLLMFinetune`` instance.

    Raises:
        ValueError: If the foundation model source is not supported.
        NotImplementedError: If unsupported features (e.g. cloud reporting)
            are requested.
    """
    from huggingface_hub.hf_api import HfFolder

    from .flock_model_llm_finetune import FLockModelLLMFinetune

    if hasattr(args.tracking_args, "report_to"):
        raise NotImplementedError(
            "Reporting logs to a cloud service is currently not supported"
        )

    # Authenticate with HuggingFace
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        HfFolder.save_token(hf_token)
        logger.info("Successfully authenticated with HuggingFace")
    else:
        logger.warning(
            "HF_TOKEN environment variable is not set. "
            "Model downloading may be limited to public models only."
        )

    # Resolve the foundation model path
    _prepare_pretrained_model(args)

    task_model = FLockModelLLMFinetune(args, verbose=True)
    logger.info(
        f"LLM fine-tuning model initialised with "
        f"{args.model_args.foundation_model_name}"
    )
    return task_model


def _prepare_pretrained_model(args) -> None:
    """
    Set ``foundation_model_path`` based on the configured model source.

    Args:
        args: Configuration object with ``model_args``.

    Raises:
        ValueError: If the model source is not ``"huggingface"``.
    """
    source = args.model_args.foundation_model_source
    if source == "huggingface":
        args.model_args.foundation_model_path = args.model_args.foundation_model_name
        logger.info(f"Using model from HuggingFace: {args.model_args.foundation_model_name}")
    else:
        raise ValueError(
            f"Invalid foundation_model_source: '{source}'. "
            f"Supported sources: ['huggingface']"
        )
