"""
bootstrap.py - FLocKit (FLock.io) template initialisation orchestrator.

Bridges the entry point (``main.py``) and the template layer. Given a parsed
OmegaConf configuration it optionally seeds all RNGs for reproducibility,
configures tokeniser parallelism via environment variables, then resolves
the requested template from the registry and calls its initialisation
function.

Key Functions:
    init                            - Initialise the task model for a template.
    set_reproducibility             - Seed all RNGs for reproducible runs.
    _configure_tokenizers_parallelism - Set TOKENIZERS_PARALLELISM env var.

Dependencies:
    templates           - Template registry and discovery.
    flockit_logger      - Centralised project logging.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig

from flockit_logger import get_logger
from constants import PRODUCT_NAME
from templates import get_template_init_function, list_available_templates

logger = get_logger(__name__)


def init(args: DictConfig) -> Any:
    """
    Initialise the task model for the template specified in *args*.

    Args:
        args: OmegaConf configuration.  Must contain
            ``common_args.template_name``.

    Returns:
        The initialised task model (a ``FlockModel`` subclass instance).

    Raises:
        ValueError: If the template is unknown or fails to initialise.
        RuntimeError: If initialisation fails due to data issues.
    """
    run_mode = str(getattr(args.common_args, "run_mode", "production")).lower()
    template_name = args.common_args.template_name
    logger.info(
        f"{PRODUCT_NAME} bootstrap: run_mode={run_mode}, template={template_name}"
    )

    if run_mode == "simulation":
        set_reproducibility(int(getattr(args.common_args, "random_seed", 42)))
    _configure_tokenizers_parallelism(args)

    try:
        logger.info(f"Initialising template: {template_name}")
        init_function = get_template_init_function(template_name)
        task_model = init_function(args)
        logger.info(f"Successfully initialised template: {template_name}")
        return task_model

    except ImportError as exc:
        available = list(list_available_templates().keys())
        logger.error(f"Failed to import template module: {exc}")
        raise ValueError(
            f"Template '{template_name}' not supported. "
            f"Available templates: {available}"
        ) from exc

    except AttributeError as exc:
        logger.error(f"Init function not found for template: {exc}")
        raise ValueError(
            f"Template initialisation function not found: {exc}"
        ) from exc

    except RuntimeError as exc:
        logger.error(f"Runtime error during template initialisation: {exc}")
        raise  # Preserve data-related RuntimeErrors

    except Exception as exc:
        logger.error(f"Template initialisation failed: {exc}")
        raise ValueError(f"Template initialisation failed: {exc}") from exc


def set_reproducibility(random_seed: int) -> None:
    """
    Seed all random number generators for reproducible runs.

    Args:
        random_seed: The seed value.
    """
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(random_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    logger.info(f"Reproducibility set with random seed: {random_seed}")


def _configure_tokenizers_parallelism(args: DictConfig) -> None:
    """
    Set the ``TOKENIZERS_PARALLELISM`` environment variable from config.

    Args:
        args: Configuration that may contain
            ``common_args.tokenizers_parallelism``.
    """
    if hasattr(args.common_args, "tokenizers_parallelism"):
        value = str(args.common_args.tokenizers_parallelism).lower()
        os.environ["TOKENIZERS_PARALLELISM"] = value
        logger.info(f"TOKENIZERS_PARALLELISM={value} (from config)")
    elif "TOKENIZERS_PARALLELISM" not in os.environ:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        logger.debug("TOKENIZERS_PARALLELISM=false (default)")
