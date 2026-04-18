"""
templates - Pre-configured federated learning template registry.

Central registry for all FLocKit templates. Each template maps a
human-readable name to a dotted import path pointing to the template's
initialisation function. Imports are resolved lazily so that heavy
dependencies (torch, transformers, ...) are only loaded when the requested
template is actually selected.

Public API:
    get_template_init_function   - Resolve a template name to its init callable.
    list_available_templates     - Return {name: description} for all templates.
    get_available_template_names - Return the set of registered template names.
    is_template_available        - Check if a given name is registered.
    register_template            - Dynamically register a new template at runtime.
"""

from __future__ import annotations

import importlib
from typing import Callable

from constants import (
    AUTOMATIC_SPEECH_RECOGNITION,
    GRAPH_NODE_CLASSIFICATION,
    LLM_FINETUNING,
    TIME_SERIES_PREDICTION,
)
from flockit_logger import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Template registry
# -----------------------------------------------------------------------------
# Maps template name -> dotted path to its init function.
# The path is lazily resolved on first use so that heavy dependencies (torch,
# transformers, …) are only imported when the template is actually selected.

TEMPLATE_REGISTRY: dict[str, str | None] = {
    LLM_FINETUNING: "templates.llm_finetuning.setup.llm_finetuning_init",
    TIME_SERIES_PREDICTION: "templates.time_series_prediction.setup.time_series_prediction_init",
    GRAPH_NODE_CLASSIFICATION: "templates.graph_node_classification.setup.graph_node_classification_init",
    AUTOMATIC_SPEECH_RECOGNITION: "templates.automatic_speech_recognition.setup.automatic_speech_recognition_init",
}

# Human-readable descriptions shown in help text and listing output.
_TEMPLATE_DESCRIPTIONS: dict[str, str] = {
    LLM_FINETUNING: "Fine-tune large language models in a federated manner",
    TIME_SERIES_PREDICTION: "Collaborative time series forecasting for healthcare applications",
    GRAPH_NODE_CLASSIFICATION: "Federated graph node classification using FedGCN",
    AUTOMATIC_SPEECH_RECOGNITION: "Minimal Whisper-small ASR template with FedAvg",
}


# -----------------------------------------------------------------------------
# Public helpers
# -----------------------------------------------------------------------------

def get_template_init_function(template_name: str) -> Callable:
    """
    Resolve *template_name* to its initialisation callable.

    The function is imported lazily so that unrelated templates' heavy
    dependencies are never loaded.

    Args:
        template_name: Registered name of the template.

    Returns:
        The template's ``*_init(args)`` function.

    Raises:
        ValueError: If the name is unknown, empty, or the import fails.
    """
    if not template_name:
        raise ValueError("Template name cannot be empty")

    if template_name not in TEMPLATE_REGISTRY:
        available = sorted(get_available_template_names())
        logger.error(f"Template '{template_name}' not found. Available: {available}")
        raise ValueError(
            f"Template '{template_name}' not found. "
            f"Available templates: {available}"
        )

    import_path = TEMPLATE_REGISTRY[template_name]
    if import_path is None:
        logger.error(f"Template '{template_name}' has no registered init function")
        raise ValueError(
            f"Template '{template_name}' does not have a registered initialisation function"
        )

    try:
        module_path, function_name = import_path.rsplit(".", 1)
        logger.debug(f"Resolving template '{template_name}': module={module_path}, func={function_name}")
        module = importlib.import_module(module_path)
        init_function = getattr(module, function_name)

        if not callable(init_function):
            logger.error(f"'{function_name}' in '{module_path}' is not callable")
            raise ValueError(f"'{function_name}' in '{module_path}' is not callable")

        logger.info(f"Template '{template_name}' resolved successfully from {import_path}")
        return init_function

    except (ImportError, AttributeError) as exc:
        logger.error(f"Failed to load template '{template_name}' from '{import_path}': {exc}")
        raise ValueError(
            f"Failed to load template '{template_name}': {exc}"
        ) from exc


def list_available_templates() -> dict[str, str]:
    """
    Return a mapping of template names to their descriptions.

    Returns:
        ``{name: description}`` for every registered template.
    """
    return {
        name: _TEMPLATE_DESCRIPTIONS.get(name, "No description available")
        for name in TEMPLATE_REGISTRY
    }


def get_available_template_names() -> set[str]:
    """
    Return the set of all registered template names.

    Returns:
        Set of template name strings.
    """
    return set(TEMPLATE_REGISTRY.keys())


def is_template_available(template_name: str) -> bool:
    """
    Check whether *template_name* is registered and has an init function.

    Args:
        template_name: Name to check.

    Returns:
        True if the template is usable.
    """
    return (
        template_name in TEMPLATE_REGISTRY
        and TEMPLATE_REGISTRY[template_name] is not None
    )


def register_template(template_name: str, init_path: str) -> None:
    """
    Register a new template at runtime.

    Args:
        template_name: Unique template identifier.
        init_path: Dotted import path to the ``*_init(args)`` function.

    Raises:
        ValueError: If the name or path is invalid, or if already registered.
    """
    if not template_name or not template_name.strip():
        raise ValueError("Template name cannot be empty")

    if template_name in TEMPLATE_REGISTRY:
        raise ValueError(f"Template '{template_name}' is already registered")

    if not init_path or not init_path.strip():
        raise ValueError("Initialisation path cannot be empty")

    TEMPLATE_REGISTRY[template_name] = init_path
    logger.info(f"Dynamically registered template '{template_name}' -> {init_path}")
