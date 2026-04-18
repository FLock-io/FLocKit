"""
prompter_hub.py - Factory for prompter instances.

Selects and instantiates the appropriate prompter implementation based on
the configured type.

Supported prompter types:
    basic                       - Llama 2 instruction format (BasicPrompter).
    template                    - JSON-template-based renderer
                                  (TemplatePrompter); requires ``template_name``.
    chat                        - ChatML-format renderer (ChatPrompter).

Public API:
    get_prompter                - Build a prompter for the given type.
"""

from .basic_prompter import BasicPrompter
from .template_prompter import TemplatePrompter
from .chat_prompter import ChatPrompter
from flockit_logger import get_logger

logger = get_logger(__name__)


def get_prompter(prompter_type: str = "basic", template_name: str = "", verbose: bool = False):
    """
    Factory function to get the appropriate prompter based on type and template name.

    Parameters:
        prompter_type (str): Type of prompter to use:
                            - "basic": Use the BasicPrompter
                            - "template": Use the TemplatePrompter with specified template_name
                            - "chat": Use the ChatPrompter for JSON-structured chat data
        template_name (str): Name of template if using prompter_type="template"
                            (ignored for other prompter types)
        verbose (bool): Whether to enable verbose mode

    Returns:
        A prompter instance
    """
    if verbose:
        logger.info(f"Creating prompter of type: {prompter_type}")
        if prompter_type == "template" and template_name:
            logger.info(f"Using template: {template_name}")

    if prompter_type == "chat":
        return ChatPrompter()
    elif prompter_type == "template":
        if not template_name:
            logger.warning("template_name not specified for template prompter, using 'default'")
            template_name = "default"
        return TemplatePrompter(template_name=template_name, verbose=verbose)
    else:
        return BasicPrompter()
