"""
template_prompter.py - JSON-template-based prompt renderer.

Renders prompts from JSON template files under ``prompt_templates/``
(packaged alongside this module). Supports both the unified chat-style
API used by the tokenisation pipeline and a direct keyword-based API
for Alpaca-style ``instruction`` / ``input`` / ``label`` formatting.

Key Class:
    TemplatePrompter            - JSON-template-driven prompt renderer.

Notes:
    Templates are resolved relative to this file so they load regardless
    of the caller's current working directory.
"""

import json
import os.path as osp
from typing import Any
from flockit_logger import get_logger

logger = get_logger(__name__)


class TemplatePrompter(object):

    def __init__(self, template_name: str = "", template_path: str = "", verbose: bool = False):
        self._verbose = verbose

        if template_path:
            file_name = template_path
        else:
            if not template_name:
                template_name = "alpaca"
            # Resolve relative to this file so templates load regardless of
            # the caller's working directory.
            file_name = osp.join(osp.dirname(__file__), "prompt_templates", f"{template_name}.json")

        if not osp.exists(file_name):
            raise ValueError(f"Template file not found: {file_name}")

        try:
            with open(file_name) as fp:
                self.template = json.load(fp)
        except json.JSONDecodeError as e:
            raise ValueError(f"Error decoding JSON from {file_name}: {str(e)}")

        if self._verbose:
            logger.info(
                f"Using prompt template from {file_name}: {self.template.get('description', 'No description available')}")

    def generate_prompt(
        self,
        chat_data: dict[str, Any] | str | None = None,
        context: str = "",
        response: str = "",
        include_assistant: bool = True,
        add_eos: bool = True,
        **kwargs: Any,
    ) -> str:
        """
        Generates a prompt based on the template.

        Supports two calling conventions:
        1. Unified API (dict-based): generate_prompt({"system": ..., "user": ..., "assistant": ...}, ...)
           — compatible with BasicPrompter/ChatPrompter and the tokenization pipeline.
        2. Template API (kwargs): generate_prompt(instruction=..., input=..., label=..., ...)
           — for direct Alpaca-style template formatting.

        Args:
            chat_data: A dict with 'system'/'user'/'assistant' keys, a string
                (treated as instruction), or None to fall back to kwargs.
            context: Optional context (legacy API).
            response: Optional response text (legacy API).
            include_assistant: Whether to include the assistant/response text.
            add_eos: Whether to append an EOS marker.
            **kwargs: Additional keyword arguments for template placeholders.

        Returns:
            str: The generated prompt.
        """
        # ---- Unified API: convert chat_data to template kwargs ----
        if chat_data is not None and not kwargs:
            if isinstance(chat_data, dict):
                instruction = str(chat_data.get("system") or chat_data.get("user") or "").strip()
                input_text = str(chat_data.get("user") or "").strip() if chat_data.get("system") else ""
                output_text = str(chat_data.get("assistant") or "").strip()
            else:
                instruction = str(chat_data or "").strip()
                input_text = context.strip()
                output_text = response.strip()

            kwargs = {"instruction": instruction}
            if input_text:
                kwargs["input"] = input_text
            if include_assistant and output_text:
                kwargs["output"] = output_text

        # ---- Template-based formatting ----
        try:
            if "prompt_input" in self.template and "input" in kwargs:
                template_str = self.template["prompt_input"]
            elif "prompt_no_input" in self.template:
                template_str = self.template["prompt_no_input"]
            else:
                raise ValueError("No valid template string found in the template.")

            res = template_str.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Missing key during prompt generation: {str(e)}")

        if "label" in kwargs:
            res += f"{kwargs['label']}"

        if self._verbose:
            logger.info(f"Generated prompt: {res}")

        return res

    def get_response(self, output: str) -> str:
        """
        Extracts the response part from the output based on the template's response split key.

        Args:
            output (str): The full output from which to extract the response.

        Returns:
            str: The extracted response.
        """
        try:
            response_split_key = self.template.get("response_split", "### Response:")
            parts = output.split(response_split_key)
            if len(parts) < 2:
                raise ValueError("Response split did not yield expected parts")
            response = parts[1].strip()
        except (IndexError, KeyError) as e:
            raise ValueError(f"Failed to extract response: {str(e)}")

        return response
