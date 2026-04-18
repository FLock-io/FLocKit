"""
basic_prompter.py - Llama 2-style instruction prompter.

Renders prompts in the Llama 2 instruction format::

    <s>[INST] <<SYS>>\\n{system}\\n<</SYS>>\\n\\n{user} [/INST] {assistant}</s>

Supports two calling conventions: a unified dict-based API
(``{"system": ..., "user": ..., "assistant": ...}``) shared by the
tokenisation pipeline, and a legacy positional API kept for backwards
compatibility with older callers.

Key Class:
    BasicPrompter               - Llama 2 instruction-format renderer.
"""

from typing import Dict, Any, Union


class BasicPrompter:
    """
    Basic prompter for instruction-following format.
    Supports both legacy (positional args) and new (dict-based) API for compatibility.
    """

    def generate_prompt(
            self,
            chat_data: Union[Dict[str, Any], str],
            context: str = "",
            response: str = "",
            include_assistant: bool = True,
            add_eos: bool = True
    ) -> str:
        """
        Generates a prompt for LLM finetuning.

        Supports two calling conventions:
        1. New API (dict-based): generate_prompt({"system": ..., "user": ..., "assistant": ...}, include_assistant=..., add_eos=...)
        2. Legacy API (positional): generate_prompt(instruction, input, label, add_eos)

        Parameters:
            chat_data (Dict[str, Any] or str):
                - If dict: keys 'system', 'user', 'assistant' for chat-style data.
                - If str: treated as instruction (legacy API).
            context (str): Optional input context (legacy API) or ignored for dict input.
            response (str): Optional response/label (legacy API) or ignored for dict input.
            include_assistant (bool): Whether to include assistant response in output.
            add_eos (bool): Whether to append the EOS token </s> at the end.

        Returns:
            str: A formatted prompt ready for LLM finetuning.
        """
        # Two calling conventions are supported: dict-based (preferred) and
        # the legacy positional ``(instruction, input, label, ...)`` form.
        if isinstance(chat_data, dict):
            system_msg = str(chat_data.get("system") or "").strip()
            user_msg = str(chat_data.get("user") or "").strip()
            assistant_msg = str(chat_data.get("assistant") or "").strip()
        else:
            # Legacy API: chat_data is the instruction string.
            system_msg = ""
            user_msg = str(chat_data or "").strip()
            if context:
                user_msg = f"{user_msg}\nHere is some context: {context}".strip()
            assistant_msg = str(response or "").strip()

        # Llama 2 instruction format:
        # <s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST] {assistant}</s>
        parts = ["<s>[INST]"]

        if system_msg:
            parts.append(f" <<SYS>>\n{system_msg}\n<</SYS>>\n\n")

        if user_msg:
            if system_msg:
                parts.append(f"{user_msg}")
            else:
                parts.append(f" {user_msg}")

        parts.append(" [/INST]")

        if include_assistant and assistant_msg:
            parts.append(f" {assistant_msg}")

        if add_eos:
            parts.append("</s>")

        return "".join(parts)
