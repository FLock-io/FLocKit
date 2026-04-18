"""
chat_prompter.py - ChatML-formatted prompt generator.

Builds ChatML-style prompts from chat data, supporting both dict-based
inputs (the unified ``{"system", "user", "assistant"}`` form used by the
tokenisation pipeline) and legacy positional arguments for backwards
compatibility.

Key Class:
    ChatPrompter                - ChatML-format renderer with system /
                                  user / assistant sections.
"""

from typing import Dict, Any, Union

class ChatPrompter:
    """
    Generate a ChatML-formatted prompt from chat data,
    supporting both dict-based inputs and legacy string inputs.
    """

    def generate_prompt(
        self,
        chat_data: Union[Dict[str, Any], str],
        context: str = "",
        response: str = "",
        include_assistant: bool = False,
        add_eos: bool = True
    ) -> str:
        """
        Build a ChatML prompt with optional system, user, and assistant sections:

        <s>[INST]
        <<SYS>>
        system message
        <</SYS>>   # if system_msg exists
        user message [/INST]  # if user_msg exists, else just close INST
        assistant message      # if include_assistant=True and assistant_msg exists
        [/s]                   # if add_eos=True

        Parameters:
            chat_data (Dict[str, Any] or str):
                - If dict: keys 'system', 'user', 'assistant'.
                - If str: treated as system message (legacy API).
            context (str): fallback user message for legacy usage.
            response (str): fallback assistant message for legacy usage.
            include_assistant (bool): whether to append assistant text.
            add_eos (bool): whether to append the EOS token [/s] at the end.

        Returns:
            str: The formatted ChatML prompt ready for fine-tuning.
        """
        if isinstance(chat_data, dict):
            system_msg    = (chat_data.get("system")    or "").strip()
            user_msg      = (chat_data.get("user")      or "").strip()
            assistant_msg = (chat_data.get("assistant") or "").strip()
        else:
            # Legacy API: chat_data is treated as the system message.
            system_msg    = str(chat_data or "").strip()
            user_msg      = context.strip()
            assistant_msg = response.strip()

        parts = ["<s>[INST]"]

        if system_msg:
            parts.append("<<SYS>>")
            parts.append(system_msg)
            parts.append("<</SYS>>")

        # ``[/INST]`` must always be emitted to close the instruction block,
        # even when no user message was provided.
        if user_msg:
            parts.append(f"{user_msg} [/INST]")
        else:
            parts.append("[/INST]")

        if include_assistant and assistant_msg:
            parts.append(assistant_msg)

        if add_eos:
            parts.append("</s>")

        return "\n".join(parts)
