"""
tokenization.py - Convert dataset examples into model inputs and labels.

Builds (prompt, full) text pairs from heterogeneous dataset rows (chat,
Q&A, instruction-response, text-only) using either the tokenizer's own
chat template (preferred for ChatML/Qwen-style models) or the active
prompter, then tokenises the pair and emits training labels with the
prompt prefix masked out (``-100``) so that the SFT loss is computed
only on the assistant response.

Public API:
    build_prompt_and_full_text  - Build (prompt, full) string pair.
    tokenize_and_build_labels   - Tokenise pair and emit ``input_ids`` /
                                  ``labels`` with prompt-prefix masking.
    tokenize_example_row        - Top-level row mapper safe for
                                  ``datasets.map(...)`` (no captured GPU
                                  state / class instance).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from flockit_logger import get_logger

logger = get_logger(__name__)


def _can_use_chat_template(tokenizer) -> bool:
    return bool(tokenizer is not None and hasattr(tokenizer, "apply_chat_template"))


def _build_chat_template_text(tokenizer, messages: list[dict], *, add_generation_prompt: bool) -> Optional[str]:
    """
    Use HF tokenizer chat template (best for Qwen/ChatML).
    """
    if not _can_use_chat_template(tokenizer):
        return None
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except TypeError as exc:
        # Older transformers may not support add_generation_prompt
        logger.debug(f"Chat template TypeError (older transformers?): {exc}")
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False)
        except Exception as exc2:
            logger.warning(f"Chat template fallback also failed: {exc2}")
            return None
    except Exception as exc:
        logger.warning(f"Chat template application failed: {exc}")
        return None


def build_prompt_and_full_text(
    example: Any,
    *,
    prompter,
    chat_normalizer,
    tokenizer=None,
) -> Optional[Tuple[str, str]]:
    """
    Convert a raw dataset row into:
      - prompt (without assistant, add_eos=False)
      - full   (with assistant)
    """
    extracted = chat_normalizer.extract_single_turn(example)
    if extracted is not None:
        system_msg = extracted.get("system", "")
        user_msg = extracted.get("user", "")
        assistant_msg = extracted.get("assistant", "")
        if not (system_msg or user_msg or assistant_msg):
            return None

        # Prefer tokenizer chat template (Qwen/ChatML) when available
        msgs_prompt = []
        if system_msg:
            msgs_prompt.append({"role": "system", "content": system_msg})
        if user_msg:
            msgs_prompt.append({"role": "user", "content": user_msg})
        prompt_t = _build_chat_template_text(tokenizer, msgs_prompt, add_generation_prompt=True)
        full_msgs = msgs_prompt + ([{"role": "assistant", "content": assistant_msg}] if assistant_msg else [])
        full_t = _build_chat_template_text(tokenizer, full_msgs, add_generation_prompt=False)
        if prompt_t is not None and full_t is not None:
            return prompt_t, full_t

        # Fallback to prompter formatting
        prompt = prompter.generate_prompt({"system": system_msg, "user": user_msg, "assistant": ""}, include_assistant=False, add_eos=False)
        full = prompter.generate_prompt({"system": system_msg, "user": user_msg, "assistant": assistant_msg}, include_assistant=True)
        return prompt, full

    # Aya-style format: {"inputs": "...", "targets": "..."}
    if "inputs" in example and "targets" in example:
        user_text = str(example.get("inputs") or "").strip()
        assistant_text = str(example.get("targets") or "").strip()
        if not (user_text or assistant_text):
            return None

        msgs_prompt = [{"role": "user", "content": user_text}]
        prompt_t = _build_chat_template_text(tokenizer, msgs_prompt, add_generation_prompt=True)
        full_t = _build_chat_template_text(tokenizer, msgs_prompt + [{"role": "assistant", "content": assistant_text}], add_generation_prompt=False)
        if prompt_t is not None and full_t is not None:
            return prompt_t, full_t

        prompt = prompter.generate_prompt({"system": "", "user": user_text, "assistant": ""}, include_assistant=False, add_eos=False)
        full = prompter.generate_prompt({"system": "", "user": user_text, "assistant": assistant_text}, include_assistant=True)
        return prompt, full

    # Q&A style format with question/answer fields (including *_ms variants)
    # Require a question field to exist; some datasets include answer_ms but have no question columns.
    if any(key in example for key in ("question", "question_ms")) and any(key in example for key in ("answer", "answer_ms")):
        question = str(example.get("question") or example.get("question_ms") or "").strip()
        answer = str(example.get("answer") or example.get("answer_ms") or "").strip()
        if not (question or answer):
            return None

        msgs_prompt = [{"role": "user", "content": question}]
        prompt_t = _build_chat_template_text(tokenizer, msgs_prompt, add_generation_prompt=True)
        full_t = _build_chat_template_text(tokenizer, msgs_prompt + [{"role": "assistant", "content": answer}], add_generation_prompt=False)
        if prompt_t is not None and full_t is not None:
            return prompt_t, full_t

        prompt = prompter.generate_prompt({"system": "", "user": question, "assistant": ""}, include_assistant=False, add_eos=False)
        full = prompter.generate_prompt({"system": "", "user": question, "assistant": answer}, include_assistant=True)
        return prompt, full

    # Instruction-style format
    if any(key in example for key in ("instruction", "input", "output", "context", "response")):
        instruction = str(example.get("instruction") or "").strip()
        context = str(example.get("context") or "").strip()
        input_text = str(example.get("input") or "").strip()
        output = str(example.get("output") or "").strip()
        response = str(example.get("response") or "").strip()

        # Prefer "output" field when present (common in Alpaca-format datasets)
        if output:
            response = output

        if not (instruction or context or input_text or response):
            return None

        user_text = instruction
        if context:
            user_text += "\n" + context
        if input_text:
            user_text += "\n" + input_text

        msgs_prompt = [{"role": "user", "content": user_text}]
        prompt_t = _build_chat_template_text(tokenizer, msgs_prompt, add_generation_prompt=True)
        full_t = _build_chat_template_text(tokenizer, msgs_prompt + [{"role": "assistant", "content": response}], add_generation_prompt=False)
        if prompt_t is not None and full_t is not None:
            return prompt_t, full_t

        prompt = prompter.generate_prompt({"system": "", "user": user_text, "assistant": ""}, include_assistant=False, add_eos=False)
        full = prompter.generate_prompt({"system": "", "user": user_text, "assistant": response}, include_assistant=True)
        return prompt, full

    # Chat-style format with system/user/assistant fields
    if any(key in example for key in ("system", "user", "assistant")):
        system_msg = str(example.get("system") or "").strip()
        user_msg = str(example.get("user") or "").strip()
        assistant_msg = str(example.get("assistant") or "").strip()
        if not (system_msg or user_msg or assistant_msg):
            return None

        msgs_prompt = []
        if system_msg:
            msgs_prompt.append({"role": "system", "content": system_msg})
        if user_msg:
            msgs_prompt.append({"role": "user", "content": user_msg})
        prompt_t = _build_chat_template_text(tokenizer, msgs_prompt, add_generation_prompt=True)
        full_t = _build_chat_template_text(tokenizer, msgs_prompt + ([{"role": "assistant", "content": assistant_msg}] if assistant_msg else []), add_generation_prompt=False)
        if prompt_t is not None and full_t is not None:
            return prompt_t, full_t

        prompt = prompter.generate_prompt({"system": system_msg, "user": user_msg, "assistant": ""}, include_assistant=False, add_eos=False)
        full = prompter.generate_prompt({"system": system_msg, "user": user_msg, "assistant": assistant_msg}, include_assistant=True)
        return prompt, full

    # Text-only format
    if "text" in example:
        text = str(example.get("text") or "").strip()
        if not text:
            return None
        return text, text

    text_repr = str(example)
    return text_repr, text_repr


def tokenize_and_build_labels(
    example: Any,
    *,
    tokenizer,
    prompt: str,
    full: str,
    block_size: int,
) -> Dict[str, Any]:
    # Check if we should disable adding special tokens (like BOS) to avoid duplication
    # if the prompt already starts with the BOS token (common with chat templates like Llama 3).
    add_special_tokens = True
    if getattr(tokenizer, "bos_token", None) and prompt.startswith(tokenizer.bos_token):
        add_special_tokens = False

    tok_p = tokenizer(prompt, truncation=True, max_length=block_size, add_special_tokens=add_special_tokens)
    tok_f = tokenizer(full, truncation=True, max_length=block_size, add_special_tokens=add_special_tokens)

    full_ids = tok_f["input_ids"]
    prompt_ids = tok_p["input_ids"]

    # Text-only datasets: treat as pure LM (no prompt masking)
    if "text" in example and not any(
        k in example
        for k in (
            "instruction",
            "input",
            "output",
            "context",
            "response",
            "question",
            "answer",
            "question_ms",
            "answer_ms",
            "system",
            "user",
            "assistant",
            "messages",
            "conversations",
        )
    ):
        labels = list(full_ids)
        return {"input_ids": full_ids, "labels": labels}

    # SFT path: mask the prompt prefix so loss is computed only on the
    # assistant response. We must trust the *real* common prefix between
    # ``tok_p`` and ``tok_f`` rather than ``len(prompt_ids)``: tokenisers
    # can merge the boundary token with the next character (BPE/SP), which
    # makes a naive ``labels[:len(prompt_ids)]`` slice mis-aligned and
    # silently leak the first response token into the prompt mask (or vice
    # versa). We compute the longest common prefix length and only fall
    # back to ``len(prompt_ids)`` when the two tokenisations agree.
    n_prefix = 0
    upper = min(len(prompt_ids), len(full_ids))
    while n_prefix < upper and prompt_ids[n_prefix] == full_ids[n_prefix]:
        n_prefix += 1

    if n_prefix != len(prompt_ids):
        # Drift detected: log once at debug level (this can happen with
        # chat templates that add trailing role markers). The longest
        # common prefix is still the safe mask boundary.
        logger.debug(
            "Prompt/full tokenisation drift: "
            f"prompt_len={len(prompt_ids)} common_prefix={n_prefix} full_len={len(full_ids)}"
        )

    labels = list(full_ids)
    if n_prefix >= len(full_ids):
        # The whole sequence is prompt (truncation cut the response). Mask
        # everything so we don't feed a meaningless loss signal.
        labels = [-100] * len(full_ids)
    elif n_prefix > 0:
        labels[:n_prefix] = [-100] * n_prefix

    return {"input_ids": full_ids, "labels": labels}


def tokenize_example_row(
    example: Any,
    *,
    tokenizer,
    prompter,
    chat_normalizer,
    block_size: int,
) -> Dict[str, Any]:
    """
    A top-level tokenization function safe to use with `datasets.map(...)`.
    It avoids capturing the full training class instance (and GPU model) in multiprocessing.
    """
    # HF may pass LazyRow; normalize to dict when possible.
    if not isinstance(example, dict):
        try:
            example = dict(example)
        except Exception as exc:
            logger.warning(f"Failed to convert example to dict (type={type(example).__name__}): {exc}")
            return {"input_ids": [], "labels": []}

    # Already tokenized
    if "input_ids" in example and "labels" in example:
        return example

    pair = build_prompt_and_full_text(
        example,
        prompter=prompter,
        chat_normalizer=chat_normalizer,
        tokenizer=tokenizer,
    )
    if pair is None:
        return {"input_ids": [], "labels": []}
    prompt, full = pair
    try:
        return tokenize_and_build_labels(example, tokenizer=tokenizer, prompt=prompt, full=full, block_size=block_size)
    except Exception as exc:
        logger.warning(
            f"Tokenization failed for example keys={list(example.keys()) if isinstance(example, dict) else '?'}: {exc}"
        )
        return {"input_ids": [], "labels": []}


