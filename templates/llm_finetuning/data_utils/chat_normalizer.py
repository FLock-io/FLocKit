"""
chat_normalizer.py - Normalise chat datasets to a single-turn structure.

Converts heterogeneous chat dataset formats into a unified single-turn
dict ``{"system": ..., "user": ..., "assistant": ...}``. Handles role
canonicalisation, content extraction across schema variants, and merging
of consecutive messages from the same role.

Supported input formats:
    OpenAI-style                - {"messages": [{"role": ..., "content": ...}]}
    ShareGPT-style              - {"conversations": [{"from": ..., "value": ...}]}
    Flat single-turn            - {"system": ..., "user": ..., "assistant": ...}

Key Class:
    ChatDatasetNormalizer       - Extract a single-turn dict from a row.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class ChatDatasetNormalizer:
    """
    Normalize common HF chat dataset formats into a single-turn dict:
        {"system": "...", "user": "...", "assistant": "..."}

    Supports:
    - OpenAI-style: {"messages":[{"role":"system|user|assistant","content":"..."}]}
    - ShareGPT-style: {"conversations":[{"from":"human|gpt|system","value":"..."}]}
    - Flat fields: {"system":"...", "user":"...", "assistant":"..."} (single-turn)
    """

    SYSTEM_AT_START: bool = True
    MERGE_CONSECUTIVE_SAME_ROLE: bool = True

    def _normalize_role(self, raw_role: str) -> str:
        r = (raw_role or "").strip().lower()
        mapping = {
            "human": "user",
            "user": "user",
            "gpt": "assistant",
            "assistant": "assistant",
            "bot": "assistant",
            "system": "system",
        }
        return mapping.get(r, "user")

    def _extract_content(self, m: Dict[str, Any]) -> str:
        c = m.get("content")
        if c is None:
            c = m.get("value")
        if c is None:
            c = m.get("text")
        return str(c or "").strip()

    def _merge_consecutive(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if not messages:
            return messages
        merged: List[Dict[str, str]] = [messages[0].copy()]
        for msg in messages[1:]:
            if msg["role"] == merged[-1]["role"]:
                merged[-1]["content"] = (merged[-1]["content"] + "\n" + msg["content"]).strip()
            else:
                merged.append(msg.copy())
        return merged

    def extract_single_turn(self, example: Any) -> Optional[Dict[str, str]]:
        # HF datasets may pass LazyRow (dict-like). Convert defensively.
        if not isinstance(example, dict):
            try:
                example = dict(example)
            except Exception:
                return None
        if not isinstance(example, dict):
            return None

        messages: List[Dict[str, str]] = []

        if isinstance(example.get("messages"), list) and example["messages"]:
            for m in example["messages"]:
                if not isinstance(m, dict):
                    continue
                role = self._normalize_role(m.get("role") or m.get("from") or m.get("speaker") or "")
                content = self._extract_content(m)
                if content:
                    messages.append({"role": role, "content": content})

        elif isinstance(example.get("conversations"), list) and example["conversations"]:
            for m in example["conversations"]:
                if not isinstance(m, dict):
                    continue
                role = self._normalize_role(m.get("from") or m.get("role") or m.get("speaker") or "")
                content = self._extract_content(m)
                if content:
                    messages.append({"role": role, "content": content})

        elif any(k in example for k in ("system", "user", "assistant")):
            sys_msg = str(example.get("system") or "").strip()
            user_msg = str(example.get("user") or "").strip()
            asst_msg = str(example.get("assistant") or "").strip()
            if sys_msg:
                messages.append({"role": "system", "content": sys_msg})
            if user_msg:
                messages.append({"role": "user", "content": user_msg})
            if asst_msg:
                messages.append({"role": "assistant", "content": asst_msg})
        else:
            return None

        messages = [m for m in messages if m.get("content", "").strip()]
        if not messages:
            return None

        if self.SYSTEM_AT_START:
            sys_parts = [m["content"] for m in messages if m["role"] == "system"]
            rest = [m for m in messages if m["role"] != "system"]
            messages = ([{"role": "system", "content": "\n".join(sys_parts).strip()}] if sys_parts else []) + rest

        if self.MERGE_CONSECUTIVE_SAME_ROLE:
            messages = self._merge_consecutive(messages)

        system_parts: List[str] = []
        user_parts: List[str] = []
        assistant_parts: List[str] = []

        for m in messages:
            if m["role"] == "system":
                system_parts.append(m["content"])
            elif m["role"] == "user":
                user_parts.append(m["content"])
            elif m["role"] == "assistant":
                assistant_parts.append(m["content"])

        if not (system_parts or user_parts or assistant_parts):
            return None

        return {
            "system": "\n".join(system_parts).strip(),
            "user": "\n".join(user_parts).strip(),
            "assistant": "\n".join(assistant_parts).strip(),
        }


