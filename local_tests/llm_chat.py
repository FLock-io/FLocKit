"""
llm_chat.py - Interactive chat CLI for a LoRA-finetuned LLM.

Loads a base model with optional adapter checkpoint and provides an
interactive chat interface for testing model quality.

Usage:
    python llm_chat.py --conf templates/llm_finetuning/configs/qwen2_5_7B_finetune.yaml
    python llm_chat.py --conf <config.yaml> --adapter checkpoints/global/latest_global_adapter.pt
    python llm_chat.py --conf <config.yaml> --adapter checkpoints/global/ --system "You are helpful."

Commands in chat:
    /exit   — quit
    /paste  — enter multiline mode (finish with /send)
    /help   — show help
"""

from __future__ import annotations

import argparse
import os
import sys

# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

_script_dir = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_script_dir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from constants import REPO_ROOT

import torch
from omegaconf import OmegaConf

from flockit_logger import get_logger
from templates.llm_finetuning.model_loader import ModelLoader
from templates.llm_finetuning.prompters.prompter_hub import get_prompter

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _print_model_block(text: str) -> None:
    """Print model output in a readable block with 'Model>' prefix."""
    s = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = s.split("\n")
    if not lines:
        print("Model>\n")
        return
    print(f"Model> {lines[0]}")
    for ln in lines[1:]:
        print(f"       {ln}")
    print()


def _read_multiline_input(cont_prompt: str = "... ", end_token: str = "/send") -> str:
    """Read multi-line input until the user types /send on its own line."""
    lines: list[str] = []
    while True:
        try:
            line = input(cont_prompt)
        except (EOFError, KeyboardInterrupt):
            return "\n".join(lines).strip()
        if line.strip() == end_token:
            break
        lines.append(line)
    return "\n".join(lines).strip()


@torch.no_grad()
def _generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    *,
    max_input_tokens: int = 0,
    ignore_eos: bool = False,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Generate text from a prompt using the model."""
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    tok_kwargs = {"return_tensors": "pt"}
    if max_input_tokens and max_input_tokens > 0:
        tok_kwargs.update({"truncation": True, "max_length": int(max_input_tokens)})
    inputs = tokenizer(prompt, **tok_kwargs)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        do_sample=bool(do_sample),
        temperature=float(temperature) if do_sample else None,
        top_p=float(top_p) if do_sample else None,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=None if ignore_eos else tokenizer.eos_token_id,
        repetition_penalty=float(repetition_penalty) if repetition_penalty > 1.0 else None,
        no_repeat_ngram_size=int(no_repeat_ngram_size) if no_repeat_ngram_size > 0 else None,
    )
    gen_ids = out[0][input_ids.shape[-1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the chat interface."""
    p = argparse.ArgumentParser(
        description="Interactive chat CLI for a LoRA-finetuned LLM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--conf", type=str, required=True, help="Path to llm_finetuning config YAML.")
    p.add_argument(
        "--adapter", type=str, default="",
        help="Path to adapter .pt file or directory containing latest_global_adapter.pt.",
    )
    p.add_argument("--device", type=str, default="", help="Device: cuda:0, cpu. Default: auto.")
    p.add_argument("--max_new_tokens", type=int, default=256, help="Max new tokens to generate.")
    p.add_argument("--repetition_penalty", type=float, default=1.1, help="Repetition penalty (>1.0).")
    p.add_argument("--no_repeat_ngram_size", type=int, default=0, help="Block repeated n-grams of this size.")
    p.add_argument("--do_sample", action="store_true", help="Enable sampling (default: greedy).")
    p.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    p.add_argument("--top_p", type=float, default=0.9, help="Nucleus sampling threshold.")
    p.add_argument("--max_input_tokens", type=int, default=0, help="Truncate prompt to this many tokens.")
    p.add_argument("--ignore_eos", action="store_true", help="Don't stop at EOS token.")
    p.add_argument("--system", type=str, default="", help="Optional system prompt.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the interactive chat CLI."""
    args = parse_args()

    # Resolve config path
    conf_path = args.conf
    if not os.path.isabs(conf_path):
        conf_path = os.path.join(REPO_ROOT, conf_path)
    cfg = OmegaConf.load(conf_path)
    model_args = cfg.model_args

    # Resolve device
    device = args.device.strip() or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda:") and torch.cuda.is_available() and torch.cuda.device_count() == 1:
        if device != "cuda:0":
            logger.warning(f"Only 1 CUDA device visible; remapping {device} -> cuda:0")
            device = "cuda:0"

    # Resolve adapter
    adapter_path = (args.adapter or "").strip()
    if adapter_path and not os.path.isabs(adapter_path):
        adapter_path = os.path.join(REPO_ROOT, adapter_path)
    finetune_adapter = str(model_args.finetune_adapter) if adapter_path else "none"

    # Load model
    logger.info(f"Loading model: {model_args.foundation_model_name}")
    tok_settings = getattr(model_args, "tokenizer_settings", None)
    loader = ModelLoader(
        model_name=str(model_args.foundation_model_name),
        finetune_adapter=finetune_adapter,
        device_map=device,
        lora_r=int(model_args.lora_r),
        lora_alpha=int(model_args.lora_alpha),
        lora_dropout=float(model_args.lora_dropout),
        lora_target_modules=list(model_args.lora_target_modules or []),
        verbose=True,
        ddp=False,
        use_mlx=False,
        resume_adapter_file=None,
        use_pretrained_tokenizer=bool(tok_settings.use_pretrained_tokenizer) if tok_settings else True,
        chat_format=str(tok_settings.chat_format) if tok_settings and tok_settings.chat_format else None,
        foundation_model_trust_remote_code=bool(model_args.foundation_model_trust_remote_code),
    )
    model, _ = loader.load_model()
    tokenizer = loader.get_tokenizer()
    if model is None or tokenizer is None:
        raise RuntimeError("Failed to load model/tokenizer")

    # Load adapter weights if provided
    if adapter_path:
        if os.path.isdir(adapter_path):
            candidate = os.path.join(adapter_path, "latest_global_adapter.pt")
            if not os.path.exists(candidate):
                raise FileNotFoundError(f"No latest_global_adapter.pt in {adapter_path}")
            adapter_path = candidate
        logger.info(f"Loading adapter from: {adapter_path}")
        from peft import set_peft_model_state_dict
        state = torch.load(adapter_path, map_location="cpu")
        set_peft_model_state_dict(model, state)
        logger.info("Adapter loaded successfully")

    # Setup prompter
    prompter_args = getattr(cfg, "prompter_args", None)
    if prompter_args and hasattr(prompter_args, "prompter_type"):
        prompter = get_prompter(
            prompter_type=str(prompter_args.prompter_type),
            template_name=str(getattr(prompter_args, "prompt_template_name", "")),
        )
    else:
        prompter = get_prompter()

    # Chat loop
    print(
        "\nChat ready.\n"
        "  /exit   — quit\n"
        "  /paste  — multiline mode (finish with /send)\n"
        "  /help   — show this help\n"
    )
    system_msg = args.system

    while True:
        try:
            user_msg = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return

        if user_msg.lower() in {"/exit", "exit", "quit", "/quit"}:
            print("Exiting.")
            return
        if user_msg.lower() == "/help":
            print("  /exit — quit | /paste — multiline | /help — help\n")
            continue
        if user_msg.lower() == "/paste":
            user_msg = _read_multiline_input()
        if not user_msg:
            continue

        # Build prompt using tokenizer chat template or prompter
        if hasattr(tokenizer, "apply_chat_template"):
            messages = []
            if system_msg:
                messages.append({"role": "system", "content": system_msg})
            messages.append({"role": "user", "content": user_msg})
            try:
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except TypeError:
                prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        else:
            prompt = prompter.generate_prompt(
                {"system": system_msg, "user": user_msg, "assistant": ""},
                include_assistant=False,
                add_eos=False,
            )

        try:
            answer = _generate(
                model, tokenizer, prompt,
                max_new_tokens=args.max_new_tokens,
                max_input_tokens=args.max_input_tokens,
                ignore_eos=args.ignore_eos,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        _print_model_block(answer)


if __name__ == "__main__":
    sys.setrecursionlimit(10_000)
    main()
