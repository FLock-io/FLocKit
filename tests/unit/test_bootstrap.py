"""Tests for bootstrap — template initialization orchestrator."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import bootstrap


def test_set_reproducibility_makes_random_streams_repeatable(monkeypatch: pytest.MonkeyPatch) -> None:
    bootstrap.set_reproducibility(123)
    a1 = random.random()
    b1 = float(np.random.rand())
    c1 = float(torch.rand(1).item())

    bootstrap.set_reproducibility(123)
    a2 = random.random()
    b2 = float(np.random.rand())
    c2 = float(torch.rand(1).item())

    assert (a1, b1, c1) == (a2, b2, c2)
    assert os.environ["PYTHONHASHSEED"] == "123"


def test_configure_tokenizers_parallelism_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create(
        {"common_args": {"template_name": "llm_finetuning", "tokenizers_parallelism": True}}
    )
    bootstrap._configure_tokenizers_parallelism(cfg)
    assert os.environ["TOKENIZERS_PARALLELISM"] == "true"


def test_configure_tokenizers_parallelism_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    cfg = OmegaConf.create({"common_args": {"template_name": "llm_finetuning"}})
    bootstrap._configure_tokenizers_parallelism(cfg)
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"


def test_init_success_and_simulation_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create(
        {
            "common_args": {
                "template_name": "llm_finetuning",
                "run_mode": "simulation",
                "random_seed": 777,
            }
        }
    )

    calls: dict[str, object] = {}

    def fake_set_reproducibility(seed: int) -> None:
        calls["seed"] = seed

    def fake_get_init(name: str):
        calls["template_name"] = name

        def _init_fn(args):
            calls["args"] = args
            return {"ok": True}

        return _init_fn

    monkeypatch.setattr(bootstrap, "set_reproducibility", fake_set_reproducibility)
    monkeypatch.setattr(bootstrap, "get_template_init_function", fake_get_init)

    result = bootstrap.init(cfg)
    assert result == {"ok": True}
    assert calls["seed"] == 777
    assert calls["template_name"] == "llm_finetuning"


def test_init_maps_import_error_to_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create({"common_args": {"template_name": "unknown"}})

    def fake_get_init(_: str):
        raise ImportError("boom")

    monkeypatch.setattr(bootstrap, "get_template_init_function", fake_get_init)
    monkeypatch.setattr(bootstrap, "list_available_templates", lambda: {"a": "A"})

    with pytest.raises(ValueError, match="not supported"):
        bootstrap.init(cfg)


def test_init_maps_attribute_error_to_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create({"common_args": {"template_name": "x"}})

    def fake_get_init(_: str):
        raise AttributeError("missing")

    monkeypatch.setattr(bootstrap, "get_template_init_function", fake_get_init)

    with pytest.raises(ValueError, match="initialisation function not found"):
        bootstrap.init(cfg)


def test_init_preserves_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create({"common_args": {"template_name": "x"}})

    def fake_get_init(_: str):
        raise RuntimeError("data error")

    monkeypatch.setattr(bootstrap, "get_template_init_function", fake_get_init)

    with pytest.raises(RuntimeError, match="data error"):
        bootstrap.init(cfg)


def test_init_wraps_other_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create({"common_args": {"template_name": "x"}})

    def fake_get_init(_: str):
        raise Exception("unexpected")

    monkeypatch.setattr(bootstrap, "get_template_init_function", fake_get_init)

    with pytest.raises(ValueError, match="Template initialisation failed"):
        bootstrap.init(cfg)
