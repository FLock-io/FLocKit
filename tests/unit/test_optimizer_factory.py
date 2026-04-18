"""Tests for optimizer_factory — optimizer creation and configuration."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from templates.utils.optimizer_factory import create_optimizer


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trainable = nn.Linear(4, 2)
        self.frozen = nn.Linear(2, 1)
        for p in self.frozen.parameters():
            p.requires_grad = False


def _param_ids(params) -> set[int]:
    return {id(p) for p in params}


def test_create_optimizer_supports_adam_adamw_sgd() -> None:
    model = TinyModel()

    adam = create_optimizer(model, "adam", lr=1e-3)
    assert adam.__class__.__name__ == "Adam"

    adamw = create_optimizer(model, "ADAMW", lr=1e-3)
    assert adamw.__class__.__name__ == "AdamW"

    sgd = create_optimizer(model, "sgd", lr=1e-2, momentum=0.8)
    assert sgd.__class__.__name__ == "SGD"
    assert sgd.param_groups[0]["momentum"] == pytest.approx(0.8)


def test_create_optimizer_only_trainable_filters_parameters() -> None:
    model = TinyModel()
    opt = create_optimizer(model, "adam", lr=1e-3, only_trainable=True)

    expected = _param_ids([p for p in model.parameters() if p.requires_grad])
    got = _param_ids(opt.param_groups[0]["params"])

    assert got == expected


def test_create_optimizer_can_include_frozen_parameters() -> None:
    model = TinyModel()
    opt = create_optimizer(model, "adam", lr=1e-3, only_trainable=False)

    expected = _param_ids(list(model.parameters()))
    got = _param_ids(opt.param_groups[0]["params"])

    assert got == expected


def test_create_optimizer_rejects_unsupported_name() -> None:
    model = TinyModel()
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        create_optimizer(model, "rmsprop", lr=1e-3)
