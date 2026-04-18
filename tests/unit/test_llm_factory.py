"""Tests for templates.llm_finetuning.factory — MLX vs PyTorch trainer selection."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from templates.llm_finetuning import factory


class _FakeTrainer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeMLXTrainer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_is_mlx_runtime_available_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(factory, "MLX_AVAILABLE", True)
    monkeypatch.setattr(factory, "_is_mlx_runtime_available", lambda **_: True)

    assert factory.is_mlx_runtime_available() is True


def test_is_mlx_runtime_available_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(factory, "MLX_AVAILABLE", False)
    monkeypatch.setattr(factory, "_is_mlx_runtime_available", lambda **_: True)

    assert factory.is_mlx_runtime_available() is False


def test_create_trainer_returns_mlx_when_requested_and_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(factory, "Trainer", _FakeTrainer)
    monkeypatch.setattr(factory, "MLXTrainer", _FakeMLXTrainer)
    monkeypatch.setattr(factory, "MLX_AVAILABLE", True)
    monkeypatch.setattr(factory, "_is_mlx_runtime_available", lambda **_: True)

    trainer = factory.create_trainer(
        model=types.SimpleNamespace(),
        local_train_dataset=[1, 2],
        output_dir="/tmp/out",
        model_save_steps=12,
        use_mlx=True,
    )

    assert isinstance(trainer, _FakeMLXTrainer)
    assert trainer.kwargs["model_save_steps"] == 12


def test_create_trainer_falls_back_to_torch_when_mlx_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(factory, "Trainer", _FakeTrainer)
    monkeypatch.setattr(factory, "MLX_AVAILABLE", False)
    monkeypatch.setattr(factory, "_is_mlx_runtime_available", lambda **_: False)

    trainer = factory.create_trainer(
        model=types.SimpleNamespace(),
        local_train_dataset=[1, 2],
        output_dir="/tmp/out",
        model_save_steps=34,
        use_mlx=True,
    )

    assert isinstance(trainer, _FakeTrainer)
    assert trainer.kwargs["model_save_steps"] == 34


def test_create_trainer_uses_torch_when_not_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(factory, "Trainer", _FakeTrainer)

    trainer = factory.create_trainer(
        model=types.SimpleNamespace(),
        local_train_dataset=[1],
        output_dir="/tmp/out",
        model_save_steps=10,
        use_mlx=False,
    )

    assert isinstance(trainer, _FakeTrainer)


def test_is_mlx_runtime_available_false_when_not_apple_silicon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(factory, "MLX_AVAILABLE", True)
    monkeypatch.setattr(factory, "_is_mlx_runtime_available", lambda **_: False)
    assert factory.is_mlx_runtime_available() is False
