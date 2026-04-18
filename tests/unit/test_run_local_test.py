"""Tests for local_tests.run_local_test — config loading and federated simulation."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_tests.run_local_test import load_config, run_federated_simulation


def _write_yaml(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config(str(tmp_path / "missing.yaml"))


def test_load_config_applies_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    _write_yaml(
        cfg_file,
        "\n".join(
            [
                "common_args:",
                "  template_name: llm_finetuning",
                "data_args:",
                "  data_path: old.jsonl",
            ]
        ),
    )

    cfg = load_config(
        str(cfg_file),
        data_path="new.jsonl",
        data_source="local",
        data_indices_path="idx.json",
    )

    assert cfg.common_args.template_name == "llm_finetuning"
    assert cfg.data_args.data_path == "new.jsonl"
    assert cfg.data_args.data_source == "local"
    assert cfg.data_args.data_indices_path == "idx.json"


def test_load_config_requires_template_name(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad.yaml"
    _write_yaml(cfg_file, "common_args:\n  run_mode: simulation\n")

    with pytest.raises(ValueError, match="template_name"):
        load_config(str(cfg_file))


class FakeTaskModel:
    def __init__(self) -> None:
        self.train_calls = []
        self.aggregate_calls = []
        self.evaluate_calls = []
        self._losses = iter([10.0, 9.0, 8.0])

    def train(self, parameters=None):
        self.train_calls.append(parameters)
        if parameters is None:
            return b"init-params"
        return parameters + b"-client"

    def aggregate(self, parameters_list):
        self.aggregate_calls.append(list(parameters_list))
        return b"agg" + b"|".join(parameters_list)

    def evaluate(self, parameters):
        self.evaluate_calls.append(parameters)
        return next(self._losses)


def test_run_federated_simulation_calls_train_aggregate_evaluate() -> None:
    model = FakeTaskModel()
    run_federated_simulation(model, num_rounds=2, num_clients=3)

    assert len(model.train_calls) == 7  # 1 baseline + (2 rounds * 3 clients)
    assert model.train_calls[0] is None
    assert len(model.aggregate_calls) == 3  # baseline + 2 rounds
    assert len(model.evaluate_calls) == 3   # baseline + 2 rounds


def test_run_federated_simulation_accepts_non_numeric_loss() -> None:
    class NonNumericLossModel(FakeTaskModel):
        def __init__(self) -> None:
            super().__init__()
            self._losses = iter(["n/a", "still-n/a"])

    model = NonNumericLossModel()
    run_federated_simulation(model, num_rounds=1, num_clients=1)
    assert len(model.evaluate_calls) == 2
