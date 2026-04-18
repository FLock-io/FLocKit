"""Tests for arguments module — config loading and CLI parsing."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import arguments


def _write_yaml(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_parse_env_str_handles_missing_and_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("X_TEST", raising=False)
    assert arguments._parse_env_str("X_TEST") is None

    monkeypatch.setenv("X_TEST", "   ")
    assert arguments._parse_env_str("X_TEST") is None

    monkeypatch.setenv("X_TEST", "  value  ")
    assert arguments._parse_env_str("X_TEST") == "value"


def test_parse_env_int_handles_valid_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("X_PORT", raising=False)
    assert arguments._parse_env_int("X_PORT") is None

    monkeypatch.setenv("X_PORT", "")
    assert arguments._parse_env_int("X_PORT") is None

    monkeypatch.setenv("X_PORT", "5000")
    assert arguments._parse_env_int("X_PORT") == 5000

    monkeypatch.setenv("X_PORT", "not-int")
    with pytest.raises(ValueError, match="must be an integer"):
        arguments._parse_env_int("X_PORT")


def test_parse_env_overrides_parses_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "FLOCKIT_OVERRIDES",
        "a=1, malformed ,\n b=2 , c=3",
    )
    tokens = arguments._parse_env_overrides()
    assert tokens == ["a=1", "b=2", "c=3"]


def test_add_args_requires_conf_when_env_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLOCKIT_CONF", raising=False)
    monkeypatch.setattr("sys.argv", ["prog"])
    with pytest.raises(SystemExit) as exc:
        arguments.add_args()
    assert exc.value.code == 2


def test_add_args_accepts_flockit_conf_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    _write_yaml(cfg, "common_args:\n  template_name: llm_finetuning\n")
    monkeypatch.setenv("FLOCKIT_CONF", str(cfg))
    monkeypatch.setattr("sys.argv", ["prog"])
    args_ns, overrides = arguments.add_args()
    assert args_ns.yaml_config_file == str(cfg)
    assert overrides == []


def test_add_args_with_cli_overrides_and_unknown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    _write_yaml(cfg, "common_args:\n  template_name: llm_finetuning\n")

    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--conf",
            str(cfg),
            "common_args.run_mode=simulation",
            "train_args.proposer_num_epochs=3",
        ],
    )

    args_ns, overrides = arguments.add_args()
    assert args_ns.yaml_config_file == str(cfg)
    assert overrides == [
        "common_args.run_mode=simulation",
        "train_args.proposer_num_epochs=3",
    ]

    monkeypatch.setattr("sys.argv", ["prog", "--conf", str(cfg), "--bad"])  # unknown flag
    with pytest.raises(ValueError, match="Unknown CLI arguments"):
        arguments.add_args()


def test_validate_required_fields_and_port_cast() -> None:
    cfg = OmegaConf.create(
        {
            "common_args": {
                "template_name": "llm_finetuning",
                "run_mode": "Simulation",
                "port": "5001",
            }
        }
    )
    arguments._validate_required_fields(cfg)
    assert cfg.common_args.port == 5001


def test_validate_required_fields_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="must include 'common_args' section"):
        arguments._validate_required_fields(OmegaConf.create({}))

    with pytest.raises(ValueError, match="template_name"):
        arguments._validate_required_fields(OmegaConf.create({"common_args": {}}))

    with pytest.raises(ValueError, match="template_name cannot be empty"):
        arguments._validate_required_fields(
            OmegaConf.create({"common_args": {"template_name": ""}})
        )

    with pytest.raises(ValueError, match="run_mode"):
        arguments._validate_required_fields(
            OmegaConf.create(
                {"common_args": {"template_name": "llm_finetuning", "run_mode": "dev"}}
            )
        )

    with pytest.raises(ValueError, match=r"must be in \[1, 65535\]"):
        arguments._validate_required_fields(
            OmegaConf.create(
                {"common_args": {"template_name": "llm_finetuning", "port": 70000}}
            )
        )


def test_apply_command_line_overrides(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    cfg = OmegaConf.create(
        {
            "common_args": {"template_name": "llm_finetuning"},
            "data_args": {"data_path": "dataset.jsonl"},
        }
    )
    cmd_args = argparse.Namespace(
        data_path=str(data_dir),
        data_source="local",
        data_indices_path="indices.json",
        port=5050,
    )

    arguments._apply_command_line_overrides(cfg, cmd_args)

    assert cfg.data_args.data_path == os.path.normpath(str(data_dir / "dataset.jsonl"))
    assert cfg.data_args.data_source == "local"
    assert cfg.data_args.data_indices_path == "indices.json"
    assert cfg.common_args.port == 5050


def test_load_arguments_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.yaml"
    _write_yaml(
        cfg_file,
        "\n".join(
            [
                "common_args:",
                "  template_name: llm_finetuning",
                "  run_mode: production",
                "data_args:",
                "  data_path: old.jsonl",
            ]
        ),
    )

    override_dir = tmp_path / "incoming"
    override_dir.mkdir()

    monkeypatch.setenv("FLOCKIT_OVERRIDES", "common_args.run_mode=simulation")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--conf",
            str(cfg_file),
            "--data_path",
            str(override_dir),
            "--port",
            "5100",
            "data_args.data_source=local",
        ],
    )

    merged = arguments.load_arguments()
    assert merged.common_args.template_name == "llm_finetuning"
    assert merged.common_args.run_mode == "simulation"
    assert merged.common_args.port == 5100
    assert merged.data_args.data_source == "local"
    assert merged.data_args.data_path == os.path.normpath(str(override_dir / "old.jsonl"))


def test_load_arguments_rejects_missing_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    monkeypatch.setattr("sys.argv", ["prog", "--conf", str(missing)])

    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        arguments.load_arguments()
