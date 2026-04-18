"""Tests for main module — application entry point and error handling."""

from __future__ import annotations


import pytest
from omegaconf import OmegaConf

import main as app_main


def test_main_success_path(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create({"common_args": {"template_name": "llm_finetuning", "port": 5055}})
    fake_model = object()
    calls: dict[str, object] = {}

    class FakeSDK:
        def __init__(self, model, debug: bool, port: int) -> None:
            calls["model"] = model
            calls["debug"] = debug
            calls["port"] = port

        def run(self) -> None:
            calls["ran"] = True

    monkeypatch.setattr(app_main, "setup_logger", lambda level="INFO": None)
    monkeypatch.setattr(app_main, "load_arguments", lambda: cfg)
    monkeypatch.setattr(app_main, "init", lambda args: fake_model)
    monkeypatch.setattr(app_main, "FlockSDK", FakeSDK)

    app_main.main()

    assert calls == {
        "model": fake_model,
        "debug": False,
        "port": 5055,
        "ran": True,
    }


def test_main_uses_default_port_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create({"common_args": {"template_name": "llm_finetuning"}})
    fake_model = object()
    calls = {}

    class FakeSDK:
        def __init__(self, model, debug: bool, port: int) -> None:
            calls["port"] = port

        def run(self) -> None:
            calls["ran"] = True

    monkeypatch.setattr(app_main, "setup_logger", lambda level="INFO": None)
    monkeypatch.setattr(app_main, "load_arguments", lambda: cfg)
    monkeypatch.setattr(app_main, "init", lambda args: fake_model)
    monkeypatch.setattr(app_main, "FlockSDK", FakeSDK)

    app_main.main()
    assert calls["ran"] is True
    assert calls["port"] == app_main.DEFAULT_SDK_PORT


@pytest.mark.parametrize(
    "error, expected_code",
    [
        (FileNotFoundError("missing"), 1),
        (ValueError("bad config"), 1),
        (ImportError("missing dep"), 1),
        (KeyboardInterrupt(), 130),
        (RuntimeError("unknown"), 1),
    ],
)
def test_main_error_paths_exit_with_expected_codes(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_code: int,
) -> None:
    monkeypatch.setattr(app_main, "setup_logger", lambda level="INFO": None)

    def _boom():
        raise error

    monkeypatch.setattr(app_main, "load_arguments", _boom)

    with pytest.raises(SystemExit) as exc_info:
        app_main.main()

    assert exc_info.value.code == expected_code
