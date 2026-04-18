"""Tests for templates.utils.device.DeviceManager — device configuration and setup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from templates.utils import device as device_module
from templates.utils.device import DeviceManager


torch = pytest.importorskip("torch")


def _dm(config: dict | None = None) -> DeviceManager:
    dm = object.__new__(DeviceManager)
    dm.config = config or {}
    dm._is_apple_silicon = lambda: False  # type: ignore[method-assign]
    return dm


def test_load_config_missing_and_invalid_json(tmp_path: Path) -> None:
    dm = _dm()

    assert dm.load_config(None) == {}
    assert dm.load_config(str(tmp_path / "missing.json")) == {}

    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        dm.load_config(str(bad))


def test_load_config_valid_json(tmp_path: Path) -> None:
    dm = _dm()
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"models_without_nccl": ["llama"]}), encoding="utf-8")

    loaded = dm.load_config(str(cfg))
    assert loaded == {"models_without_nccl": ["llama"]}


def test_setup_device_with_override_falls_back_to_cpu_when_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    dm = _dm()
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    device_map, ddp, grad_steps, is_apple = dm.setup_device(
        model_name="m",
        proposer_train_batch_size=8,
        proposer_train_micro_batch_size=2,
        device_override="cuda:0",
    )

    assert device_map == "cpu"
    assert ddp is False
    assert grad_steps == 4
    assert is_apple is False


def test_setup_device_with_override_normalizes_cuda_index(monkeypatch: pytest.MonkeyPatch) -> None:
    dm = _dm()
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    device_map, ddp, grad_steps, _ = dm.setup_device(
        model_name="m",
        proposer_train_batch_size=10,
        proposer_train_micro_batch_size=3,
        device_override="cuda:9",
    )

    assert device_map == {"": 0}
    assert ddp is False
    assert grad_steps == 3


def test_setup_device_ddp_override_uses_local_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    dm = _dm()
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")

    device_map, ddp, grad_steps, _ = dm.setup_device(
        model_name="m",
        proposer_train_batch_size=8,
        proposer_train_micro_batch_size=2,
        device_override="cuda:0",
    )

    assert device_map == {"": 1}
    assert ddp is True
    assert grad_steps == 4


def test_setup_device_without_override_cpu_or_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    dm = _dm()
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    dm._is_apple_silicon = lambda: True  # type: ignore[method-assign]
    device_map, ddp, grad_steps, is_apple = dm.setup_device("m", 6, 2)
    assert (device_map, ddp, grad_steps, is_apple) == ("mps", False, 3, True)

    dm._is_apple_silicon = lambda: False  # type: ignore[method-assign]
    device_map, ddp, grad_steps, is_apple = dm.setup_device("m", 6, 2)
    assert (device_map, ddp, grad_steps, is_apple) == ("cpu", False, 3, False)


def test_setup_device_without_override_cuda_path(monkeypatch: pytest.MonkeyPatch) -> None:
    dm = _dm({"models_without_nccl": ["llama"]})
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    device_map, ddp, grad_steps, is_apple = dm.setup_device("llama-3", 9, 3)
    assert device_map == {"": 0}
    assert ddp is False
    assert grad_steps == 3
    assert is_apple is False


def test_lightweight_is_apple_silicon_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(device_module.platform, "machine", lambda: "arm64")
    assert device_module.is_apple_silicon() is True

    monkeypatch.setattr(device_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(device_module.platform, "machine", lambda: "x86_64")
    assert device_module.is_apple_silicon() is False


def test_is_apple_silicon_sysctl_fallback_for_translated_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Result:
        returncode = 0
        stdout = "1\n"

    monkeypatch.setattr(device_module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(device_module.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(device_module.subprocess, "run", lambda *args, **kwargs: _Result())
    assert device_module.is_apple_silicon() is True


def test_is_mlx_installed_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_module.importlib.util, "find_spec", lambda _name: object())
    assert device_module.is_mlx_installed() is True

    monkeypatch.setattr(device_module.importlib.util, "find_spec", lambda _name: None)
    assert device_module.is_mlx_installed() is False


def test_is_mlx_runtime_available_requires_apple_silicon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_module, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(device_module.importlib.util, "find_spec", lambda _name: object())
    assert device_module.is_mlx_runtime_available(require_apple_silicon=True) is False


def test_is_mlx_runtime_available_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeMx:
        @staticmethod
        def default_device() -> str:
            return "gpu"

    monkeypatch.setattr(device_module, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(device_module.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(device_module.importlib, "import_module", lambda _name: _FakeMx)
    assert device_module.is_mlx_runtime_available(require_apple_silicon=True) is True


def test_resolve_torch_device_auto_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    device = device_module.resolve_torch_device("auto", prefer_mlx=True)
    assert str(device) == "cuda:0"


def test_resolve_torch_device_auto_prefers_mps_when_mlx_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(device_module, "is_mlx_installed", lambda: True)
    monkeypatch.setattr(device_module, "is_torch_mps_available", lambda: True)

    device = device_module.resolve_torch_device("auto", prefer_mlx=True)
    assert str(device) == "mps"


def test_resolve_torch_device_cuda_falls_back_to_mps_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(device_module, "is_mlx_installed", lambda: True)
    monkeypatch.setattr(device_module, "is_torch_mps_available", lambda: True)

    device = device_module.resolve_torch_device("cuda:0", prefer_mlx=True)
    assert str(device) == "mps"


def test_should_enable_mlx_runtime_auto_respects_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_module, "is_mlx_runtime_available", lambda require_apple_silicon=True: True)

    assert device_module.should_enable_mlx_runtime("auto", prefer_mlx=True) is True
    assert device_module.should_enable_mlx_runtime("auto", prefer_mlx=False) is False


def test_should_enable_mlx_runtime_does_not_override_explicit_cpu_or_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_module, "is_mlx_runtime_available", lambda require_apple_silicon=True: True)

    assert device_module.should_enable_mlx_runtime("cpu", prefer_mlx=True) is False
    assert device_module.should_enable_mlx_runtime("cuda:0", prefer_mlx=True) is False


def test_should_enable_mlx_runtime_supports_explicit_or_alias_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_module, "is_mlx_runtime_available", lambda require_apple_silicon=True: True)

    assert device_module.should_enable_mlx_runtime("mlx", prefer_mlx=False) is True
    assert device_module.should_enable_mlx_runtime("mps", prefer_mlx=False) is False
    assert device_module.should_enable_mlx_runtime("mps", prefer_mlx=False, allow_mps_alias=True) is True


def test_resolve_torch_device_cpu_only_host_defaults_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure CPU hosts (no CUDA, no MPS) must land on CPU for any request."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(device_module, "is_mlx_installed", lambda: False)
    monkeypatch.setattr(device_module, "is_torch_mps_available", lambda: False)

    assert str(device_module.resolve_torch_device("auto")) == "cpu"
    assert str(device_module.resolve_torch_device("cuda:0")) == "cpu"
    assert str(device_module.resolve_torch_device("mps")) == "cpu"
    assert str(device_module.resolve_torch_device("cpu")) == "cpu"


def test_resolve_torch_device_validates_cuda_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requesting an out-of-range CUDA index must fall back to cuda:0."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    assert str(device_module.resolve_torch_device("cuda:7")) == "cuda:0"
    assert str(device_module.resolve_torch_device("cuda")) == "cuda:0"
    assert str(device_module.resolve_torch_device("cuda:garbage")) == "cuda:0"


def test_resolve_torch_device_unknown_string_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``mlx``/typos must fall back gracefully instead of crashing later."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(device_module, "is_mlx_installed", lambda: False)
    monkeypatch.setattr(device_module, "is_torch_mps_available", lambda: False)

    assert str(device_module.resolve_torch_device("mlx")) == "cpu"
    assert str(device_module.resolve_torch_device("totally-bogus")) == "cpu"


def test_resolve_torch_device_auto_mps_when_no_cuda_no_mlx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MPS should be preferred over CPU when no CUDA and no MLX preference."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(device_module, "is_mlx_installed", lambda: False)
    monkeypatch.setattr(device_module, "is_torch_mps_available", lambda: True)

    assert str(device_module.resolve_torch_device("auto", prefer_mlx=False)) == "mps"
