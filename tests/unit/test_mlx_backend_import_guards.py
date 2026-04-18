"""Tests for MLX backend modules — import safety when MLX is unavailable."""

from __future__ import annotations

import ast
from pathlib import Path


def _assert_uses_guard_base(path: Path, class_names: list[str]) -> None:
    module = ast.parse(path.read_text(encoding="utf-8"))
    base_assignments = {
        node.targets[0].id: ast.unparse(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }

    assert "_MLXModuleBase" in base_assignments

    guarded_classes = {
        node.name: [ast.unparse(base) for base in node.bases]
        for node in module.body
        if isinstance(node, ast.ClassDef)
    }

    for class_name in class_names:
        assert guarded_classes[class_name] == ["_MLXModuleBase"]


def test_time_series_mlx_backend_uses_guarded_base() -> None:
    path = Path(__file__).resolve().parents[2] / "templates" / "time_series_prediction" / "glucose_prediction" / "mlx_backend.py"
    _assert_uses_guard_base(path, ["_BidirectionalLSTMBase", "MLXNNPG"])


def test_graph_mlx_backend_uses_guarded_base() -> None:
    path = Path(__file__).resolve().parents[2] / "templates" / "graph_node_classification" / "fedgcn" / "mlx_backend.py"
    _assert_uses_guard_base(path, ["MLXGraphConvolutionLayer", "MLXSimpleGCN"])


def test_asr_mlx_backend_uses_guarded_base() -> None:
    path = Path(__file__).resolve().parents[2] / "templates" / "automatic_speech_recognition" / "mlx_backend.py"
    _assert_uses_guard_base(path, ["MLXASRModel"])
