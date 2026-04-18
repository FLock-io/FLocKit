"""Tests for output_manager — output directory path resolution."""

from __future__ import annotations

import os

from omegaconf import OmegaConf

from constants import REPO_ROOT
from templates.utils.output_manager import (
    get_checkpoint_dir,
    get_datasets_cache_dir,
    get_inference_dir,
    get_output_root,
)


def test_get_output_root_default_is_under_repo() -> None:
    root = get_output_root()
    assert os.path.isabs(root)
    assert root.startswith(REPO_ROOT)
    assert root.endswith("output")


def test_get_output_root_uses_relative_config_path() -> None:
    cfg = OmegaConf.create({"tracking_args": {"output_root": "artifacts"}})
    root = get_output_root(cfg)
    assert root == os.path.abspath(os.path.join(REPO_ROOT, "artifacts"))


def test_get_output_root_uses_absolute_config_path(tmp_path) -> None:
    output_dir = tmp_path / "flockit-output"
    cfg = OmegaConf.create({"tracking_args": {"output_root": str(output_dir)}})
    root = get_output_root(cfg)
    assert root == str(output_dir)


def test_get_checkpoint_dir_paths(tmp_path) -> None:
    base = str(tmp_path / "flock")
    assert get_checkpoint_dir(base) == os.path.abspath(os.path.join(base, "checkpoints"))
    assert get_checkpoint_dir(base, "run1") == os.path.abspath(os.path.join(base, "checkpoints", "run1"))


def test_get_datasets_cache_dir_sanitizes_dataset_name(tmp_path) -> None:
    path = get_datasets_cache_dir("org/dataset", output_root=str(tmp_path / "flock"))
    assert path == os.path.abspath(os.path.join(str(tmp_path / "flock"), "datasets_cache", "org__dataset", "extracted"))


def test_get_inference_dir_uses_output_root_and_subdir(tmp_path) -> None:
    output_root = tmp_path / "flock"
    cfg = OmegaConf.create({"tracking_args": {"output_root": str(output_root)}})
    path = get_inference_dir(cfg, subdir="exp-a")
    assert path == os.path.abspath(os.path.join(str(output_root), "inference", "exp-a"))
