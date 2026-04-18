"""Tests for templates registry — template resolution and registration."""

from __future__ import annotations

import types

import pytest

import templates


@pytest.fixture(autouse=True)
def restore_registry() -> None:
    original = dict(templates.TEMPLATE_REGISTRY)
    try:
        yield
    finally:
        templates.TEMPLATE_REGISTRY.clear()
        templates.TEMPLATE_REGISTRY.update(original)


def test_get_template_init_function_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        templates.get_template_init_function("")


def test_get_template_init_function_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="not found"):
        templates.get_template_init_function("unknown-template")


def test_get_template_init_function_rejects_none_registered_path() -> None:
    templates.TEMPLATE_REGISTRY["x"] = None
    with pytest.raises(ValueError, match="does not have a registered"):
        templates.get_template_init_function("x")


def test_get_template_init_function_success(monkeypatch: pytest.MonkeyPatch) -> None:
    def init_fn(_args):
        return "ok"

    mod = types.SimpleNamespace(entry=init_fn)
    templates.TEMPLATE_REGISTRY["custom"] = "pkg.mod.entry"

    monkeypatch.setattr(templates.importlib, "import_module", lambda _path: mod)

    resolved = templates.get_template_init_function("custom")
    assert resolved is init_fn


def test_get_template_init_function_rejects_non_callable(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.SimpleNamespace(entry=123)
    templates.TEMPLATE_REGISTRY["custom"] = "pkg.mod.entry"
    monkeypatch.setattr(templates.importlib, "import_module", lambda _path: mod)

    with pytest.raises(ValueError, match="not callable"):
        templates.get_template_init_function("custom")


def test_get_template_init_function_wraps_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    templates.TEMPLATE_REGISTRY["custom"] = "pkg.mod.entry"

    def _boom(_: str):
        raise ImportError("boom")

    monkeypatch.setattr(templates.importlib, "import_module", _boom)

    with pytest.raises(ValueError, match="Failed to load template"):
        templates.get_template_init_function("custom")


def test_list_and_availability_helpers() -> None:
    listing = templates.list_available_templates()
    assert set(templates.TEMPLATE_REGISTRY).issubset(set(listing))

    one = next(iter(templates.TEMPLATE_REGISTRY))
    assert templates.is_template_available(one)


def test_register_template_success_and_duplicate() -> None:
    templates.register_template("new_template", "a.b.c")
    assert templates.TEMPLATE_REGISTRY["new_template"] == "a.b.c"

    with pytest.raises(ValueError, match="already registered"):
        templates.register_template("new_template", "x.y.z")


def test_register_template_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        templates.register_template("", "a.b")

    with pytest.raises(ValueError, match="cannot be empty"):
        templates.register_template("valid", "")
