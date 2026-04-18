"""Tests for constants — project-wide constant values."""

from __future__ import annotations

from constants import (
    AVAILABLE_TEMPLATES,
    AUTOMATIC_SPEECH_RECOGNITION,
    GRAPH_NODE_CLASSIFICATION,
    LLM_FINETUNING,
    TIME_SERIES_PREDICTION,
    get_template_choices,
    is_valid_template,
)


def test_available_templates_contains_expected_names() -> None:
    assert LLM_FINETUNING in AVAILABLE_TEMPLATES
    assert AUTOMATIC_SPEECH_RECOGNITION in AVAILABLE_TEMPLATES
    assert TIME_SERIES_PREDICTION in AVAILABLE_TEMPLATES
    assert GRAPH_NODE_CLASSIFICATION in AVAILABLE_TEMPLATES


def test_is_valid_template() -> None:
    assert is_valid_template(LLM_FINETUNING)
    assert not is_valid_template("unknown_template")


def test_get_template_choices_contains_all_templates() -> None:
    choices = get_template_choices()
    for name in AVAILABLE_TEMPLATES:
        assert name in choices
