"""Unit tests for evaluation metrics (Member 3 / M3-04, M3-07)."""

from __future__ import annotations

import pytest

from veridoc.evaluation import compare_modes, evaluate_mode
from veridoc.schemas import ExecutionMode


def test_evaluation_placeholders_raise() -> None:
    with pytest.raises(NotImplementedError):
        evaluate_mode({}, {}, ExecutionMode.BASELINE)
    with pytest.raises(TypeError):
        compare_modes()  # type: ignore[call-arg]
