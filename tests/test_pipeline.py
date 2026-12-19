"""Unit tests for pipeline orchestrator (Member 3 / M3-03, M3-07)."""

from __future__ import annotations

from pathlib import Path

import pytest

from veridoc.pipeline import VeriDocPipeline
from veridoc.schemas import ExecutionMode


def test_pipeline_placeholder_raises() -> None:
    pipeline = VeriDocPipeline()
    with pytest.raises(NotImplementedError):
        pipeline.run(Path("sample.png"), mode=ExecutionMode.BASELINE)
