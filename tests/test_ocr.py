"""Unit tests for PaddleOCR wrapper (Member 2 / M2-02, M2-07)."""

from __future__ import annotations

import pytest

from veridoc.ocr import OCREngine


def test_ocr_engine_placeholder_raises() -> None:
    engine = OCREngine()
    with pytest.raises(NotImplementedError):
        engine.run(image=None)
