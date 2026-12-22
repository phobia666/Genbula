"""Unit tests for PaddleOCR wrapper (Member 2 / M2-02, M2-07)."""

from __future__ import annotations

from typing import Any

import pytest

from veridoc.ocr import OCREngine


class _FakeImage:
    """Minimal array-like stand-in so tests run offline without NumPy."""

    def __init__(
        self,
        shape: tuple[int, ...],
        min_val: int = 0,
        max_val: int = 255,
    ) -> None:
        self.shape = shape
        size = 1
        for dim in shape:
            size *= dim
        self.size = size
        self._min = min_val
        self._max = max_val

    def min(self) -> int:
        return self._min

    def max(self) -> int:
        return self._max


class _FakePaddleOCR:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[tuple[Any, bool]] = []

    def ocr(self, image: Any, cls: bool = True) -> Any:
        self.calls.append((image, cls))
        return self.response


def test_run_parses_paddle_output_and_reuses_instance() -> None:
    fake_output = [
        [
            ([[0, 0], [100, 0], [100, 20], [0, 20]], ("FreshMart Grocery", 0.98)),
            ([[0, 25], [80, 25], [80, 45], [0, 45]], ("TOTAL 215.25", 0.90)),
        ]
    ]
    fake_client = _FakePaddleOCR(fake_output)
    engine = OCREngine(ocr_client=fake_client)
    image = _FakeImage((100, 200, 3))

    first = engine.run(image, page_number=1)
    second = engine.run(image, page_number=2)

    assert len(fake_client.calls) == 2
    assert all(cls_flag is True for _, cls_flag in fake_client.calls)
    assert first.page_number == 1
    assert first.raw_text == "FreshMart Grocery\nTOTAL 215.25"
    assert len(first.tokens) == 2
    assert first.tokens[0].bbox == [[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]]
    assert first.mean_confidence == pytest.approx(0.94)
    assert second.page_number == 2


def test_run_returns_empty_result_for_blank_image_without_calling_ocr() -> None:
    fake_client = _FakePaddleOCR([[([[0, 0]], ("ignored", 0.99))]])
    engine = OCREngine(ocr_client=fake_client)
    blank = _FakeImage((64, 64, 3), min_val=255, max_val=255)

    result = engine.run(blank, page_number=1)

    assert fake_client.calls == []
    assert result.raw_text == ""
    assert result.tokens == []
    assert result.mean_confidence == 0.0


@pytest.mark.parametrize("empty_response", [None, [], [None], [[]]])
def test_run_handles_empty_ocr_output(empty_response: Any) -> None:
    fake_client = _FakePaddleOCR(empty_response)
    engine = OCREngine(ocr_client=fake_client)

    result = engine.run(_FakeImage((64, 64)), page_number=1)

    assert result.raw_text == ""
    assert result.tokens == []
    assert result.mean_confidence == 0.0


def test_run_skips_malformed_and_blank_tokens_and_clamps_confidence() -> None:
    fake_output = [
        [
            ([[1, 2], [3, 4]], ("  Valid Line  ", 1.5)),
            ([[1, 2], [3, 4]], ("   ", 0.8)),
            ([[1, 2], [3, 4]], ("Bad Conf", "not-a-float")),
            ("bad-entry",),
        ]
    ]
    engine = OCREngine(ocr_client=_FakePaddleOCR(fake_output))

    result = engine.run(_FakeImage((50, 50, 3)), page_number=1)

    assert result.raw_text == "Valid Line"
    assert len(result.tokens) == 1
    assert result.tokens[0].confidence == 1.0
    assert result.mean_confidence == 1.0


def test_run_rejects_invalid_inputs() -> None:
    engine = OCREngine(ocr_client=_FakePaddleOCR([]))

    with pytest.raises(ValueError, match="page_number"):
        engine.run(_FakeImage((10, 10)), page_number=0)
    with pytest.raises(ValueError, match="NumPy array"):
        engine.run(None)
    with pytest.raises(ValueError, match="empty"):
        engine.run(_FakeImage((0, 10)))
    with pytest.raises(ValueError, match="Unsupported image shape"):
        engine.run(_FakeImage((10, 10, 5)))
