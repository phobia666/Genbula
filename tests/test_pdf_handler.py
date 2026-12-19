"""Unit tests for PDF handling (Member 1 / M1-02, M1-06)."""

from __future__ import annotations

from pathlib import Path

import pytest

from veridoc.pdf_handler import extract_pdf_text, render_pdf_pages


def test_pdf_handler_placeholders_raise() -> None:
    with pytest.raises(NotImplementedError):
        extract_pdf_text(Path("sample.pdf"))
    with pytest.raises(NotImplementedError):
        render_pdf_pages(Path("sample.pdf"))
