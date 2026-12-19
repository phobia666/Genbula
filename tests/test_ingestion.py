"""Unit tests for input ingestion (Member 1 / M1-01, M1-06)."""

from __future__ import annotations

from pathlib import Path

import pytest

from veridoc.ingestion import SUPPORTED_EXTENSIONS, load_document


def test_supported_extensions_include_images_and_pdf() -> None:
    assert ".png" in SUPPORTED_EXTENSIONS
    assert ".jpg" in SUPPORTED_EXTENSIONS
    assert ".jpeg" in SUPPORTED_EXTENSIONS
    assert ".pdf" in SUPPORTED_EXTENSIONS


def test_load_document_placeholder_raises() -> None:
    with pytest.raises(NotImplementedError):
        load_document(Path("nonexistent.png"))
