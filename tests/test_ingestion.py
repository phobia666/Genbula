"""Unit tests for input ingestion (Member 1 / M1-01, M1-06)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from veridoc.ingestion import SUPPORTED_EXTENSIONS, load_document
from veridoc.schemas import IngestedDocument, IngestedPage, InputType


def _create_synthetic_image(path: Path, width: int = 240, height: int = 160) -> Path:
    """Create a synthetic receipt-like image in the format implied by path.suffix."""
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (width - 10, height - 10), (40, 40, 40), 2)
    cv2.putText(image, "RECEIPT 100.00", (25, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    ok = cv2.imwrite(str(path), image)
    assert ok, f"Failed to write synthetic image to {path}"
    return path


def _create_synthetic_pdf(path: Path, texts: list[str]) -> Path:
    """Create a synthetic PDF with one page per text entry."""
    doc = pymupdf.open()
    try:
        for text in texts:
            page = doc.new_page(width=200, height=300)
            if text:
                page.insert_text((20, 60), text, fontsize=12)
        doc.save(str(path))
    finally:
        doc.close()
    return path


def test_supported_extensions_include_all_required_formats() -> None:
    expected = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".pdf"}
    assert expected.issubset(SUPPORTED_EXTENSIONS)


@pytest.mark.parametrize(
    "ext",
    [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"],
)
def test_load_document_supports_all_image_formats(tmp_path: Path, ext: str) -> None:
    image_path = _create_synthetic_image(tmp_path / f"sample{ext}")
    original_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()

    doc = load_document(image_path)

    assert isinstance(doc, IngestedDocument)
    assert doc.input_type == InputType.IMAGE
    assert doc.source_path == str(image_path)
    assert len(doc.pages) == 1

    page = doc.pages[0]
    assert isinstance(page, IngestedPage)
    assert page.page_number == 1
    assert page.source_path == str(image_path)
    assert page.embedded_text is None
    assert isinstance(page.image, np.ndarray)
    assert page.image.dtype == np.uint8
    assert page.image.ndim == 3
    assert page.image.shape == (160, 240, 3)

    assert doc.metadata["extension"] == ext
    assert doc.metadata["page_count"] == 1
    # Verify original file was not mutated.
    assert hashlib.sha256(image_path.read_bytes()).hexdigest() == original_hash


def test_load_document_pdf_preserves_order_and_embedded_text(tmp_path: Path) -> None:
    pdf_path = _create_synthetic_pdf(
        tmp_path / "invoice.pdf",
        ["FreshMart Page 1", "", "Total Page 3"],
    )
    original_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    doc = load_document(pdf_path)

    assert isinstance(doc, IngestedDocument)
    assert doc.input_type == InputType.PDF
    assert doc.source_path == str(pdf_path)
    assert len(doc.pages) == 3
    assert doc.metadata["page_count"] == 3
    assert doc.metadata["has_embedded_text"] is True

    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    assert all(p.source_path == str(pdf_path) for p in doc.pages)
    assert all(isinstance(p.image, np.ndarray) and p.image.shape[2] == 3 for p in doc.pages)

    assert doc.pages[0].embedded_text is not None
    assert "FreshMart Page 1" in doc.pages[0].embedded_text
    assert doc.pages[1].embedded_text is None
    assert doc.pages[2].embedded_text is not None
    assert "Total Page 3" in doc.pages[2].embedded_text

    # Verify original PDF was not mutated.
    assert hashlib.sha256(pdf_path.read_bytes()).hexdigest() == original_hash


def test_load_document_uppercase_extension(tmp_path: Path) -> None:
    image_path = _create_synthetic_image(tmp_path / "SCAN.PNG")
    doc = load_document(image_path)
    assert doc.input_type == InputType.IMAGE
    assert doc.metadata["extension"] == ".png"


def test_load_document_unsupported_extension_raises(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not an invoice image", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_document(txt_file)


def test_load_document_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent.png"
    with pytest.raises(FileNotFoundError):
        load_document(missing)


def test_load_document_directory_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a regular file"):
        load_document(tmp_path)


def test_load_document_empty_file_raises(tmp_path: Path) -> None:
    empty_png = tmp_path / "empty.png"
    empty_png.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_document(empty_png)


def test_load_document_corrupted_image_raises(tmp_path: Path) -> None:
    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted-bytes")
    with pytest.raises(ValueError, match="Corrupted or unreadable"):
        load_document(corrupt_png)


def test_load_document_invalid_path_input_raises() -> None:
    with pytest.raises(ValueError):
        load_document(Path(""))
    with pytest.raises(ValueError):
        load_document(None)  # type: ignore[arg-type]


def test_load_document_unicode_filename(tmp_path: Path) -> None:
    image_path = tmp_path / "receipt_café_₹.png"
    image = np.full((120, 180, 3), 240, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    image_path.write_bytes(encoded.tobytes())

    doc = load_document(image_path)
    assert doc.input_type == InputType.IMAGE
    assert doc.pages[0].image.shape == (120, 180, 3)
