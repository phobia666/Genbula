"""Unit tests for PDF handling (Member 1 / M1-02, M1-06)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from veridoc.pdf_handler import (
    MAX_RENDER_DPI,
    PDF_DEFAULT_DPI,
    extract_pdf_text,
    render_pdf_pages,
)


def _create_text_pdf(
    path: Path,
    page_texts: list[str],
    width: float = 400,
    height: float = 600,
) -> Path:
    """Create a synthetic PDF with one page per text entry."""
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page(width=width, height=height)
            if text:
                page.insert_text((50, 80), text, fontsize=14)
        doc.save(str(path))
    finally:
        doc.close()
    return path


def _create_scanned_pdf(
    path: Path,
    num_pages: int = 1,
    width: int = 300,
    height: int = 400,
) -> Path:
    """Create a synthetic image-only PDF with no embedded text layer."""
    doc = pymupdf.open()
    try:
        for idx in range(num_pages):
            image = np.full((height, width, 3), 255, dtype=np.uint8)
            cv2.putText(
                image,
                f"SCANNED PAGE {idx + 1}",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
            )
            ok, encoded = cv2.imencode(".png", image)
            assert ok
            page = doc.new_page(width=float(width), height=float(height))
            page.insert_image(page.rect, stream=encoded.tobytes())
        doc.save(str(path))
    finally:
        doc.close()
    return path


def test_extract_pdf_text_single_page(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(tmp_path / "single.pdf", ["Invoice INV-001 Total 215.25"])
    texts = extract_pdf_text(pdf_path)
    assert len(texts) == 1
    assert texts[0] is not None
    assert "INV-001" in texts[0]


def test_extract_pdf_text_multi_page_preserves_order(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "multi.pdf",
        ["First Page Merchant A", "Second Page Items", "Third Page Total 500"],
    )
    texts = extract_pdf_text(pdf_path)
    assert len(texts) == 3
    assert "First Page" in (texts[0] or "")
    assert "Second Page" in (texts[1] or "")
    assert "Third Page" in (texts[2] or "")


def test_extract_pdf_text_scanned_pdf_returns_none(tmp_path: Path) -> None:
    pdf_path = _create_scanned_pdf(tmp_path / "scanned.pdf", num_pages=2)
    texts = extract_pdf_text(pdf_path)
    assert texts == [None, None]


def test_extract_pdf_text_mixed_text_and_blank_pages(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "mixed.pdf",
        ["Header Page", "", "   ", "Footer Page"],
    )
    texts = extract_pdf_text(pdf_path)
    assert len(texts) == 4
    assert texts[0] is not None and "Header Page" in texts[0]
    assert texts[1] is None
    assert texts[2] is None
    assert texts[3] is not None and "Footer Page" in texts[3]


def test_render_pdf_pages_default_dpi_and_bgr_output(tmp_path: Path) -> None:
    page_w_pt, page_h_pt = 144.0, 216.0  # 2in x 3in
    pdf_path = _create_text_pdf(
        tmp_path / "render_default.pdf",
        ["DPI test"],
        width=page_w_pt,
        height=page_h_pt,
    )
    pages = render_pdf_pages(pdf_path)
    assert len(pages) == 1

    img = pages[0]
    assert isinstance(img, np.ndarray)
    assert img.dtype == np.uint8
    assert img.ndim == 3
    assert img.shape[2] == 3
    assert img.flags.writeable

    expected_w = round(page_w_pt * PDF_DEFAULT_DPI / 72.0)
    expected_h = round(page_h_pt * PDF_DEFAULT_DPI / 72.0)
    assert abs(img.shape[1] - expected_w) <= 1
    assert abs(img.shape[0] - expected_h) <= 1


def test_render_pdf_pages_custom_dpi_dimensions(tmp_path: Path) -> None:
    page_w_pt, page_h_pt = 72.0, 144.0  # 1in x 2in
    pdf_path = _create_text_pdf(
        tmp_path / "render_150.pdf",
        ["Page 1"],
        width=page_w_pt,
        height=page_h_pt,
    )
    pages_150 = render_pdf_pages(pdf_path, dpi=150)
    pages_300 = render_pdf_pages(pdf_path, dpi=300)

    assert pages_150[0].shape[1] == 150
    assert pages_150[0].shape[0] == 300
    assert pages_300[0].shape[1] == 300
    assert pages_300[0].shape[0] == 600


def test_render_pdf_pages_preserves_color_channel_order_bgr(tmp_path: Path) -> None:
    """Pure red RGB drawn in PDF must appear as BGR (0, 0, 255) in OpenCV array."""
    pdf_path = tmp_path / "red.pdf"
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=72, height=72)
        page.draw_rect(page.rect, color=(1, 0, 0), fill=(1, 0, 0))
        doc.save(str(pdf_path))
    finally:
        doc.close()

    pages = render_pdf_pages(pdf_path, dpi=72)
    center_pixel = pages[0][36, 36]
    # OpenCV BGR order: Blue low, Green low, Red high
    assert center_pixel[0] < 10
    assert center_pixel[1] < 10
    assert center_pixel[2] > 245


def test_render_pdf_pages_multi_page_order(tmp_path: Path) -> None:
    """Each page has a distinct solid color so order can be verified directly."""
    pdf_path = tmp_path / "colors.pdf"
    rgb_colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    doc = pymupdf.open()
    try:
        for rgb in rgb_colors:
            page = doc.new_page(width=72, height=72)
            page.draw_rect(page.rect, color=rgb, fill=rgb)
        doc.save(str(pdf_path))
    finally:
        doc.close()

    pages = render_pdf_pages(pdf_path, dpi=72)
    assert len(pages) == 3
    assert pages[0][36, 36, 2] > 240  # Red
    assert pages[1][36, 36, 1] > 240  # Green
    assert pages[2][36, 36, 0] > 240  # Blue


def test_missing_pdf_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(FileNotFoundError):
        extract_pdf_text(missing)
    with pytest.raises(FileNotFoundError):
        render_pdf_pages(missing)


def test_empty_pdf_file_raises_value_error(tmp_path: Path) -> None:
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        extract_pdf_text(empty_pdf)
    with pytest.raises(ValueError, match="empty"):
        render_pdf_pages(empty_pdf)


def test_invalid_pdf_content_raises_value_error(tmp_path: Path) -> None:
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a real pdf document")
    with pytest.raises(ValueError):
        extract_pdf_text(corrupt_pdf)
    with pytest.raises(ValueError):
        render_pdf_pages(corrupt_pdf)


def test_non_pdf_extension_raises_value_error(tmp_path: Path) -> None:
    wrong_ext = tmp_path / "document.txt"
    wrong_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        extract_pdf_text(wrong_ext)
    with pytest.raises(ValueError, match="Unsupported file extension"):
        render_pdf_pages(wrong_ext)


@pytest.mark.parametrize("bad_dpi", [0, -100, True, False, 150.5, MAX_RENDER_DPI + 1])
def test_render_pdf_pages_invalid_dpi_raises(tmp_path: Path, bad_dpi: object) -> None:
    pdf_path = _create_text_pdf(tmp_path / "valid.pdf", ["Valid"])
    with pytest.raises(ValueError, match="DPI"):
        render_pdf_pages(pdf_path, dpi=bad_dpi)  # type: ignore[arg-type]


def test_pdf_blank_page_returns_none_text_and_white_image(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(tmp_path / "blank_page.pdf", [""], width=72, height=72)
    texts = extract_pdf_text(pdf_path)
    pages = render_pdf_pages(pdf_path, dpi=72)
    assert texts == [None]
    assert len(pages) == 1
    assert int(np.min(pages[0])) == 255
