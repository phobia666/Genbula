"""PDF text extraction and page rendering using PyMuPDF.

Owner: Member 1
Backlog: M1-02
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pymupdf

logger = logging.getLogger(__name__)

PDF_EXTENSION = ".pdf"
PDF_DEFAULT_DPI = 300
PDF_BASE_DPI = 72.0
MAX_RENDER_DPI = 1200


def _validate_pdf_path(file_path: Path) -> Path:
    """Validate that file_path points to an existing, non-empty PDF file.

    Args:
        file_path: Candidate path to a PDF file.

    Returns:
        Validated Path object.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is invalid, not a file, not a PDF, or empty.
    """
    if file_path is None or not isinstance(file_path, (Path, str)):
        raise ValueError("PDF file path must be a valid pathlib.Path or string.")

    raw_str = str(file_path).strip()
    if not raw_str:
        raise ValueError("PDF file path cannot be empty.")

    path = file_path if isinstance(file_path, Path) else Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if not path.is_file():
        raise ValueError(f"PDF path is not a regular file: {path}")

    if path.suffix.lower() != PDF_EXTENSION:
        raise ValueError(
            f"Unsupported file extension '{path.suffix}' for PDF handler. Expected '.pdf'."
        )

    if path.stat().st_size == 0:
        raise ValueError(f"PDF file is empty (0 bytes): {path}")

    return path


def _validate_dpi(dpi: int) -> int:
    """Validate that rendering DPI is a positive integer within safe bounds.

    Args:
        dpi: Requested rendering resolution in dots per inch.

    Returns:
        Validated integer DPI value.

    Raises:
        ValueError: If dpi is not an integer, is a bool, or is out of bounds.
    """
    if isinstance(dpi, bool) or not isinstance(dpi, int):
        raise ValueError(f"DPI must be an integer, got {type(dpi).__name__}.")

    if dpi < 1 or dpi > MAX_RENDER_DPI:
        raise ValueError(
            f"DPI must be between 1 and {MAX_RENDER_DPI}, got {dpi}."
        )

    return dpi


def _open_pdf(path: Path) -> pymupdf.Document:
    """Open a PDF document safely and reject encrypted or empty PDFs.

    Args:
        path: Validated path to a PDF file.

    Returns:
        Opened PyMuPDF Document. Caller is responsible for closing it.

    Raises:
        ValueError: If the PDF is corrupted, password-protected, or has no pages.
    """
    try:
        doc = pymupdf.open(str(path))
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        logger.error("Failed to open PDF '%s': %s", path, exc)
        raise ValueError(f"Corrupted or unreadable PDF '{path}': {exc}") from exc

    if not doc.is_pdf:
        doc.close()
        raise ValueError(f"File is not a valid PDF document: {path}")

    if doc.needs_pass:
        doc.close()
        raise ValueError(f"PDF file is password-protected and cannot be read: {path}")

    if doc.page_count == 0:
        doc.close()
        raise ValueError(f"PDF file contains no pages: {path}")

    return doc


def extract_pdf_text(file_path: Path) -> list[Optional[str]]:
    """Extract embedded text per page from a PDF file.

    Does not perform OCR. Pages without extractable embedded text return None
    so downstream stages can rely on rendered page images and OCR instead.

    Args:
        file_path: Path to the input PDF.

    Returns:
        List of text strings per page in original page order (None where a page
        has no extractable embedded text).

    Raises:
        FileNotFoundError: If file_path does not exist.
        ValueError: If the PDF is invalid, corrupted, encrypted, or empty.
    """
    path = _validate_pdf_path(file_path)
    doc = _open_pdf(path)
    texts: list[Optional[str]] = []

    try:
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            raw_text = page.get_text("text")
            cleaned = raw_text.strip() if raw_text else ""
            texts.append(cleaned if cleaned else None)
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        logger.error("Failed to extract text from PDF '%s': %s", path, exc)
        raise ValueError(f"Failed to extract text from PDF '{path}': {exc}") from exc
    finally:
        doc.close()

    embedded_count = sum(1 for item in texts if item is not None)
    logger.info(
        "Extracted embedded text from %d/%d page(s) in '%s'.",
        embedded_count,
        len(texts),
        path.name,
    )
    return texts


def render_pdf_pages(file_path: Path, dpi: int = PDF_DEFAULT_DPI) -> list[Any]:
    """Render each PDF page to a NumPy BGR image array at the given DPI.

    Args:
        file_path: Path to the input PDF.
        dpi: Rendering resolution in dots per inch (default: 300).

    Returns:
        List of contiguous uint8 NumPy BGR image arrays in original page order.

    Raises:
        FileNotFoundError: If file_path does not exist.
        ValueError: If the PDF is invalid/corrupted/empty, DPI is invalid, or
            rendering fails.
    """
    validated_dpi = _validate_dpi(dpi)
    path = _validate_pdf_path(file_path)
    doc = _open_pdf(path)
    images: list[np.ndarray] = []

    zoom = validated_dpi / PDF_BASE_DPI
    matrix = pymupdf.Matrix(zoom, zoom)

    try:
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            pixmap = page.get_pixmap(
                matrix=matrix,
                colorspace=pymupdf.csRGB,
                alpha=False,
            )
            if pixmap.width == 0 or pixmap.height == 0 or not pixmap.samples:
                raise ValueError(
                    f"Rendered page {page_index + 1} is empty for PDF '{path}'."
                )

            rgb_image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height,
                pixmap.width,
                pixmap.n,
            )
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            images.append(bgr_image)
    except ValueError:
        raise
    except (pymupdf.FileDataError, RuntimeError, MemoryError) as exc:
        logger.error("Failed to render PDF '%s' at %d DPI: %s", path, validated_dpi, exc)
        raise ValueError(
            f"Failed to render PDF '{path}' at {validated_dpi} DPI: {exc}"
        ) from exc
    finally:
        doc.close()

    logger.info(
        "Rendered %d page(s) from '%s' at %d DPI.",
        len(images),
        path.name,
        validated_dpi,
    )
    return images
