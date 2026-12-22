"""Input ingestion module for VeriDoc.

Owner: Member 1
Backlog: M1-01
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from veridoc.pdf_handler import PDF_DEFAULT_DPI, extract_pdf_text, render_pdf_pages
from veridoc.schemas import IngestedDocument, IngestedPage, InputType

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)
SUPPORTED_PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
SUPPORTED_EXTENSIONS: frozenset[str] = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS


def _validate_input_path(file_path: Path) -> Path:
    """Validate that file_path refers to an existing, supported, non-empty file.

    Args:
        file_path: Input file path to validate.

    Returns:
        Validated Path object.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is invalid, not a file, has an unsupported
            extension, or is empty.
    """
    if file_path is None or not isinstance(file_path, (Path, str)):
        raise ValueError("Input file path must be a valid pathlib.Path or string.")

    raw_str = str(file_path).strip()
    if not raw_str:
        raise ValueError("Input file path cannot be empty.")

    path = file_path if isinstance(file_path, Path) else Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Input path is not a regular file: {path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported_list = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file extension '{path.suffix}' for '{path.name}'. "
            f"Supported extensions: {supported_list}."
        )

    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty (0 bytes): {path}")

    return path


def _load_image_file(path: Path) -> IngestedDocument:
    """Load a single supported raster image into an IngestedDocument.

    Reads bytes directly before calling cv2.imdecode so non-ASCII paths work
    reliably on Windows and POSIX without mutating the source file.

    Args:
        path: Validated path to an image file.

    Returns:
        IngestedDocument with a single IngestedPage containing a BGR array.

    Raises:
        ValueError: If the image bytes cannot be decoded or are invalid.
    """
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        logger.error("Failed to read image bytes from '%s': %s", path, exc)
        raise ValueError(f"Failed to read image file '{path}': {exc}") from exc

    if not raw_bytes:
        raise ValueError(f"Input file is empty (0 bytes): {path}")

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if image is None or image.size == 0:
        raise ValueError(f"Corrupted or unreadable image file: {path}")

    source_str = str(path)
    file_size = len(raw_bytes)
    extension = path.suffix.lower()

    logger.info(
        "Loaded image '%s' (shape=%s, dtype=%s).",
        path.name,
        image.shape,
        image.dtype,
    )

    page = IngestedPage(
        page_number=1,
        image=image,
        source_path=source_str,
        embedded_text=None,
    )
    return IngestedDocument(
        source_path=source_str,
        input_type=InputType.IMAGE,
        pages=[page],
        metadata={
            "extension": extension,
            "file_size_bytes": file_size,
            "page_count": 1,
            "image_shape": list(image.shape),
        },
    )


def _load_pdf_file(path: Path) -> IngestedDocument:
    """Load a PDF file by rendering pages and extracting embedded text separately.

    Embedded text is preserved on each IngestedPage for metadata/reference,
    while rendered BGR images are always returned so baseline OCR is never
    bypassed.

    Args:
        path: Validated path to a PDF file.

    Returns:
        IngestedDocument with one IngestedPage per PDF page in original order.

    Raises:
        ValueError: If text extraction and page rendering disagree on page count
            or if the PDF cannot be read or rendered.
    """
    embedded_texts = extract_pdf_text(path)
    rendered_pages = render_pdf_pages(path, dpi=PDF_DEFAULT_DPI)

    if len(embedded_texts) != len(rendered_pages):
        raise ValueError(
            f"PDF page count mismatch for '{path}': "
            f"{len(embedded_texts)} text entries vs {len(rendered_pages)} rendered images."
        )

    source_str = str(path)
    pages: list[IngestedPage] = []
    for index, (image, text) in enumerate(zip(rendered_pages, embedded_texts), start=1):
        pages.append(
            IngestedPage(
                page_number=index,
                image=image,
                source_path=source_str,
                embedded_text=text,
            )
        )

    logger.info(
        "Loaded PDF '%s' (%d page(s), dpi=%d).",
        path.name,
        len(pages),
        PDF_DEFAULT_DPI,
    )

    return IngestedDocument(
        source_path=source_str,
        input_type=InputType.PDF,
        pages=pages,
        metadata={
            "extension": path.suffix.lower(),
            "file_size_bytes": path.stat().st_size,
            "page_count": len(pages),
            "dpi": PDF_DEFAULT_DPI,
            "has_embedded_text": any(text is not None for text in embedded_texts),
        },
    )


def load_document(file_path: Path) -> IngestedDocument:
    """Load an image or PDF without modifying the source file.

    Does not apply any preprocessing. Baseline mode consumes the returned page
    images directly; improved mode passes them to preprocess_image().

    Args:
        file_path: Path to the input image or PDF file.

    Returns:
        IngestedDocument containing one or more IngestedPage entries.

    Raises:
        FileNotFoundError: If file_path does not exist.
        ValueError: If the file extension is unsupported or the file is unreadable.
    """
    path = _validate_input_path(file_path)
    extension = path.suffix.lower()

    if extension in SUPPORTED_PDF_EXTENSIONS:
        return _load_pdf_file(path)

    return _load_image_file(path)
