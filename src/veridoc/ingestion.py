"""Input ingestion module for VeriDoc.

Owner: Member 1
Backlog: M1-01
"""

from __future__ import annotations

from pathlib import Path

from veridoc.schemas import IngestedDocument

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)
SUPPORTED_PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
SUPPORTED_EXTENSIONS: frozenset[str] = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS


def load_document(file_path: Path) -> IngestedDocument:
    """Load an image or PDF without modifying the source file.

    Args:
        file_path: Path to the input image or PDF file.

    Returns:
        IngestedDocument containing one or more IngestedPage entries.

    Raises:
        FileNotFoundError: If file_path does not exist.
        ValueError: If the file extension is unsupported or the file is unreadable.
    """
    raise NotImplementedError("M1-01: load_document is not implemented yet.")
