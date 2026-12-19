"""PDF text extraction and page rendering using PyMuPDF.

Owner: Member 1
Backlog: M1-02
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional


def extract_pdf_text(file_path: Path) -> list[Optional[str]]:
    """Extract embedded text per page from a PDF file.

    Args:
        file_path: Path to the input PDF.

    Returns:
        List of text strings per page (None where a page has no embedded text).
    """
    raise NotImplementedError("M1-02: extract_pdf_text is not implemented yet.")


def render_pdf_pages(file_path: Path, dpi: int = 300) -> list[Any]:
    """Render each PDF page to a NumPy BGR image array at the given DPI.

    Args:
        file_path: Path to the input PDF.
        dpi: Rendering resolution in dots per inch (default: 300).

    Returns:
        List of NumPy BGR image arrays, one per page.
    """
    raise NotImplementedError("M1-02: render_pdf_pages is not implemented yet.")
