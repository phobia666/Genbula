"""Regex-based invoice/receipt information extraction.

Owner: Member 2
Backlog: M2-03, M2-04, M2-05, M2-08
"""

from __future__ import annotations

from typing import Any, Optional

from veridoc.schemas import OCRResult


def extract_fields(
    ocr_text: str,
    ocr_result: Optional[OCRResult] = None,
) -> dict[str, Any]:
    """Extract structured invoice/receipt fields from OCR output.

    Missing values must be returned as None (or [] for items). Never fabricate
    values.

    Args:
        ocr_text: Combined raw text from OCR.
        ocr_result: Optional OCRResult with bounding boxes and confidences.

    Returns:
        Dictionary matching ExtractedDocument field names.
    """
    raise NotImplementedError("M2-03/M2-04/M2-05: extract_fields is not implemented yet.")
