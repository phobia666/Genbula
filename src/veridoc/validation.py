"""Pydantic validation, missing-field detection, and consistency checks.

Owner: Member 2
Backlog: M2-06
"""

from __future__ import annotations

from typing import Any

from veridoc.schemas import ExtractionResult


def validate_extracted_data(
    raw_data: dict[str, Any],
    raw_text: str = "",
) -> ExtractionResult:
    """Validate raw extracted fields against ExtractedDocument.

    Args:
        raw_data: Dictionary returned by extraction.extract_fields().
        raw_text: Original OCR text kept for traceability.

    Returns:
        ExtractionResult containing validated document, missing fields, and warnings.
    """
    raise NotImplementedError("M2-06: validate_extracted_data is not implemented yet.")
