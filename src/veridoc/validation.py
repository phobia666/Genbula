"""Pydantic validation, missing-field detection, and consistency checks.

Owner: Member 2
Backlog: M2-06
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import ValidationError

from veridoc.schemas import ExtractedDocument, ExtractionResult, LineItem

logger = logging.getLogger(__name__)

ARITHMETIC_TOLERANCE = 0.05
TOP_LEVEL_FIELDS: tuple[str, ...] = (
    "merchant",
    "invoice_number",
    "date",
    "items",
    "subtotal",
    "tax",
    "total",
)


def _find_missing_fields(document: ExtractedDocument) -> list[str]:
    """Return top-level schema field names whose values are None or empty."""
    missing: list[str] = []
    for field_name in TOP_LEVEL_FIELDS:
        value = getattr(document, field_name)
        if field_name == "items":
            if not value:
                missing.append(field_name)
        elif value is None:
            missing.append(field_name)
    return missing


def _validate_items_safely(
    raw_items: Any,
    warnings: list[str],
) -> list[LineItem]:
    """Validate line items individually, skipping only invalid entries."""
    if raw_items is None:
        return []
    if not isinstance(raw_items, list):
        warnings.append(
            f"Invalid type for 'items': expected list, got {type(raw_items).__name__}."
        )
        return []

    valid_items: list[LineItem] = []
    for idx, entry in enumerate(raw_items):
        try:
            valid_items.append(LineItem.model_validate(entry))
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            warnings.append(f"Dropped invalid line item at index {idx}: {first_msg}")
    return valid_items


def _sanitize_document(
    raw_data: dict[str, Any],
    warnings: list[str],
) -> ExtractedDocument:
    """Validate raw dict into ExtractedDocument, dropping only invalid fields."""
    try:
        return ExtractedDocument.model_validate(raw_data)
    except ValidationError as exc:
        logger.warning(
            "ValidationError on extracted document (%d error(s)); falling back to per-field validation.",
            len(exc.errors()),
        )

    sanitized: dict[str, Any] = {}
    for field_name in TOP_LEVEL_FIELDS:
        if field_name == "items":
            sanitized["items"] = _validate_items_safely(raw_data.get("items"), warnings)
            continue

        value = raw_data.get(field_name)
        if value is None:
            sanitized[field_name] = None
            continue

        try:
            validated = ExtractedDocument.model_validate({field_name: value})
            sanitized[field_name] = getattr(validated, field_name)
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            warnings.append(f"Invalid value for '{field_name}' ({value!r}): {first_msg}")
            sanitized[field_name] = None

    return ExtractedDocument(**sanitized)


def _check_arithmetic_consistency(
    document: ExtractedDocument,
    warnings: list[str],
) -> None:
    """Warn if subtotal + tax deviates from total beyond ARITHMETIC_TOLERANCE."""
    if document.subtotal is None or document.tax is None or document.total is None:
        return

    expected_total = document.subtotal + document.tax
    diff = abs(expected_total - document.total)
    if diff > ARITHMETIC_TOLERANCE:
        warnings.append(
            f"Arithmetic mismatch: subtotal ({document.subtotal:.2f}) + "
            f"tax ({document.tax:.2f}) = {expected_total:.2f}, "
            f"but total is {document.total:.2f} (diff={diff:.2f})."
        )


def validate_extracted_data(
    raw_data: dict[str, Any],
    raw_text: str = "",
) -> ExtractionResult:
    """Validate raw extracted fields against ExtractedDocument.

    Never overwrites valid extracted values or fabricates missing fields.

    Args:
        raw_data: Dictionary returned by extraction.extract_fields().
        raw_text: Original OCR text kept for traceability.

    Returns:
        ExtractionResult containing validated document, missing fields, and warnings.
    """
    warnings: list[str] = []
    if not isinstance(raw_data, dict):
        warnings.append(
            f"Invalid raw_data type: expected dict, got {type(raw_data).__name__}."
        )
        raw_data = {}

    document = _sanitize_document(raw_data, warnings)
    _check_arithmetic_consistency(document, warnings)
    missing_fields = _find_missing_fields(document)

    return ExtractionResult(
        document=document,
        missing_fields=missing_fields,
        warnings=warnings,
        raw_text=raw_text,
    )
