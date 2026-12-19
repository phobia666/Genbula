"""Unit tests for shared Pydantic schemas (Member 2 / INIT-04)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from veridoc.schemas import (
    ExecutionMode,
    ExtractedDocument,
    InputType,
    LineItem,
    OCRResult,
    PipelineResult,
)


def test_extracted_document_defaults_are_null_or_empty() -> None:
    doc = ExtractedDocument()
    assert doc.merchant is None
    assert doc.invoice_number is None
    assert doc.date is None
    assert doc.items == []
    assert doc.subtotal is None
    assert doc.tax is None
    assert doc.total is None


def test_extracted_document_valid_payload(
    sample_extracted_document: ExtractedDocument,
) -> None:
    assert sample_extracted_document.merchant == "FreshMart Grocery"
    assert len(sample_extracted_document.items) == 2
    assert sample_extracted_document.total == 215.25


def test_line_item_rejects_negative_values() -> None:
    with pytest.raises(ValidationError):
        LineItem(name="Coffee", quantity=-1.0, price=50.0)
    with pytest.raises(ValidationError):
        LineItem(name="Coffee", quantity=1.0, price=-10.0)


def test_pipeline_result_serializes_cleanly(
    sample_extracted_document: ExtractedDocument,
) -> None:
    result = PipelineResult(
        document_id="sample_001",
        source_filename="sample_001.png",
        mode=ExecutionMode.BASELINE,
        input_type=InputType.IMAGE,
        page_count=1,
        ocr_mean_confidence=0.92,
        extracted=sample_extracted_document,
        missing_fields=[],
        warnings=[],
        processing_time_ms=123.4,
        preprocessing_applied=[],
    )
    payload = result.model_dump(mode="json")
    assert payload["mode"] == "baseline"
    assert payload["extracted"]["invoice_number"] == "INV-2026-0042"


def test_ocr_result_defaults() -> None:
    ocr = OCRResult(page_number=1)
    assert ocr.raw_text == ""
    assert ocr.tokens == []
    assert ocr.mean_confidence == 0.0
