"""Unit tests for shared Pydantic schemas (Member 2 / M2-01)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from veridoc.schemas import (
    ComparisonReport,
    EvaluationReport,
    ExecutionMode,
    ExtractedDocument,
    ExtractionResult,
    FieldMetric,
    InputType,
    LineItem,
    OCRResult,
    OCRToken,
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


def test_extracted_document_trims_strings_and_allows_zero_amounts() -> None:
    doc = ExtractedDocument(
        merchant="  FreshMart Grocery  ",
        invoice_number="  INV-1  ",
        date="  2026-12-10  ",
        subtotal=0.0,
        tax=0.0,
        total=0.0,
    )
    assert doc.merchant == "FreshMart Grocery"
    assert doc.invoice_number == "INV-1"
    assert doc.date == "2026-12-10"
    assert doc.total == 0.0


@pytest.mark.parametrize("field_name", ["subtotal", "tax", "total"])
def test_extracted_document_rejects_negative_amounts(field_name: str) -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(**{field_name: -0.01})


def test_line_item_trims_name_and_rejects_blank_name() -> None:
    item = LineItem(name="  Sourdough Bread  ", quantity=None, price=None)
    assert item.name == "Sourdough Bread"
    assert item.quantity is None
    assert item.price is None

    with pytest.raises(ValidationError):
        LineItem(name="   ", quantity=1.0, price=10.0)


def test_line_item_rejects_negative_values() -> None:
    with pytest.raises(ValidationError):
        LineItem(name="Coffee", quantity=-1.0, price=50.0)
    with pytest.raises(ValidationError):
        LineItem(name="Coffee", quantity=1.0, price=-10.0)


def test_ocr_token_confidence_bounds() -> None:
    token = OCRToken(text="TOTAL", confidence=0.95)
    assert token.bbox == []
    with pytest.raises(ValidationError):
        OCRToken(text="BAD", confidence=1.2)
    with pytest.raises(ValidationError):
        OCRToken(text="BAD", confidence=-0.1)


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


def test_pipeline_result_rejects_negative_timing(
    sample_extracted_document: ExtractedDocument,
) -> None:
    with pytest.raises(ValidationError):
        PipelineResult(
            document_id="sample_001",
            source_filename="sample_001.png",
            mode=ExecutionMode.BASELINE,
            input_type=InputType.IMAGE,
            page_count=1,
            extracted=sample_extracted_document,
            processing_time_ms=-1.0,
        )


def test_ocr_result_defaults() -> None:
    ocr = OCRResult(page_number=1)
    assert ocr.raw_text == ""
    assert ocr.tokens == []
    assert ocr.mean_confidence == 0.0

    with pytest.raises(ValidationError):
        OCRResult(page_number=0)
    with pytest.raises(ValidationError):
        OCRResult(page_number=1, mean_confidence=1.5)


def test_extraction_and_evaluation_models_validate(
    sample_extracted_document: ExtractedDocument,
) -> None:
    extraction = ExtractionResult(document=sample_extracted_document)
    assert extraction.missing_fields == []
    assert extraction.warnings == []

    metric = FieldMetric(
        field_name="total",
        correct=1,
        total=1,
        missing=0,
        accuracy=1.0,
    )
    baseline = EvaluationReport(
        mode=ExecutionMode.BASELINE,
        total_documents=1,
        exact_match_count=1,
        exact_match_accuracy=1.0,
        missing_field_rate=0.0,
        field_metrics={"total": metric},
    )
    comparison = ComparisonReport(
        baseline=baseline,
        improved=baseline.model_copy(update={"mode": ExecutionMode.IMPROVED}),
        exact_match_delta=0.0,
        field_accuracy_deltas={"total": 0.0},
        generated_at="2026-12-21T00:00:00Z",
    )
    assert comparison.improved.mode == ExecutionMode.IMPROVED
