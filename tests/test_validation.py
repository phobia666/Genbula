"""Unit tests for Pydantic validation layer (Member 2 / M2-06, M2-07)."""

from __future__ import annotations

from veridoc.schemas import ExtractionResult
from veridoc.validation import validate_extracted_data


def test_valid_complete_document_has_no_missing_or_warnings() -> None:
    raw = {
        "merchant": "FreshMart Grocery",
        "invoice_number": "INV-2026-0042",
        "date": "2026-12-10",
        "items": [
            {"name": "Whole Milk 1L", "quantity": 2.0, "price": 120.0},
            {"name": "Sourdough Bread", "quantity": 1.0, "price": 85.0},
        ],
        "subtotal": 205.0,
        "tax": 10.25,
        "total": 215.25,
    }
    result = validate_extracted_data(raw, raw_text="sample ocr")

    assert isinstance(result, ExtractionResult)
    assert result.document.total == 215.25
    assert result.missing_fields == []
    assert result.warnings == []
    assert result.raw_text == "sample ocr"


def test_arithmetic_tolerance_passes_within_0_05_and_warns_above() -> None:
    within = validate_extracted_data(
        {"subtotal": 100.0, "tax": 5.0, "total": 105.04}
    )
    assert within.warnings == []
    assert within.document.total == 105.04

    mismatch = validate_extracted_data(
        {"subtotal": 100.0, "tax": 5.0, "total": 110.0}
    )
    assert len(mismatch.warnings) == 1
    assert "Arithmetic mismatch" in mismatch.warnings[0]
    # Never overwrite extracted values.
    assert mismatch.document.subtotal == 100.0
    assert mismatch.document.tax == 5.0
    assert mismatch.document.total == 110.0


def test_partial_and_empty_data_list_missing_fields() -> None:
    empty = validate_extracted_data({})
    assert empty.missing_fields == [
        "merchant",
        "invoice_number",
        "date",
        "items",
        "subtotal",
        "tax",
        "total",
    ]
    assert empty.warnings == []

    partial = validate_extracted_data({"merchant": "Daily Bakery", "total": 105.0})
    assert partial.document.merchant == "Daily Bakery"
    assert partial.document.total == 105.0
    assert partial.missing_fields == [
        "invoice_number",
        "date",
        "items",
        "subtotal",
        "tax",
    ]
    assert partial.warnings == []


def test_invalid_types_and_bad_items_are_handled_safely() -> None:
    raw = {
        "merchant": "Corner Shop",
        "total": -50.0,
        "subtotal": "not-a-number",
        "items": [
            {"name": "Valid Tea", "quantity": 1.0, "price": 20.0},
            {"name": "   ", "quantity": 1.0, "price": 10.0},
            {"name": "Bad Price", "quantity": 1.0, "price": -5.0},
        ],
    }
    result = validate_extracted_data(raw)

    assert result.document.merchant == "Corner Shop"
    assert result.document.total is None
    assert result.document.subtotal is None
    assert len(result.document.items) == 1
    assert result.document.items[0].name == "Valid Tea"
    assert len(result.warnings) == 4
    assert "total" in result.missing_fields
    assert "subtotal" in result.missing_fields


def test_non_dict_raw_data_returns_safe_empty_result() -> None:
    result = validate_extracted_data("invalid")  # type: ignore[arg-type]

    assert result.document.merchant is None
    assert result.document.items == []
    assert len(result.missing_fields) == 7
    assert len(result.warnings) == 1


def test_non_list_items_and_incomplete_totals_do_not_crash_or_false_warn() -> None:
    result = validate_extracted_data(
        {"merchant": "Bookshop", "items": "invalid-items", "subtotal": 50.0, "total": 55.0}
    )

    assert result.document.merchant == "Bookshop"
    assert result.document.items == []
    assert "items" in result.missing_fields
    assert "tax" in result.missing_fields
    assert len(result.warnings) == 1
    assert "expected list" in result.warnings[0]
