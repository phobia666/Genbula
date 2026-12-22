"""Shared Pydantic v2 schemas for VeriDoc.

CONTRACT FILE: Changes require approval from all three team members and a
corresponding update to SPEC.md (see AGENTS.md Section 3).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ExecutionMode(str, Enum):
    """Pipeline execution modes for fair baseline vs. improved comparison."""

    BASELINE = "baseline"
    IMPROVED = "improved"


class InputType(str, Enum):
    """Supported input document categories."""

    IMAGE = "image"
    PDF = "pdf"


class LineItem(BaseModel):
    """Single extracted line item from an invoice or receipt."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, description="Item description, trimmed.")
    quantity: Optional[float] = Field(
        default=None,
        ge=0,
        description="Item quantity, or null when missing.",
    )
    price: Optional[float] = Field(
        default=None,
        ge=0,
        description="Printed line item price, or null when missing.",
    )


class ExtractedDocument(BaseModel):
    """Primary structured invoice/receipt schema (ground-truth & prediction)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    merchant: Optional[str] = Field(
        default=None,
        description="Merchant or store name, or null when missing.",
    )
    invoice_number: Optional[str] = Field(
        default=None,
        description="Invoice or receipt identifier as printed, or null when missing.",
    )
    date: Optional[str] = Field(
        default=None,
        description="ISO-8601 date (YYYY-MM-DD) preferred, or trimmed raw string.",
    )
    items: list[LineItem] = Field(
        default_factory=list,
        description="Extracted line items; empty list when none found.",
    )
    subtotal: Optional[float] = Field(
        default=None,
        ge=0,
        description="Subtotal amount before tax, or null when missing.",
    )
    tax: Optional[float] = Field(
        default=None,
        ge=0,
        description="Tax amount, or null when missing.",
    )
    total: Optional[float] = Field(
        default=None,
        ge=0,
        description="Grand total amount, or null when missing.",
    )


class IngestedPage(BaseModel):
    """Single loaded image or rendered PDF page passed into preprocessing/OCR."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_number: int = Field(..., ge=1)
    image: Any = Field(..., exclude=True, description="NumPy BGR image array.")
    source_path: str
    embedded_text: Optional[str] = Field(
        default=None,
        description="Embedded text extracted from PDF page, if present.",
    )


class IngestedDocument(BaseModel):
    """Container returned by Member 1's input ingestion module."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_path: str
    input_type: InputType
    pages: list[IngestedPage] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OCRToken(BaseModel):
    """Single text region detected and recognized by the OCR engine."""

    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[list[float]] = Field(
        default_factory=list,
        description="Polygon coordinates [[x1, y1], [x2, y2], ...].",
    )


class OCRResult(BaseModel):
    """Normalized OCR output for one document page."""

    page_number: int = Field(..., ge=1)
    raw_text: str = ""
    tokens: list[OCRToken] = Field(default_factory=list)
    mean_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    engine_version: str = "paddleocr"


class ExtractionResult(BaseModel):
    """Output of Member 2's extraction and validation stages."""

    document: ExtractedDocument
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    raw_text: str = ""


class PipelineResult(BaseModel):
    """End-to-end result produced by VeriDocPipeline for a single run."""

    document_id: str
    source_filename: str
    mode: ExecutionMode
    input_type: InputType
    page_count: int = Field(..., ge=0)
    ocr_mean_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    extracted: ExtractedDocument
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    processing_time_ms: float = Field(..., ge=0.0)
    preprocessing_applied: list[str] = Field(default_factory=list)
    raw_text: str = ""


class FieldMetric(BaseModel):
    """Accuracy and missing-field statistics for a single schema field."""

    field_name: str
    correct: int = Field(..., ge=0)
    total: int = Field(..., ge=0)
    missing: int = Field(..., ge=0)
    accuracy: float = Field(..., ge=0.0, le=1.0)


class EvaluationReport(BaseModel):
    """Aggregated evaluation metrics for one execution mode."""

    mode: ExecutionMode
    total_documents: int = Field(..., ge=0)
    exact_match_count: int = Field(..., ge=0)
    exact_match_accuracy: float = Field(..., ge=0.0, le=1.0)
    missing_field_rate: float = Field(..., ge=0.0, le=1.0)
    field_metrics: dict[str, FieldMetric] = Field(default_factory=dict)
    per_document: list[dict[str, Any]] = Field(default_factory=list)


class ComparisonReport(BaseModel):
    """Side-by-side comparison of Baseline vs. Improved evaluation reports."""

    baseline: EvaluationReport
    improved: EvaluationReport
    exact_match_delta: float
    field_accuracy_deltas: dict[str, float] = Field(default_factory=dict)
    generated_at: str
