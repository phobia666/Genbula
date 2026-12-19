"""Shared module interfaces and protocols for VeriDoc.

CONTRACT FILE: Changes require approval from all three team members and a
corresponding update to SPEC.md (see AGENTS.md Section 3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol

from veridoc.schemas import (
    ComparisonReport,
    EvaluationReport,
    ExecutionMode,
    ExtractedDocument,
    ExtractionResult,
    IngestedDocument,
    OCRResult,
    PipelineResult,
)


class DocumentLoader(Protocol):
    """Member 1 interface for loading image or PDF inputs without mutation."""

    def load_document(self, file_path: Path) -> IngestedDocument:
        """Load an image or PDF from disk into an IngestedDocument."""
        ...


class ImagePreprocessor(Protocol):
    """Member 1 interface for deterministic OpenCV image preprocessing."""

    def preprocess_image(
        self,
        image: Any,
        config: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, list[str]]:
        """Return (processed_image, preprocessing_steps_applied)."""
        ...


class OCREngineProtocol(Protocol):
    """Member 2 interface for OCR engines (PaddleOCR in production)."""

    def run(self, image: Any, page_number: int = 1) -> OCRResult:
        """Run OCR on a single image array and return normalized OCRResult."""
        ...


class FieldExtractor(Protocol):
    """Member 2 interface for Regex/layout field extraction."""

    def extract_fields(
        self,
        ocr_text: str,
        ocr_result: Optional[OCRResult] = None,
    ) -> dict[str, Any]:
        """Extract raw field values from OCR text without fabricating data."""
        ...


class SchemaValidator(Protocol):
    """Member 2 interface for Pydantic validation and consistency checks."""

    def validate_extracted_data(
        self,
        raw_data: dict[str, Any],
        raw_text: str = "",
    ) -> ExtractionResult:
        """Validate raw dict into ExtractedDocument and collect warnings."""
        ...


class PipelineProtocol(Protocol):
    """Member 3 interface for orchestrating baseline and improved modes."""

    def run(
        self,
        file_path: Path,
        mode: ExecutionMode = ExecutionMode.BASELINE,
    ) -> PipelineResult:
        """Execute VeriDoc on a single file in the requested mode."""
        ...


class EvaluatorProtocol(Protocol):
    """Member 3 interface for scoring predictions and comparing modes."""

    def evaluate_mode(
        self,
        predictions: dict[str, ExtractedDocument],
        ground_truth: dict[str, ExtractedDocument],
        mode: ExecutionMode,
    ) -> EvaluationReport:
        """Compute field-level, exact-match, and missing-field metrics."""
        ...

    def compare_modes(
        self,
        baseline: EvaluationReport,
        improved: EvaluationReport,
    ) -> ComparisonReport:
        """Compute accuracy deltas between baseline and improved reports."""
        ...
