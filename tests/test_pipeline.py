"""Unit tests for pipeline orchestrator using mocks (Member 3 / M3-03, M3-07)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pytest

from veridoc.pipeline import VeriDocPipeline
from veridoc.schemas import (
    ExecutionMode,
    ExtractedDocument,
    ExtractionResult,
    IngestedDocument,
    IngestedPage,
    InputType,
    OCRResult,
    OCRToken,
)


class FakeLoader:
    """Fake Member 1 DocumentLoader returning preconfigured IngestedDocument."""

    def __init__(self, doc: Optional[IngestedDocument] = None, exc: Optional[Exception] = None):
        self.doc = doc
        self.exc = exc
        self.calls: list[Path] = []

    def load_document(self, file_path: Path) -> IngestedDocument:
        self.calls.append(file_path)
        if self.exc is not None:
            raise self.exc
        assert self.doc is not None
        return self.doc


class FakePreprocessor:
    """Fake Member 1 ImagePreprocessor recording calls and tagging the image."""

    def __init__(self, steps: Optional[list[str]] = None) -> None:
        self.steps = steps if steps is not None else ["grayscale", "denoise", "threshold"]
        self.calls: list[tuple[Any, Optional[dict[str, Any]]]] = []

    def preprocess_image(
        self,
        image: Any,
        config: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, list[str]]:
        self.calls.append((image, config))
        return {"source": image, "preprocessed": True}, list(self.steps)


class FakeOCREngine:
    """Fake Member 2 OCREngine returning deterministic OCRResult per image."""

    def __init__(self, by_page: Optional[dict[int, OCRResult]] = None) -> None:
        self.by_page = by_page or {}
        self.calls: list[tuple[int, Any, int]] = []

    def run(self, image: Any, page_number: int = 1) -> OCRResult:
        # Record id(self) to prove both modes reuse the exact same OCR instance.
        self.calls.append((id(self), image, page_number))
        if page_number in self.by_page:
            return self.by_page[page_number]
        if isinstance(image, dict) and image.get("preprocessed"):
            return OCRResult(
                page_number=page_number,
                raw_text="FreshMart\nTotal 25.00",
                tokens=[
                    OCRToken(text="FreshMart", confidence=0.98),
                    OCRToken(text="Total 25.00", confidence=0.94),
                ],
                mean_confidence=0.96,
            )
        return OCRResult(
            page_number=page_number,
            raw_text="FrshMrt\nTotal 25.00",
            tokens=[
                OCRToken(text="FrshMrt", confidence=0.70),
                OCRToken(text="Total 25.00", confidence=0.80),
            ],
            mean_confidence=0.75,
        )


class FakeExtractor:
    """Fake Member 2 FieldExtractor recording inputs."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Optional[OCRResult]]] = []

    def extract_fields(
        self,
        ocr_text: str,
        ocr_result: Optional[OCRResult] = None,
    ) -> dict[str, Any]:
        self.calls.append((ocr_text, ocr_result))
        merchant = "FreshMart" if "FreshMart" in ocr_text else None
        total = 25.0 if "25.00" in ocr_text else None
        return {
            "merchant": merchant,
            "invoice_number": None,
            "date": None,
            "items": [],
            "subtotal": None,
            "tax": None,
            "total": total,
        }


class FakeValidator:
    """Fake Member 2 SchemaValidator returning valid ExtractionResult."""

    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, Any], str]] = []

    def validate_extracted_data(
        self,
        raw_data: dict[str, Any],
        raw_text: str = "",
    ) -> ExtractionResult:
        self.calls.append((raw_data, raw_text))
        doc = ExtractedDocument(**raw_data)
        missing = [
            name
            for name in ("merchant", "invoice_number", "date", "subtotal", "tax", "total")
            if getattr(doc, name) is None
        ]
        if not doc.items:
            missing.append("items")
        return ExtractionResult(document=doc, missing_fields=missing, warnings=[], raw_text=raw_text)


def _image_doc(source: str = "sample.png") -> IngestedDocument:
    return IngestedDocument(
        source_path=source,
        input_type=InputType.IMAGE,
        pages=[IngestedPage(page_number=1, image="raw_image_bytes", source_path=source)],
    )


def test_baseline_skips_preprocessing_and_returns_pipeline_result() -> None:
    loader = FakeLoader(_image_doc("invoice_01.png"))
    preprocessor = FakePreprocessor()
    ocr = FakeOCREngine()
    extractor = FakeExtractor()
    validator = FakeValidator()

    pipeline = VeriDocPipeline(loader, preprocessor, ocr, extractor, validator)
    result = pipeline.run(Path("invoice_01.png"), mode=ExecutionMode.BASELINE)

    assert preprocessor.calls == []
    assert result.document_id == "invoice_01"
    assert result.source_filename == "invoice_01.png"
    assert result.mode == ExecutionMode.BASELINE
    assert result.input_type == InputType.IMAGE
    assert result.page_count == 1
    assert result.ocr_mean_confidence == 0.75
    assert result.preprocessing_applied == []
    assert result.extracted.merchant is None
    assert result.extracted.total == 25.0
    assert result.processing_time_ms >= 0.0
    assert len(ocr.calls) == 1
    assert ocr.calls[0][1] == "raw_image_bytes"


def test_improved_and_baseline_reuse_same_ocr_engine_and_differ_only_by_preprocessing() -> None:
    loader = FakeLoader(_image_doc("receipt.png"))
    preprocessor = FakePreprocessor(steps=["grayscale", "clahe", "deskew"])
    ocr = FakeOCREngine()
    extractor = FakeExtractor()
    validator = FakeValidator()
    config = {"deskew": True, "clahe": True}

    pipeline = VeriDocPipeline(
        loader,
        preprocessor,
        ocr,
        extractor,
        validator,
        preprocessing_config=config,
    )

    baseline = pipeline.run(Path("receipt.png"), mode=ExecutionMode.BASELINE)
    improved = pipeline.run(Path("receipt.png"), mode=ExecutionMode.IMPROVED)

    # Exact same OCR engine instance reused across both runs.
    assert len(ocr.calls) == 2
    assert ocr.calls[0][0] == id(ocr)
    assert ocr.calls[1][0] == id(ocr)

    # Only improved mode called preprocessing with configured dict.
    assert len(preprocessor.calls) == 1
    assert preprocessor.calls[0] == ("raw_image_bytes", config)
    assert baseline.preprocessing_applied == []
    assert improved.preprocessing_applied == ["grayscale", "clahe", "deskew"]

    # OCR received raw image for baseline and preprocessed image for improved.
    assert ocr.calls[0][1] == "raw_image_bytes"
    assert ocr.calls[1][1] == {"source": "raw_image_bytes", "preprocessed": True}

    # Same extraction & validation collaborators executed identically once per mode.
    assert len(extractor.calls) == 2
    assert len(validator.calls) == 2
    assert improved.extracted.merchant == "FreshMart"
    assert baseline.ocr_mean_confidence == 0.75
    assert improved.ocr_mean_confidence == 0.96
    assert isinstance(baseline.processing_time_ms, float) and baseline.processing_time_ms >= 0.0
    assert isinstance(improved.processing_time_ms, float) and improved.processing_time_ms >= 0.0


def test_processing_time_measured_identically_across_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Return deterministic monotonic timestamps (10.000 -> 10.050 and 20.000 -> 20.080).
    ticks = iter([10.0, 10.05, 20.0, 20.08])
    monkeypatch.setattr("veridoc.pipeline.time.perf_counter", lambda: next(ticks))

    pipeline = VeriDocPipeline(
        FakeLoader(_image_doc()),
        FakePreprocessor(),
        FakeOCREngine(),
        FakeExtractor(),
        FakeValidator(),
    )

    baseline = pipeline.run(Path("sample.png"), mode=ExecutionMode.BASELINE)
    improved = pipeline.run(Path("sample.png"), mode=ExecutionMode.IMPROVED)

    assert baseline.processing_time_ms == 50.0
    assert improved.processing_time_ms == 80.0


def test_pdf_multipage_runs_ocr_in_both_modes_even_with_embedded_text() -> None:
    pdf_doc = IngestedDocument(
        source_path="multi.pdf",
        input_type=InputType.PDF,
        pages=[
            IngestedPage(
                page_number=1,
                image="page_1_img",
                source_path="multi.pdf",
                embedded_text="Embedded header text",
            ),
            IngestedPage(
                page_number=2,
                image="page_2_img",
                source_path="multi.pdf",
                embedded_text="Embedded totals text",
            ),
        ],
    )
    ocr = FakeOCREngine(
        by_page={
            1: OCRResult(
                page_number=1,
                raw_text="FreshMart",
                tokens=[OCRToken(text="FreshMart", confidence=0.80)],
                mean_confidence=0.80,
            ),
            2: OCRResult(
                page_number=2,
                raw_text="Total 25.00",
                tokens=[
                    OCRToken(text="Total", confidence=1.00),
                    OCRToken(text="25.00", confidence=0.90),
                ],
                mean_confidence=0.95,
            ),
        }
    )
    preprocessor = FakePreprocessor(steps=["grayscale", "denoise"])
    extractor = FakeExtractor()
    validator = FakeValidator()
    pipeline = VeriDocPipeline(FakeLoader(pdf_doc), preprocessor, ocr, extractor, validator)

    baseline = pipeline.run(Path("multi.pdf"), mode=ExecutionMode.BASELINE)
    improved = pipeline.run(Path("multi.pdf"), mode=ExecutionMode.IMPROVED)

    # Both pages OCR'd in both modes despite embedded_text being present.
    assert len(ocr.calls) == 4
    assert [c[2] for c in ocr.calls] == [1, 2, 1, 2]
    assert baseline.input_type == InputType.PDF
    assert baseline.page_count == 2
    assert improved.page_count == 2
    # Preprocessing steps deduplicated while preserving order across pages.
    assert improved.preprocessing_applied == ["grayscale", "denoise"]
    # Token-weighted mean confidence: (0.80 + 1.00 + 0.90) / 3 = 0.9
    assert baseline.ocr_mean_confidence == 0.9
    assert improved.ocr_mean_confidence == 0.9
    assert extractor.calls[0][0] == "FreshMart\nTotal 25.00"


def test_empty_ocr_output_completes_without_error() -> None:
    empty_ocr = FakeOCREngine(
        by_page={1: OCRResult(page_number=1, raw_text="", tokens=[], mean_confidence=0.0)}
    )
    pipeline = VeriDocPipeline(
        FakeLoader(_image_doc("blank.png")),
        FakePreprocessor(),
        empty_ocr,
        FakeExtractor(),
        FakeValidator(),
    )

    result = pipeline.run(Path("blank.png"), mode=ExecutionMode.BASELINE)

    assert result.ocr_mean_confidence == 0.0
    assert result.extracted == ExtractedDocument()
    assert len(result.missing_fields) == 7


def test_empty_pages_and_missing_page_image_raise_value_error() -> None:
    no_pages = IngestedDocument(source_path="empty.pdf", input_type=InputType.PDF, pages=[])
    p_empty = VeriDocPipeline(
        FakeLoader(no_pages), FakePreprocessor(), FakeOCREngine(), FakeExtractor(), FakeValidator()
    )
    with pytest.raises(ValueError, match="No pages were loaded"):
        p_empty.run(Path("empty.pdf"))

    no_img = IngestedDocument(
        source_path="broken.pdf",
        input_type=InputType.PDF,
        pages=[IngestedPage(page_number=1, image=None, source_path="broken.pdf")],
    )
    p_no_img = VeriDocPipeline(
        FakeLoader(no_img), FakePreprocessor(), FakeOCREngine(), FakeExtractor(), FakeValidator()
    )
    with pytest.raises(ValueError, match="no rendered image array"):
        p_no_img.run(Path("broken.pdf"))


def test_loader_errors_propagate_unmodified() -> None:
    p_missing = VeriDocPipeline(
        FakeLoader(exc=FileNotFoundError("not found")),
        FakePreprocessor(),
        FakeOCREngine(),
        FakeExtractor(),
        FakeValidator(),
    )
    with pytest.raises(FileNotFoundError, match="not found"):
        p_missing.run(Path("missing.png"))

    p_bad = VeriDocPipeline(
        FakeLoader(exc=ValueError("unsupported")),
        FakePreprocessor(),
        FakeOCREngine(),
        FakeExtractor(),
        FakeValidator(),
    )
    with pytest.raises(ValueError, match="unsupported"):
        p_bad.run(Path("bad.xyz"))


def test_default_pipeline_wires_real_ingestion() -> None:
    pipeline = VeriDocPipeline()

    with pytest.raises(FileNotFoundError, match="sample.png"):
        pipeline.run(Path("sample.png"), mode=ExecutionMode.BASELINE)


def test_invalid_mode_raises_value_error() -> None:
    pipeline = VeriDocPipeline(
        FakeLoader(_image_doc()),
        FakePreprocessor(),
        FakeOCREngine(),
        FakeExtractor(),
        FakeValidator(),
    )
    with pytest.raises(ValueError):
        pipeline.run(Path("sample.png"), mode="invalid")  # type: ignore[arg-type]


def test_partial_extraction_and_arithmetic_warning_preserved() -> None:
    class WarningValidator:
        def validate_extracted_data(
            self,
            raw_data: dict[str, Any],
            raw_text: str = "",
        ) -> ExtractionResult:
            doc = ExtractedDocument(
                merchant="Brew Corner",
                invoice_number=None,
                date="2026-10-09",
                items=[],
                subtotal=18.50,
                tax=1.48,
                total=19.00,
            )
            return ExtractionResult(
                document=doc,
                missing_fields=["invoice_number", "items"],
                warnings=["Arithmetic mismatch: subtotal + tax (19.98) != total (19.00)."],
                raw_text=raw_text,
            )

    pipeline = VeriDocPipeline(
        FakeLoader(_image_doc("brew.png")),
        FakePreprocessor(),
        FakeOCREngine(),
        FakeExtractor(),
        WarningValidator(),
    )

    result = pipeline.run(Path("brew.png"), mode=ExecutionMode.BASELINE)

    assert result.extracted.subtotal == 18.50
    assert result.extracted.tax == 1.48
    assert result.extracted.total == 19.00
    assert result.missing_fields == ["invoice_number", "items"]
    assert result.warnings == ["Arithmetic mismatch: subtotal + tax (19.98) != total (19.00)."]
