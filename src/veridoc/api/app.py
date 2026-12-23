"""FastAPI application for Lensify.

Owner: Member 3
Backlog: M3-05

Endpoints (see SPEC.md Section 7):
    - GET  /health
    - POST /extract
    - POST /compare
    - GET  /evaluation/latest
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, ValidationError

from veridoc import __version__
from veridoc.ingestion import SUPPORTED_EXTENSIONS
from veridoc.interfaces import PipelineProtocol
from veridoc.pipeline import VeriDocPipeline
from veridoc.schemas import ComparisonReport, ExecutionMode, PipelineResult

logger = logging.getLogger(__name__)

LATEST_COMPARISON_PATH: Path = Path("data") / "outputs" / "comparison_report.json"

_pipeline_instance: Optional[VeriDocPipeline] = None


class CompareResponse(BaseModel):
    """Response model for POST /compare containing both execution modes."""

    baseline: PipelineResult
    improved: PipelineResult


app = FastAPI(
    title="Lensify API",
    description="Document Intelligence & Information Extraction Engine",
    version=__version__,
)


def get_pipeline() -> PipelineProtocol:
    """Return a shared VeriDocPipeline instance (overridable in tests)."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = VeriDocPipeline()
    return _pipeline_instance


def get_evaluation_report_path() -> Path:
    """Return path to the latest saved ComparisonReport JSON."""
    return LATEST_COMPARISON_PATH


def _validate_and_read_upload(upload: UploadFile) -> tuple[str, bytes]:
    """Validate upload filename/extension/content and return (safe_name, data).

    Raises:
        HTTPException: 400 if filename is missing, extension is unsupported,
            or uploaded content is empty.
    """
    raw_name = upload.filename or ""
    safe_name = Path(raw_name).name
    if not safe_name or not Path(safe_name).stem:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a valid filename.",
        )

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{suffix or '(none)'}'. Allowed: {allowed}.",
        )

    try:
        content = upload.file.read()
    finally:
        upload.file.close()

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    return safe_name, content


def _resolve_mode(
    mode_query: Optional[ExecutionMode],
    mode_form: Optional[ExecutionMode],
) -> ExecutionMode:
    """Resolve execution mode from optional query or form parameter."""
    if mode_query is not None and mode_form is not None and mode_query != mode_form:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Conflicting 'mode' values supplied in query and form data.",
        )
    if mode_query is not None:
        return mode_query
    if mode_form is not None:
        return mode_form
    return ExecutionMode.IMPROVED


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return basic service health status."""
    return {"status": "ok", "service": "veridoc", "version": __version__}


@app.post("/extract", response_model=PipelineResult)
def extract_document(
    file: UploadFile = File(...),
    mode_query: Optional[ExecutionMode] = Query(default=None, alias="mode"),
    mode_form: Optional[ExecutionMode] = Form(default=None, alias="mode"),
    pipeline: PipelineProtocol = Depends(get_pipeline),
) -> PipelineResult:
    """Run VeriDoc extraction on an uploaded image or PDF in one mode.

    Temporary upload files are always removed when the request finishes.
    """
    exec_mode = _resolve_mode(mode_query, mode_form)
    safe_name, content = _validate_and_read_upload(file)

    with tempfile.TemporaryDirectory(prefix="veridoc_upload_") as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(content)
        try:
            return pipeline.run(tmp_path, mode=exec_mode)
        except ValueError:
            logger.warning(
                "Unreadable upload '%s' in mode=%s at temp path '%s'",
                safe_name,
                exec_mode.value,
                tmp_path,
                exc_info=True,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Uploaded image or PDF is corrupted or unreadable.",
            )
        except HTTPException:
            raise
        except Exception:
            logger.exception(
                "Unexpected failure processing upload '%s' in mode=%s (temp='%s')",
                safe_name,
                exec_mode.value,
                tmp_path,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal processing error while analyzing the document.",
            )


@app.post("/compare", response_model=CompareResponse)
def compare_document(
    file: UploadFile = File(...),
    pipeline: PipelineProtocol = Depends(get_pipeline),
) -> CompareResponse:
    """Run both Baseline and Improved modes on the same uploaded document.

    Temporary upload files are always removed when the request finishes.
    """
    safe_name, content = _validate_and_read_upload(file)

    with tempfile.TemporaryDirectory(prefix="veridoc_compare_") as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(content)
        try:
            baseline_result = pipeline.run(tmp_path, mode=ExecutionMode.BASELINE)
            improved_result = pipeline.run(tmp_path, mode=ExecutionMode.IMPROVED)
            return CompareResponse(baseline=baseline_result, improved=improved_result)
        except ValueError:
            logger.warning(
                "Unreadable upload '%s' during compare at temp path '%s'",
                safe_name,
                tmp_path,
                exc_info=True,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Uploaded image or PDF is corrupted or unreadable.",
            )
        except HTTPException:
            raise
        except Exception:
            logger.exception(
                "Unexpected failure comparing upload '%s' (temp='%s')",
                safe_name,
                tmp_path,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal processing error while comparing modes.",
            )


@app.get("/evaluation/latest", response_model=ComparisonReport)
def get_latest_evaluation(
    report_path: Path = Depends(get_evaluation_report_path),
) -> ComparisonReport:
    """Return the latest saved ComparisonReport JSON from ``data/outputs/``."""
    if not report_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No evaluation report has been generated yet.",
        )

    try:
        raw_json = report_path.read_text(encoding="utf-8")
        return ComparisonReport.model_validate_json(raw_json)
    except (OSError, ValidationError):
        logger.exception("Failed to read or validate evaluation report at '%s'", report_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Saved evaluation report could not be loaded.",
        )
