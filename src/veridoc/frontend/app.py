"""Streamlit demo interface for Lensify.

Owner: Member 3
Backlog: M3-06

Run locally with:
    streamlit run src/veridoc/frontend/app.py
"""

from __future__ import annotations

import base64
import io
import logging
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from veridoc.evaluation import build_field_summary_dataframe
from veridoc.ingestion import SUPPORTED_EXTENSIONS
from veridoc.pipeline import VeriDocPipeline
from veridoc.schemas import ComparisonReport, ExecutionMode, PipelineResult

logger = logging.getLogger(__name__)

LATEST_COMPARISON_PATH: Path = Path("data") / "outputs" / "comparison_report.json"

_INLINE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _build_image_data_uri(filename: str, file_bytes: bytes) -> str:
    """Encode an uploaded image as a base64 ``data:`` URI for ``st.image``.

    Workaround for a Streamlit 1.60.0 x Starlette 1.11.2 bug where
    ``SelectiveGZipMiddleware`` drops ``http.response.start`` for excluded
    media types served from ``/media/*``, causing Uvicorn to raise
    ``RuntimeError: Expected ASGI message 'http.response.start', but got
    'http.response.body'``. Passing a ``data:`` URI bypasses ``/media/*``
    without modifying ``requirements.txt`` (FastAPI requires Starlette >=1.6).
    """
    suffix = Path(filename).suffix.lower()
    mime_type = _INLINE_MIME_TYPES.get(suffix)
    encoded_bytes = file_bytes

    if mime_type is None:
        # Convert formats like TIFF/BMP to PNG in memory for reliable browser preview.
        with Image.open(io.BytesIO(file_bytes)) as img:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            encoded_bytes = buf.getvalue()
        mime_type = "image/png"

    b64 = base64.b64encode(encoded_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


@st.cache_resource
def get_pipeline() -> VeriDocPipeline:
    """Return one cached VeriDocPipeline shared across both execution modes."""
    return VeriDocPipeline()


def load_latest_comparison(
    report_path: Path = LATEST_COMPARISON_PATH,
) -> tuple[Optional[ComparisonReport], Optional[str]]:
    """Load the latest saved ComparisonReport JSON if available.

    Returns:
        Tuple of ``(report, error_message)``. When no report file exists yet,
        returns ``(None, None)``.
    """
    if not report_path.exists():
        return None, None
    try:
        raw_json = report_path.read_text(encoding="utf-8")
        return ComparisonReport.model_validate_json(raw_json), None
    except (OSError, ValidationError):
        logger.exception("Failed to read or validate evaluation report at '%s'", report_path)
        return None, "Saved evaluation report could not be loaded. Check server logs."


def _run_both_modes(
    filename: str,
    file_bytes: bytes,
    pipeline: VeriDocPipeline,
) -> tuple[PipelineResult, PipelineResult]:
    """Save upload to a temporary directory, run both modes, and clean up."""
    safe_name = Path(filename).name
    with tempfile.TemporaryDirectory(prefix="veridoc_ui_") as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(file_bytes)
        baseline = pipeline.run(tmp_path, mode=ExecutionMode.BASELINE)
        improved = pipeline.run(tmp_path, mode=ExecutionMode.IMPROVED)
        return baseline, improved


def _render_result_column(title: str, result: PipelineResult) -> None:
    """Render extraction JSON and execution metadata inside one column."""
    st.subheader(title)

    conf_label = (
        f"{result.ocr_mean_confidence * 100:.1f}%"
        if result.ocr_mean_confidence is not None
        else "N/A"
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("OCR Confidence", conf_label)
    m2.metric("Time (ms)", f"{result.processing_time_ms:.1f}")
    m3.metric("Pages", str(result.page_count))

    st.markdown("**Extracted JSON**")
    st.json(result.extracted.model_dump())

    st.markdown("**Missing Fields**")
    if result.missing_fields:
        st.write(", ".join(f"`{name}`" for name in result.missing_fields))
    else:
        st.write("None")

    st.markdown("**Warnings**")
    if result.warnings:
        for warning in result.warnings:
            st.warning(warning)
    else:
        st.write("None")

    st.markdown("**Preprocessing Steps Applied**")
    if result.preprocessing_applied:
        st.write(" -> ".join(f"`{step}`" for step in result.preprocessing_applied))
    else:
        st.write("None (raw input)")

    with st.expander("Raw OCR Text"):
        if result.raw_text.strip():
            st.text(result.raw_text)
        else:
            st.write("No text detected.")


def _render_evaluation_section(report_path: Path = LATEST_COMPARISON_PATH) -> None:
    """Display the latest saved Baseline vs. Improved evaluation summary."""
    st.header("Latest Evaluation Summary")
    report, error = load_latest_comparison(report_path)

    if error is not None:
        st.warning(error)
        return
    if report is None:
        st.info(
            "No evaluation report found yet at `data/outputs/comparison_report.json`. "
            "Run the batch evaluator once M1/M2 modules and ground truth are ready."
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", str(report.baseline.total_documents))
    c2.metric("Baseline Exact Match", f"{report.baseline.exact_match_accuracy * 100:.1f}%")
    c3.metric(
        "Improved Exact Match",
        f"{report.improved.exact_match_accuracy * 100:.1f}%",
        delta=f"{report.exact_match_delta * 100:+.1f}%",
    )
    c4.metric(
        "Missing Rate (Base -> Imp)",
        f"{report.baseline.missing_field_rate * 100:.1f}% -> "
        f"{report.improved.missing_field_rate * 100:.1f}%",
    )

    summary_df = build_field_summary_dataframe(report)
    st.dataframe(summary_df, hide_index=True)

    chart_df = pd.DataFrame(
        {
            "Baseline": summary_df.set_index("field_name")["baseline_accuracy"],
            "Improved": summary_df.set_index("field_name")["improved_accuracy"],
        }
    )
    st.bar_chart(chart_df)
    st.caption(f"Report generated at: {report.generated_at}")


def main() -> None:
    """Render the Lensify Streamlit demo application."""
    st.set_page_config(page_title="Lensify — Baseline vs. Improved", layout="wide")
    st.title("Lensify — Document Intelligence Engine")
    st.caption(
        "Compare Baseline (raw input) vs. Improved (OpenCV preprocessing) extraction "
        "using the exact same OCR engine and validation schema."
    )

    st.header("Upload & Compare Document")
    allowed_types = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)
    uploaded = st.file_uploader(
        "Upload an invoice or receipt (image or PDF)",
        type=allowed_types,
    )

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        suffix = Path(uploaded.name).suffix.lower()
        if suffix == ".pdf":
            st.caption(f"PDF uploaded: `{uploaded.name}` ({len(file_bytes):,} bytes)")
        else:
            try:
                preview_uri = _build_image_data_uri(uploaded.name, file_bytes)
                st.image(preview_uri, caption=f"Uploaded: {uploaded.name}", width=360)
            except (UnidentifiedImageError, OSError):
                logger.warning("Could not preview uploaded image '%s'", uploaded.name)
                st.error("Uploaded image is corrupted or unreadable.")

        if st.button("Run Baseline vs. Improved", type="primary"):
            if not file_bytes:
                st.error("Uploaded file is empty.")
            else:
                try:
                    pipeline = get_pipeline()
                    with st.spinner("Running Baseline and Improved modes..."):
                        baseline_res, improved_res = _run_both_modes(
                            uploaded.name,
                            file_bytes,
                            pipeline,
                        )
                    col_base, col_imp = st.columns(2)
                    with col_base:
                        _render_result_column("Baseline (No Preprocessing)", baseline_res)
                    with col_imp:
                        _render_result_column("Improved (OpenCV Preprocessing)", improved_res)
                except NotImplementedError as exc:
                    detail = str(exc).rstrip(".")
                    st.warning(
                        f"Pipeline modules are not ready yet: `{detail}`. "
                        "No placeholder or fake results are shown."
                    )
                except ValueError:
                    logger.warning(
                        "Unreadable upload '%s' in Streamlit UI",
                        uploaded.name,
                        exc_info=True,
                    )
                    st.error("Uploaded image or PDF is corrupted or unreadable.")
                except Exception:
                    logger.exception(
                        "Unexpected error while processing '%s' in Streamlit UI",
                        uploaded.name,
                    )
                    st.error(
                        "An unexpected error occurred while processing the document. "
                        "Check server logs for details."
                    )

    st.divider()
    _render_evaluation_section()


if __name__ == "__main__":
    main()
