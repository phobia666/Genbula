"""Evaluation metrics and Baseline vs. Improved comparison reports.

Owner: Member 3
Backlog: M3-04, M3-08
"""

from __future__ import annotations

from veridoc.schemas import (
    ComparisonReport,
    EvaluationReport,
    ExecutionMode,
    ExtractedDocument,
)


def evaluate_mode(
    predictions: dict[str, ExtractedDocument],
    ground_truth: dict[str, ExtractedDocument],
    mode: ExecutionMode,
) -> EvaluationReport:
    """Evaluate predictions for one execution mode against ground truth.

    Args:
        predictions: Mapping of document_id -> predicted ExtractedDocument.
        ground_truth: Mapping of document_id -> expected ExtractedDocument.
        mode: Execution mode being scored.

    Returns:
        EvaluationReport with field-level accuracy, exact-match, and missing rate.
    """
    raise NotImplementedError("M3-04: evaluate_mode is not implemented yet.")


def compare_modes(
    baseline: EvaluationReport,
    improved: EvaluationReport,
) -> ComparisonReport:
    """Compare Baseline and Improved evaluation reports.

    Args:
        baseline: EvaluationReport from ExecutionMode.BASELINE.
        improved: EvaluationReport from ExecutionMode.IMPROVED.

    Returns:
        ComparisonReport with exact-match and per-field accuracy deltas.
    """
    raise NotImplementedError("M3-04: compare_modes is not implemented yet.")
