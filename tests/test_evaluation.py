"""Unit tests for evaluation metrics and exporters (Member 3 / M3-04, M3-07)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from veridoc.evaluation import (
    EVALUATED_FIELDS,
    ITEMS_COMPARISON_RULE,
    build_field_summary_dataframe,
    compare_modes,
    evaluate_mode,
    export_all_reports,
    export_comparison_report,
    export_evaluation_report,
)
from veridoc.schemas import (
    ComparisonReport,
    EvaluationReport,
    ExecutionMode,
    ExtractedDocument,
    LineItem,
)


def _make_doc(**overrides: object) -> ExtractedDocument:
    """Create a baseline valid ExtractedDocument with selective overrides."""
    base: dict[str, object] = {
        "merchant": "FreshMart Grocery",
        "invoice_number": "INV-2026-0042",
        "date": "2026-12-10",
        "items": [
            LineItem(name="Whole Milk 1L", quantity=2.0, price=120.0),
            LineItem(name="Sourdough Bread", quantity=1.0, price=85.0),
        ],
        "subtotal": 205.0,
        "tax": 10.25,
        "total": 215.25,
    }
    base.update(overrides)
    return ExtractedDocument(**base)


def test_perfect_match_scores_100_percent() -> None:
    gt = {"doc_1": _make_doc()}
    pred = {"doc_1": _make_doc()}

    report = evaluate_mode(pred, gt, ExecutionMode.IMPROVED)

    assert report.mode == ExecutionMode.IMPROVED
    assert report.total_documents == 1
    assert report.exact_match_count == 1
    assert report.exact_match_accuracy == 1.0
    assert report.missing_field_rate == 0.0
    for field in EVALUATED_FIELDS:
        metric = report.field_metrics[field]
        assert metric.correct == 1
        assert metric.total == 1
        assert metric.missing == 0
        assert metric.accuracy == 1.0
    assert report.per_document[0]["exact_match"] is True
    assert report.per_document[0]["items_comparison_rule"] == ITEMS_COMPARISON_RULE


def test_string_normalization_ignores_case_and_extra_whitespace() -> None:
    gt = {"doc_1": _make_doc(merchant="FreshMart Grocery", invoice_number="INV-001")}
    pred = {
        "doc_1": _make_doc(
            merchant="  freshmart   GROCERY  ",
            invoice_number=" inv-001 ",
            items=[
                LineItem(name="  whole   milk 1l ", quantity=2.0, price=120.0),
                LineItem(name="SOURDOUGH   bread", quantity=1.0, price=85.0),
            ],
        )
    }

    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)
    assert report.exact_match_accuracy == 1.0


def test_numeric_tolerance_boundary() -> None:
    gt = {"doc_1": _make_doc(subtotal=205.00, tax=10.25, total=215.25)}
    pred_pass = {"doc_1": _make_doc(subtotal=205.009, tax=10.26, total=215.241)}
    pred_fail = {"doc_1": _make_doc(subtotal=205.02, tax=10.25, total=215.25)}

    report_pass = evaluate_mode(pred_pass, gt, ExecutionMode.BASELINE)
    assert report_pass.exact_match_accuracy == 1.0

    report_fail = evaluate_mode(pred_fail, gt, ExecutionMode.BASELINE)
    assert report_fail.exact_match_accuracy == 0.0
    assert report_fail.field_metrics["subtotal"].correct == 0
    assert report_fail.field_metrics["tax"].correct == 1
    assert report_fail.field_metrics["total"].correct == 1


def test_items_sorted_order_and_duplicate_names() -> None:
    gt = {
        "doc_1": _make_doc(
            items=[
                LineItem(name="Apple", quantity=1.0, price=10.0),
                LineItem(name="Banana", quantity=2.0, price=20.0),
                LineItem(name="Apple", quantity=3.0, price=30.0),
            ]
        )
    }
    pred = {
        "doc_1": _make_doc(
            items=[
                LineItem(name="banana", quantity=2.0, price=20.0),
                LineItem(name="APPLE", quantity=3.0, price=30.0),
                LineItem(name="  apple ", quantity=1.0, price=10.0),
            ]
        )
    }
    report = evaluate_mode(pred, gt, ExecutionMode.IMPROVED)
    assert report.field_metrics["items"].accuracy == 1.0
    assert report.exact_match_accuracy == 1.0


def test_items_mismatch_when_quantity_or_price_differs() -> None:
    gt = {"doc_1": _make_doc()}
    pred = {
        "doc_1": _make_doc(
            items=[
                LineItem(name="Whole Milk 1L", quantity=3.0, price=120.0),
                LineItem(name="Sourdough Bread", quantity=1.0, price=85.0),
            ]
        )
    }
    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)
    assert report.field_metrics["items"].correct == 0
    assert report.field_metrics["items"].missing == 0
    assert report.exact_match_accuracy == 0.0


def test_missing_field_rate_uses_non_null_gt_denominator() -> None:
    # doc_1: only 3 non-null GT fields (merchant, date, total); items is [] (excluded),
    # invoice_number, subtotal, tax are None (excluded).
    # Pred misses date and total -> 2 missed out of 3 non-null GT fields.
    # Pred hallucinates invoice_number (non-null when GT is None) -> mismatch, NOT missing.
    #
    # doc_2: 4 non-null GT fields (merchant, items, subtotal, total).
    # Pred misses items ([]) -> 1 missed out of 4 non-null GT fields.
    # Combined: 3 missed / 7 non-null GT fields.
    gt = {
        "doc_1": ExtractedDocument(
            merchant="Alpha Cafe",
            invoice_number=None,
            date="2026-12-01",
            items=[],
            subtotal=None,
            tax=None,
            total=15.0,
        ),
        "doc_2": ExtractedDocument(
            merchant="Beta Store",
            invoice_number=None,
            date=None,
            items=[LineItem(name="Pen", quantity=1.0, price=5.0)],
            subtotal=5.0,
            tax=None,
            total=5.0,
        ),
    }
    pred = {
        "doc_1": ExtractedDocument(
            merchant="Alpha Cafe",
            invoice_number="HALLUCINATED-1",
            date=None,
            items=[],
            subtotal=None,
            tax=None,
            total=None,
        ),
        "doc_2": ExtractedDocument(
            merchant="Beta Store",
            invoice_number=None,
            date=None,
            items=[],
            subtotal=5.0,
            tax=None,
            total=5.0,
        ),
    }

    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)

    assert report.missing_field_rate == round(3 / 7, 6)
    assert report.field_metrics["date"].missing == 1
    assert report.field_metrics["total"].missing == 1
    assert report.field_metrics["items"].missing == 1
    assert report.field_metrics["invoice_number"].missing == 0
    assert report.field_metrics["invoice_number"].correct == 1  # doc_2 None==None only
    assert report.field_metrics["tax"].correct == 2  # both None==None
    assert report.per_document[0]["missing_fields"] == ["date", "total"]
    assert report.per_document[1]["missing_fields"] == ["items"]


def test_missing_field_rate_returns_zero_when_all_gt_null_or_empty() -> None:
    gt = {"doc_1": ExtractedDocument()}
    pred = {"doc_1": ExtractedDocument()}

    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)

    assert report.exact_match_accuracy == 1.0
    assert report.missing_field_rate == 0.0


def test_empty_ground_truth_returns_zeroed_report() -> None:
    report = evaluate_mode({}, {}, ExecutionMode.BASELINE)

    assert report.total_documents == 0
    assert report.exact_match_count == 0
    assert report.exact_match_accuracy == 0.0
    assert report.missing_field_rate == 0.0
    assert set(report.field_metrics.keys()) == set(EVALUATED_FIELDS)
    assert all(m.total == 0 and m.accuracy == 0.0 for m in report.field_metrics.values())


def test_evaluate_mode_rejects_mismatched_document_ids() -> None:
    gt = {"doc_1": _make_doc(), "doc_2": _make_doc()}
    pred = {"doc_1": _make_doc(), "doc_3": _make_doc()}

    with pytest.raises(ValueError, match="must match exactly"):
        evaluate_mode(pred, gt, ExecutionMode.BASELINE)

    # Missing-only prediction ID
    with pytest.raises(ValueError, match="missing prediction"):
        evaluate_mode({"doc_1": _make_doc()}, gt, ExecutionMode.BASELINE)

    # Extra-only prediction ID
    with pytest.raises(ValueError, match="unexpected prediction"):
        evaluate_mode(
            {"doc_1": _make_doc(), "doc_2": _make_doc(), "doc_3": _make_doc()},
            gt,
            ExecutionMode.BASELINE,
        )


def test_items_length_mismatch_not_counted_as_missing() -> None:
    gt = {"doc_1": _make_doc()}  # 2 items
    pred = {
        "doc_1": _make_doc(
            items=[LineItem(name="Whole Milk 1L", quantity=2.0, price=120.0)]
        )
    }

    report = evaluate_mode(pred, gt, ExecutionMode.BASELINE)

    assert report.field_metrics["items"].correct == 0
    assert report.field_metrics["items"].missing == 0
    assert report.exact_match_accuracy == 0.0


def test_optional_item_and_scalar_null_vs_non_null_handling() -> None:
    gt_match = {
        "doc_1": _make_doc(
            items=[LineItem(name="Service Fee", quantity=None, price=None)],
            tax=None,
        )
    }
    pred_match = {
        "doc_1": _make_doc(
            items=[LineItem(name="service fee", quantity=None, price=None)],
            tax=None,
        )
    }
    assert evaluate_mode(pred_match, gt_match, ExecutionMode.IMPROVED).exact_match_accuracy == 1.0

    pred_mismatch = {
        "doc_1": _make_doc(
            items=[LineItem(name="Service Fee", quantity=1.0, price=None)],
            tax=5.0,
        )
    }
    report = evaluate_mode(pred_mismatch, gt_match, ExecutionMode.BASELINE)
    assert report.field_metrics["items"].correct == 0
    assert report.field_metrics["items"].missing == 0
    assert report.field_metrics["tax"].correct == 0
    assert report.field_metrics["tax"].missing == 0


def test_compare_modes_computes_exact_deltas() -> None:
    gt = {
        "d1": _make_doc(total=100.0, tax=5.0),
        "d2": _make_doc(total=200.0, tax=10.0),
    }
    pred_base = {
        "d1": _make_doc(total=100.0, tax=None),  # tax missed
        "d2": _make_doc(total=250.0, tax=10.0),  # total wrong
    }
    pred_imp = {
        "d1": _make_doc(total=100.0, tax=5.0),   # exact match
        "d2": _make_doc(total=200.0, tax=99.0),  # tax regressed
    }

    base_report = evaluate_mode(pred_base, gt, ExecutionMode.BASELINE)
    imp_report = evaluate_mode(pred_imp, gt, ExecutionMode.IMPROVED)
    comparison = compare_modes(base_report, imp_report)

    assert base_report.exact_match_accuracy == 0.0
    assert imp_report.exact_match_accuracy == 0.5
    assert comparison.exact_match_delta == 0.5
    assert comparison.field_accuracy_deltas["total"] == 0.5
    assert comparison.field_accuracy_deltas["tax"] == 0.0
    assert comparison.field_accuracy_deltas["merchant"] == 0.0
    # generated_at must parse as ISO-8601 timestamp
    datetime.fromisoformat(comparison.generated_at)


def test_compare_modes_validation_errors() -> None:
    base = evaluate_mode({"d1": _make_doc()}, {"d1": _make_doc()}, ExecutionMode.BASELINE)
    imp = evaluate_mode({"d1": _make_doc()}, {"d1": _make_doc()}, ExecutionMode.IMPROVED)
    imp_two = evaluate_mode(
        {"d1": _make_doc(), "d2": _make_doc()},
        {"d1": _make_doc(), "d2": _make_doc()},
        ExecutionMode.IMPROVED,
    )

    with pytest.raises(ValueError, match="mode='baseline'"):
        compare_modes(imp, imp)
    with pytest.raises(ValueError, match="mode='improved'"):
        compare_modes(base, base)
    with pytest.raises(ValueError, match="identical document counts"):
        compare_modes(base, imp_two)


def test_export_reports_json_and_csv_roundtrip(tmp_path: Path) -> None:
    gt = {"d1": _make_doc()}
    base = evaluate_mode({"d1": _make_doc(tax=None)}, gt, ExecutionMode.BASELINE)
    imp = evaluate_mode({"d1": _make_doc()}, gt, ExecutionMode.IMPROVED)
    comparison = compare_modes(base, imp)

    eval_path = export_evaluation_report(base, tmp_path)
    assert eval_path == tmp_path / "evaluation_baseline.json"
    loaded_eval = EvaluationReport.model_validate_json(eval_path.read_text(encoding="utf-8"))
    assert loaded_eval.mode == ExecutionMode.BASELINE
    assert loaded_eval.field_metrics["tax"].missing == 1

    json_path, csv_path = export_comparison_report(comparison, tmp_path)
    assert json_path == tmp_path / "comparison_report.json"
    assert csv_path == tmp_path / "field_summary.csv"

    loaded_comp = ComparisonReport.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert loaded_comp.exact_match_delta == 1.0

    df = pd.read_csv(csv_path)
    assert list(df["field_name"]) == [*EVALUATED_FIELDS, "exact_match"]
    tax_row = df.loc[df["field_name"] == "tax"].iloc[0]
    assert tax_row["baseline_missing"] == 1
    assert tax_row["improved_accuracy"] == 1.0
    assert tax_row["accuracy_delta"] == 1.0

    exact_row = df.loc[df["field_name"] == "exact_match"].iloc[0]
    assert exact_row["accuracy_delta"] == 1.0
    assert pd.isna(exact_row["baseline_missing"])

    assert len(build_field_summary_dataframe(comparison)) == len(EVALUATED_FIELDS) + 1

    all_paths = export_all_reports(comparison, tmp_path / "all")
    assert set(all_paths.keys()) == {
        "evaluation_baseline",
        "evaluation_improved",
        "comparison_report",
        "field_summary",
    }
    assert all(path.exists() for path in all_paths.values())
