"""Unit tests for per-page image quality measurement (Member 1, Week 2)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from veridoc.image_quality import (
    ImageQualityMetrics,
    PageImageQuality,
    PageQualityComparison,
    compare_image_quality,
    measure_brightness_mean,
    measure_blur_variance,
    measure_contrast_stddev,
    measure_document_quality,
    measure_image_quality,
    measure_page_quality,
    measure_preprocessing_quality,
    measure_skew_degrees,
)
from veridoc.preprocessing import rotate_without_crop
from veridoc.schemas import IngestedDocument, IngestedPage, InputType


def _make_synthetic_invoice(width: int = 900, height: int = 1100) -> np.ndarray:
    """Create a crisp synthetic BGR invoice image for deterministic testing."""
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    lines = [
        "FRESHMART GROCERY",
        "INVOICE NO: INV-2026-0042",
        "DATE: 2026-12-10",
        "----------------------------------------",
        "WHOLE MILK 1L         2        120.00",
        "SOURDOUGH BREAD       1         85.00",
        "ROASTED COFFEE        1        250.00",
        "ORGANIC APPLES        3        180.00",
        "OLIVE OIL 500ML       1        420.00",
        "----------------------------------------",
        "SUBTOTAL                       1055.00",
        "TAX                              52.75",
        "TOTAL                          1107.75",
    ]
    y = 120
    for line in lines:
        cv2.putText(
            image,
            line,
            (80, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        y += 70
    return image


def test_clear_synthetic_invoice_returns_expected_measurable_signals() -> None:
    invoice = _make_synthetic_invoice()
    original_copy = invoice.copy()

    metrics = measure_image_quality(invoice)

    assert isinstance(metrics, ImageQualityMetrics)
    assert metrics.blur_variance is not None and metrics.blur_variance > 100.0
    assert metrics.skew_degrees is not None and abs(metrics.skew_degrees) <= 1.0
    assert metrics.contrast_stddev is not None and metrics.contrast_stddev > 20.0
    assert metrics.brightness_mean is not None and 200.0 < metrics.brightness_mean < 255.0

    # Exact core JSON shape requested for Member 2 handoff.
    core = metrics.to_core_dict()
    assert set(core.keys()) == {
        "blur_variance",
        "skew_degrees",
        "contrast_stddev",
        "brightness_mean",
    }
    # Original image must remain untouched.
    assert np.array_equal(invoice, original_copy)


def test_gaussian_blurred_invoice_has_lower_blur_variance() -> None:
    sharp = _make_synthetic_invoice()
    blurred = cv2.GaussianBlur(sharp, (11, 11), 3.0)

    sharp_blur = measure_blur_variance(sharp)
    blurred_blur = measure_blur_variance(blurred)

    assert sharp_blur > 0.0
    assert blurred_blur >= 0.0
    assert blurred_blur < sharp_blur


@pytest.mark.parametrize("tilt_angle", [-12.0, -6.0, 6.0, 12.0])
def test_rotated_invoice_reports_matching_skew_degrees(tilt_angle: float) -> None:
    straight = _make_synthetic_invoice()
    tilted = rotate_without_crop(straight, tilt_angle)

    detected_skew = measure_skew_degrees(tilted)
    assert detected_skew is not None
    # Positive tilt matches OpenCV CCW rotation; tolerance reflects projection search step.
    assert abs(detected_skew - tilt_angle) <= 2.0


def test_low_contrast_image_has_lower_contrast_stddev() -> None:
    normal = _make_synthetic_invoice()
    gray = cv2.cvtColor(normal, cv2.COLOR_BGR2GRAY)
    low_contrast = ((gray.astype(np.float32) / 255.0) * 30.0 + 180.0).astype(np.uint8)

    assert measure_contrast_stddev(low_contrast) < measure_contrast_stddev(normal)


def test_very_bright_and_very_dark_images_report_expected_brightness() -> None:
    bright = np.full((200, 200, 3), 245, dtype=np.uint8)
    dark = np.full((200, 200, 3), 15, dtype=np.uint8)
    bright_with_text = bright.copy()
    cv2.putText(
        bright_with_text, "TOTAL", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2
    )
    dark_with_text = dark.copy()
    cv2.putText(
        dark_with_text, "TOTAL", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 50, 50), 2
    )

    assert measure_brightness_mean(bright_with_text) > 235.0
    assert measure_brightness_mean(dark_with_text) < 25.0


def test_blank_and_sparse_images_handled_safely() -> None:
    blank_white = np.full((400, 300, 3), 255, dtype=np.uint8)
    metrics_white = measure_image_quality(blank_white)
    assert metrics_white.blur_variance == 0.0
    assert metrics_white.contrast_stddev == 0.0
    assert metrics_white.brightness_mean == 255.0
    assert metrics_white.skew_degrees is None

    blank_black = np.zeros((400, 300), dtype=np.uint8)
    metrics_black = measure_image_quality(blank_black)
    assert metrics_black.blur_variance == 0.0
    assert metrics_black.contrast_stddev == 0.0
    assert metrics_black.brightness_mean == 0.0
    assert metrics_black.skew_degrees is None

    # Fewer than 50 foreground pixels -> skew cannot be reliably estimated.
    sparse = np.full((400, 300), 255, dtype=np.uint8)
    sparse[10:15, 10:15] = 0  # 25 dark pixels
    assert measure_skew_degrees(sparse) is None


def test_grayscale_bgr_and_bgra_inputs_produce_consistent_metrics() -> None:
    bgr = _make_synthetic_invoice()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_3d = gray[:, :, None]
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)

    m_bgr = measure_image_quality(bgr)
    m_gray = measure_image_quality(gray)
    m_gray_3d = measure_image_quality(gray_3d)
    m_bgra = measure_image_quality(bgra)

    assert m_bgr == m_gray == m_gray_3d == m_bgra


@pytest.mark.parametrize(
    "bad_image",
    [
        None,
        [[1, 2], [3, 4]],
        np.array([], dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((100,), dtype=np.uint8),
        np.zeros((10, 10, 2), dtype=np.uint8),
        np.zeros((2, 10, 10, 3), dtype=np.uint8),
    ],
)
def test_invalid_or_empty_inputs_raise_value_error(bad_image: object) -> None:
    with pytest.raises(ValueError):
        measure_image_quality(bad_image)
    with pytest.raises(ValueError):
        measure_blur_variance(bad_image)
    with pytest.raises(ValueError):
        measure_skew_degrees(bad_image)
    with pytest.raises(ValueError):
        measure_contrast_stddev(bad_image)
    with pytest.raises(ValueError):
        measure_brightness_mean(bad_image)


def test_invalid_skew_parameters_raise_value_error() -> None:
    img = _make_synthetic_invoice(width=300, height=300)
    with pytest.raises(ValueError, match="max_angle"):
        measure_skew_degrees(img, max_angle=0.0)
    with pytest.raises(ValueError, match="max_angle"):
        measure_skew_degrees(img, max_angle=60.0)
    with pytest.raises(ValueError, match="coarse_step"):
        measure_skew_degrees(img, coarse_step=0.0)
    with pytest.raises(ValueError, match="fine_step"):
        measure_skew_degrees(img, fine_step=-0.5)


def test_multi_page_document_measured_independently() -> None:
    sharp_page = _make_synthetic_invoice()
    blurred_tilted_page = rotate_without_crop(
        cv2.GaussianBlur(sharp_page, (9, 9), 2.5),
        8.0,
    )
    blank_page = np.full((500, 400, 3), 255, dtype=np.uint8)

    doc = IngestedDocument(
        source_path="multi_invoice.pdf",
        input_type=InputType.PDF,
        pages=[
            IngestedPage(page_number=1, image=sharp_page, source_path="multi_invoice.pdf"),
            IngestedPage(
                page_number=2,
                image=blurred_tilted_page,
                source_path="multi_invoice.pdf",
            ),
            IngestedPage(page_number=3, image=blank_page, source_path="multi_invoice.pdf"),
        ],
    )

    results = measure_document_quality(doc, stage="original")
    assert len(results) == 3
    assert all(isinstance(item, PageImageQuality) for item in results)
    assert [item.page_number for item in results] == [1, 2, 3]
    assert all(item.stage == "original" for item in results)

    # Measurements stay isolated per page.
    assert results[0].metrics.blur_variance is not None
    assert results[1].metrics.blur_variance is not None
    assert results[1].metrics.blur_variance < results[0].metrics.blur_variance
    assert results[1].metrics.skew_degrees is not None
    assert abs(results[1].metrics.skew_degrees - 8.0) <= 2.0
    assert results[2].metrics.skew_degrees is None
    assert results[2].metrics.blur_variance == 0.0

    # Single-page helper preserves processed stage label and shape.
    single_processed = measure_page_quality(
        IngestedPage(
            page_number=2,
            image=cv2.cvtColor(sharp_page, cv2.COLOR_BGR2GRAY),
            source_path="multi_invoice.pdf",
        ),
        stage="processed",
    )
    assert single_processed.page_number == 2
    assert single_processed.stage == "processed"
    assert single_processed.image_shape == (1100, 900)


def test_preprocessing_quality_comparison_does_not_mutate_original() -> None:
    straight = _make_synthetic_invoice()
    tilted_low_contrast = rotate_without_crop(
        ((straight.astype(np.float32) / 255.0) * 60.0 + 150.0).astype(np.uint8),
        7.5,
    )
    original_copy = tilted_low_contrast.copy()

    processed, steps, comparison = measure_preprocessing_quality(
        tilted_low_contrast,
        config={"grayscale": True, "denoise": True, "clahe": True, "deskew": True, "threshold": True},
        page_number=1,
        source_path="tilted_receipt.png",
    )

    assert np.array_equal(tilted_low_contrast, original_copy)
    assert isinstance(comparison, PageQualityComparison)
    assert comparison.page_number == 1
    assert comparison.source_path == "tilted_receipt.png"
    assert comparison.preprocessing_applied == steps
    assert "deskew" in steps
    assert processed.ndim == 2

    # Deskewing reduces absolute measured skew toward 0 degrees.
    assert comparison.original.skew_degrees is not None
    assert comparison.processed.skew_degrees is not None
    assert abs(comparison.processed.skew_degrees) < abs(comparison.original.skew_degrees)
    assert abs(comparison.processed.skew_degrees) <= 2.0

    # CLAHE + thresholding increases contrast stddev relative to compressed input.
    assert comparison.original.contrast_stddev is not None
    assert comparison.processed.contrast_stddev is not None
    assert comparison.processed.contrast_stddev > comparison.original.contrast_stddev

    compact = comparison.to_comparison_dict()
    assert set(compact.keys()) == {"original", "processed"}
    assert set(compact["original"].keys()) == {
        "blur_variance",
        "skew_degrees",
        "contrast_stddev",
        "brightness_mean",
    }

    # Explicit compare_image_quality helper validates page_number >= 1.
    with pytest.raises(ValueError, match="page_number"):
        compare_image_quality(original_copy, processed, page_number=0)
