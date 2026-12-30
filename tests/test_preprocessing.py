"""Unit tests for OpenCV preprocessing (Member 1 / M1-03, M1-04, M1-05, M1-06)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from veridoc.preprocessing import (
    DEFAULT_PREPROCESSING_CONFIG,
    apply_clahe,
    apply_threshold,
    denoise_image,
    deskew_image,
    estimate_skew_angle,
    preprocess_image,
    resize_image_if_needed,
    rotate_without_crop,
    to_grayscale,
)


def _make_receipt_image(width: int = 900, height: int = 1100) -> np.ndarray:
    """Create a synthetic high-resolution BGR receipt image with crisp text lines."""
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
        "THANK YOU FOR SHOPPING",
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
        y += 68
    return image


def _make_uneven_lighting_receipt(width: int = 900, height: int = 1100) -> np.ndarray:
    """Create a synthetic receipt with a strong horizontal shadow gradient."""
    base = _make_receipt_image(width=width, height=height).astype(np.float32)
    gradient = np.linspace(0.45, 1.0, width, dtype=np.float32)[None, :, None]
    shaded = np.clip(base * gradient, 0, 255).astype(np.uint8)
    return shaded


def test_default_pipeline_bgr_preserves_color_and_skips_binarization() -> None:
    receipt = _make_receipt_image(width=900, height=1100)
    original_copy = receipt.copy()

    processed, steps = preprocess_image(receipt)

    assert isinstance(processed, np.ndarray)
    assert processed.dtype == np.uint8
    assert processed.shape == receipt.shape
    # Default PaddleOCR-friendly pipeline skips grayscale, denoise, CLAHE, and binarization.
    assert steps == []
    assert "adaptive_threshold" not in steps
    assert np.array_equal(processed, original_copy)
    # Original array must remain unmodified.
    assert np.array_equal(receipt, original_copy)


def test_opt_in_binary_pipeline_returns_binary_and_audit_list() -> None:
    receipt = _make_receipt_image(width=900, height=1100)
    processed, steps = preprocess_image(
        receipt,
        config={"grayscale": True, "denoise": True, "clahe": True, "threshold": True},
    )
    assert processed.ndim == 2
    assert steps == ["grayscale", "denoise", "clahe", "adaptive_threshold"]
    assert set(np.unique(processed)).issubset({0, 255})


def test_default_pipeline_preserves_thin_strokes_currency_and_decimals() -> None:
    image = np.full((1050, 850, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "EUR 84.00  VAT 16.80  1",
        (60, 500),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    processed, steps = preprocess_image(image)
    assert "adaptive_threshold" not in steps
    # Anti-aliased gray values remain intact (not collapsed to {0, 255}).
    unique_vals = set(np.unique(processed))
    assert len(unique_vals) > 2
    assert np.array_equal(processed, image)


def test_grayscale_conversion_and_already_grayscale() -> None:
    bgr = _make_receipt_image(width=900, height=1100)
    gray, converted = to_grayscale(bgr)
    assert converted is True
    assert gray.ndim == 2

    gray_again, converted_again = to_grayscale(gray)
    assert converted_again is False
    assert gray_again is gray

    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    gray_bgra, converted_bgra = to_grayscale(bgra)
    assert converted_bgra is True
    assert gray_bgra.ndim == 2

    gray_3d = gray[:, :, None]
    out_3d, converted_3d = to_grayscale(gray_3d)
    assert converted_3d is True
    assert out_3d.ndim == 2

    # In full pipeline, already-grayscale input must not record "grayscale".
    _, steps = preprocess_image(
        gray,
        config={"grayscale": True, "denoise": True, "clahe": True, "resize": False, "deskew": False, "threshold": False},
    )
    assert "grayscale" not in steps
    assert steps == ["denoise", "clahe"]


@pytest.mark.parametrize("method", ["bilateral", "nlm"])
def test_edge_preserving_denoise_reduces_full_image_mse(method: str) -> None:
    rng = np.random.default_rng(42)
    clean = cv2.cvtColor(_make_receipt_image(width=300, height=300), cv2.COLOR_BGR2GRAY)
    noise = rng.normal(0, 15, clean.shape)
    noisy = np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    denoised = denoise_image(noisy, method=method)
    assert denoised.shape == noisy.shape
    assert denoised.dtype == np.uint8

    noisy_mse = float(np.mean((noisy.astype(np.float32) - clean.astype(np.float32)) ** 2))
    denoised_mse = float(np.mean((denoised.astype(np.float32) - clean.astype(np.float32)) ** 2))
    assert denoised_mse < noisy_mse


def test_gaussian_denoise_reduces_background_noise() -> None:
    rng = np.random.default_rng(42)
    clean = np.full((200, 200), 220, dtype=np.uint8)
    noise = rng.normal(0, 15, clean.shape)
    noisy = np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    denoised = denoise_image(noisy, method="gaussian", kernel_size=5)
    assert denoised.shape == noisy.shape
    assert denoised.dtype == np.uint8
    assert float(np.std(denoised)) < float(np.std(noisy))


def test_median_denoise_reduces_salt_and_pepper_noise() -> None:
    rng = np.random.default_rng(42)
    clean = cv2.cvtColor(_make_receipt_image(width=300, height=300), cv2.COLOR_BGR2GRAY)
    noisy = clean.copy()
    mask = rng.random(clean.shape)
    noisy[mask < 0.03] = 0
    noisy[mask > 0.97] = 255

    denoised = denoise_image(noisy, method="median", kernel_size=3)
    assert denoised.shape == noisy.shape
    assert denoised.dtype == np.uint8

    noisy_mse = float(np.mean((noisy.astype(np.float32) - clean.astype(np.float32)) ** 2))
    denoised_mse = float(np.mean((denoised.astype(np.float32) - clean.astype(np.float32)) ** 2))
    assert denoised_mse < noisy_mse


def test_clahe_enhances_low_contrast_image() -> None:
    gray = cv2.cvtColor(_make_receipt_image(width=400, height=400), cv2.COLOR_BGR2GRAY)
    # Compress dynamic range to simulate faint thermal print.
    low_contrast = ((gray.astype(np.float32) / 255.0) * 40 + 160).astype(np.uint8)
    enhanced = apply_clahe(low_contrast, clip_limit=3.0, tile_grid_size=(8, 8))

    assert enhanced.shape == low_contrast.shape
    assert enhanced.dtype == np.uint8
    assert float(np.std(enhanced)) > float(np.std(low_contrast))


def test_clahe_supports_bgr_when_grayscale_disabled() -> None:
    bgr = _make_receipt_image(width=900, height=1100)
    processed, steps = preprocess_image(
        bgr,
        config={"grayscale": False, "denoise": True, "clahe": True, "deskew": False, "threshold": False},
    )
    assert processed.ndim == 3
    assert processed.shape[2] == 3
    assert steps == ["denoise", "clahe"]


def test_adaptive_threshold_handles_uneven_lighting() -> None:
    shaded = _make_uneven_lighting_receipt(width=900, height=1100)
    processed, steps = preprocess_image(
        shaded,
        config={"grayscale": True, "threshold": True, "threshold_method": "adaptive", "deskew": False},
    )
    assert "adaptive_threshold" in steps
    assert set(np.unique(processed)).issubset({0, 255})
    # Background on both left (shaded) and right (bright) sides should remain mostly white.
    left_border_mean = float(np.mean(processed[:, :40]))
    right_border_mean = float(np.mean(processed[:, -40:]))
    assert left_border_mean > 240
    assert right_border_mean > 240


def test_otsu_threshold_records_correct_step_name() -> None:
    receipt = _make_receipt_image(width=900, height=1100)
    processed, steps = preprocess_image(
        receipt,
        config={"grayscale": True, "threshold": True, "threshold_method": "otsu", "deskew": False},
    )
    assert "otsu_threshold" in steps
    assert "adaptive_threshold" not in steps
    assert set(np.unique(processed)).issubset({0, 255})


def test_apply_threshold_rejects_color_image() -> None:
    bgr = _make_receipt_image(width=200, height=200)
    with pytest.raises(ValueError, match="grayscale"):
        apply_threshold(bgr, method="adaptive")


def test_threshold_auto_converts_grayscale_when_needed() -> None:
    bgr = _make_receipt_image(width=900, height=1100)
    processed, steps = preprocess_image(
        bgr,
        config={"grayscale": False, "denoise": False, "clahe": False, "deskew": False, "threshold": True},
    )
    assert processed.ndim == 2
    assert "grayscale" in steps
    assert "adaptive_threshold" in steps


@pytest.mark.parametrize("tilt_angle", [-15.0, -10.0, -5.0, 5.0, 10.0, 15.0])
def test_deskew_corrects_positive_and_negative_tilts_within_2_degrees(
    tilt_angle: float,
) -> None:
    straight = cv2.cvtColor(_make_receipt_image(width=900, height=1100), cv2.COLOR_BGR2GRAY)
    tilted = rotate_without_crop(straight, tilt_angle)

    corrected, was_deskewed, applied_angle = deskew_image(tilted, min_angle=0.5, max_angle=45.0)
    assert was_deskewed is True
    # Applied correction angle must oppose tilt_angle within +/- 2 degrees.
    assert abs(applied_angle + tilt_angle) <= 2.0

    residual_angle = estimate_skew_angle(corrected, max_angle=45.0)
    assert abs(residual_angle) <= 2.0

    # Ensure output dimensions are non-empty and retain full rotated content.
    assert corrected.shape[0] > 0 and corrected.shape[1] > 0


def test_deskew_skips_straight_document() -> None:
    straight = _make_receipt_image(width=900, height=1100)
    _, steps = preprocess_image(straight)
    assert "deskew" not in steps


def test_deskew_in_full_pipeline_preserves_content_without_cropping() -> None:
    straight = _make_receipt_image(width=900, height=1100)
    tilted = rotate_without_crop(straight, 8.0)

    processed, steps = preprocess_image(tilted)
    assert "deskew" in steps
    # Canvas should still be at least as large as the original unrotated content.
    assert processed.shape[0] >= straight.shape[0] - 5
    assert processed.shape[1] >= straight.shape[1] - 5
    # Verify text foreground pixels remain present (not cropped or wiped out).
    dark_pixels = int(np.sum(processed == 0))
    assert dark_pixels > 5000


def test_adaptive_resize_upscales_low_resolution_preserving_aspect_ratio() -> None:
    small = _make_receipt_image(width=320, height=480)
    original_ratio = small.shape[1] / small.shape[0]

    resized, was_resized = resize_image_if_needed(
        small,
        min_height=1000,
        min_width=800,
        max_scale=3.0,
    )
    assert was_resized is True
    assert resized.shape[1] >= 800
    assert resized.shape[0] >= 1000

    new_ratio = resized.shape[1] / resized.shape[0]
    assert abs(new_ratio - original_ratio) < 0.01

    # Also verify audit step recorded in preprocess_image.
    _, steps = preprocess_image(
        small,
        config={
            "grayscale": True,
            "deskew": False,
            "denoise": False,
            "sharpen": False,
            "clahe": False,
            "threshold": False,
        },
    )
    assert steps == ["grayscale", "resize"]


def test_adaptive_resize_skips_high_resolution_image() -> None:
    large = _make_receipt_image(width=1200, height=1600)
    resized, was_resized = resize_image_if_needed(
        large,
        min_height=1000,
        min_width=800,
        max_scale=3.0,
    )
    assert was_resized is False
    assert resized is large

    _, steps = preprocess_image(
        large,
        config={"deskew": False, "denoise": False, "clahe": False, "threshold": False},
    )
    assert "resize" not in steps


def test_blank_images_handled_safely() -> None:
    white_gray = np.full((1000, 900), 255, dtype=np.uint8)
    out_gray, steps_gray = preprocess_image(white_gray)
    assert np.array_equal(out_gray, white_gray)
    assert steps_gray == []
    assert out_gray is not white_gray

    white_bgr = np.full((1000, 900, 3), 255, dtype=np.uint8)
    out_bgr, steps_bgr = preprocess_image(white_bgr, config={"grayscale": True})
    assert out_bgr.ndim == 2
    assert int(np.min(out_bgr)) == 255
    assert steps_bgr == ["grayscale"]

    black_gray = np.zeros((1000, 900), dtype=np.uint8)
    assert estimate_skew_angle(black_gray) == 0.0


def test_blurry_image_triggers_sharpen_while_crisp_image_skips() -> None:
    crisp = _make_receipt_image(width=900, height=1100)
    _, crisp_steps = preprocess_image(crisp, config={"sharpen": True})
    assert "sharpen" not in crisp_steps

    blurred = cv2.GaussianBlur(crisp, (7, 7), 2.5)
    sharpened, blur_steps = preprocess_image(blurred, config={"sharpen": True})
    assert "sharpen" in blur_steps
    assert isinstance(sharpened, np.ndarray)
    assert sharpened.dtype == np.uint8


def test_determinism_repeated_runs_produce_identical_results() -> None:
    receipt = rotate_without_crop(_make_receipt_image(width=600, height=800), -6.5)
    config = dict(DEFAULT_PREPROCESSING_CONFIG)

    out_1, steps_1 = preprocess_image(receipt, config=config)
    out_2, steps_2 = preprocess_image(receipt, config=config)

    assert steps_1 == steps_2
    assert np.array_equal(out_1, out_2)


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
def test_invalid_images_raise_value_error(bad_image: object) -> None:
    with pytest.raises(ValueError):
        preprocess_image(bad_image)


@pytest.mark.parametrize(
    "bad_config",
    [
        "not-a-dict",
        {"threshold_method": "unknown"},
        {"denoise_method": "magic"},
        {"adaptive_block_size": 4},
        {"adaptive_block_size": 1},
        {"clahe_clip_limit": 0},
        {"clahe_tile_grid_size": (0, 8)},
        {"denoise_kernel_size": 4},
        {"resize_max_scale": 0.5},
        {"deskew_min_angle": -1.0},
        {"deskew_max_angle": 60.0},
    ],
)
def test_invalid_config_raises_value_error(bad_config: object) -> None:
    valid_img = _make_receipt_image(width=200, height=200)
    with pytest.raises(ValueError):
        preprocess_image(valid_img, config=bad_config)  # type: ignore[arg-type]
