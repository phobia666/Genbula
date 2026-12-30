"""OpenCV image preprocessing pipeline for VeriDoc.

Owner: Member 1
Backlog: M1-03, M1-04, M1-05
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_PREPROCESSING_CONFIG: dict[str, Any] = {
    # PaddleOCR-friendly defaults: preserve anti-aliased strokes, currency symbols,
    # and decimal points while still upscaling small inputs and deskewing tilted ones.
    # Grayscale, denoise, sharpen, CLAHE, and binarization remain available via config.
    "grayscale": False,
    "resize": True,
    "resize_min_height": 1000,
    "resize_min_width": 800,
    "resize_max_scale": 3.0,
    "resize_max_dimension": 4000,
    "denoise": False,
    "denoise_method": "bilateral",
    "denoise_d": 5,
    "denoise_sigma_color": 50.0,
    "denoise_sigma_space": 50.0,
    "denoise_kernel_size": 5,
    "sharpen": False,
    "sharpen_blur_threshold": 150.0,
    "sharpen_amount": 1.2,
    "sharpen_sigma": 1.0,
    "clahe": False,
    "clahe_clip_limit": 2.0,
    "clahe_tile_grid_size": (8, 8),
    "deskew": True,
    "deskew_min_angle": 0.5,
    "deskew_max_angle": 45.0,
    "threshold": False,
    "threshold_method": "adaptive",
    "adaptive_block_size": 31,
    "adaptive_c": 10,
}

SUPPORTED_DENOISE_METHODS: frozenset[str] = frozenset(
    {"bilateral", "gaussian", "median", "nlm"}
)
SUPPORTED_THRESHOLD_METHODS: frozenset[str] = frozenset({"adaptive", "otsu"})
_MIN_FOREGROUND_PIXELS = 50
_SKEW_ANALYSIS_MAX_SIDE = 500
_SKEW_MIN_SCORE_IMPROVEMENT = 1.01


def _validate_image(image: Any) -> np.ndarray:
    """Validate that input is a non-empty uint8 2D or 3D image array.

    Args:
        image: Candidate image array.

    Returns:
        Validated NumPy image array.

    Raises:
        ValueError: If input is not a valid non-empty uint8 image array.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a non-empty NumPy ndarray.")

    if image.size == 0:
        raise ValueError("Input image array is empty.")

    if image.dtype != np.uint8:
        raise ValueError(
            f"Unsupported image dtype '{image.dtype}'. Expected uint8."
        )

    if image.ndim == 2:
        return image

    if image.ndim == 3 and image.shape[2] in (1, 3, 4):
        return image

    raise ValueError(
        f"Unsupported image shape {image.shape}. "
        "Expected (H, W) or (H, W, C) with C in (1, 3, 4)."
    )


def _merge_config(config: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Merge user config over defaults and validate key parameter values.

    Args:
        config: Optional dictionary overriding default settings.

    Returns:
        Complete validated configuration dictionary.

    Raises:
        ValueError: If config is not a dict or contains invalid parameter values.
    """
    if config is None:
        return dict(DEFAULT_PREPROCESSING_CONFIG)

    if not isinstance(config, dict):
        raise ValueError(
            f"Preprocessing config must be a dict or None, got {type(config).__name__}."
        )

    merged = dict(DEFAULT_PREPROCESSING_CONFIG)
    merged.update(config)

    if merged["denoise_method"] not in SUPPORTED_DENOISE_METHODS:
        supported = ", ".join(sorted(SUPPORTED_DENOISE_METHODS))
        raise ValueError(
            f"Unsupported denoise_method '{merged['denoise_method']}'. "
            f"Supported: {supported}."
        )

    if merged["threshold_method"] not in SUPPORTED_THRESHOLD_METHODS:
        supported = ", ".join(sorted(SUPPORTED_THRESHOLD_METHODS))
        raise ValueError(
            f"Unsupported threshold_method '{merged['threshold_method']}'. "
            f"Supported: {supported}."
        )

    block_size = merged["adaptive_block_size"]
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 3
        or block_size % 2 == 0
    ):
        raise ValueError(
            f"adaptive_block_size must be an odd integer >= 3, got {block_size!r}."
        )

    if float(merged["clahe_clip_limit"]) <= 0:
        raise ValueError(
            f"clahe_clip_limit must be positive, got {merged['clahe_clip_limit']!r}."
        )

    tile_grid = merged["clahe_tile_grid_size"]
    if (
        not isinstance(tile_grid, (tuple, list))
        or len(tile_grid) != 2
        or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in tile_grid)
    ):
        raise ValueError(
            "clahe_tile_grid_size must be a 2-tuple of positive integers, "
            f"got {tile_grid!r}."
        )

    kernel_size = merged["denoise_kernel_size"]
    if (
        isinstance(kernel_size, bool)
        or not isinstance(kernel_size, int)
        or kernel_size < 3
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            f"denoise_kernel_size must be an odd integer >= 3, got {kernel_size!r}."
        )

    if float(merged["resize_max_scale"]) < 1.0:
        raise ValueError(
            f"resize_max_scale must be >= 1.0, got {merged['resize_max_scale']!r}."
        )

    if float(merged["deskew_min_angle"]) < 0.0:
        raise ValueError(
            f"deskew_min_angle must be >= 0.0, got {merged['deskew_min_angle']!r}."
        )

    if float(merged["deskew_max_angle"]) <= 0.0 or float(merged["deskew_max_angle"]) > 45.0:
        raise ValueError(
            "deskew_max_angle must be in (0.0, 45.0], "
            f"got {merged['deskew_max_angle']!r}."
        )

    return merged


def _is_blank_image(image: np.ndarray) -> bool:
    """Return True if every pixel in the image has the exact same intensity."""
    return bool(np.min(image) == np.max(image))


def to_grayscale(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Convert a BGR, BGRA, or single-channel 3D image into 2D grayscale.

    Args:
        image: Input uint8 NumPy image array.

    Returns:
        Tuple of (grayscale_image, was_converted). Already-2D images return
        (image, False).
    """
    if image.ndim == 2:
        return image, False

    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0].copy(), True
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), True
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY), True

    raise ValueError(f"Unsupported channel count {channels} for grayscale conversion.")


def resize_image_if_needed(
    image: np.ndarray,
    min_height: int = 1000,
    min_width: int = 800,
    max_scale: float = 3.0,
    max_dimension: int = 4000,
) -> tuple[np.ndarray, bool]:
    """Adaptively upscale low-resolution images while preserving aspect ratio.

    Already high-resolution images are returned unchanged to avoid unnecessary
    interpolation and distortion.

    Args:
        image: Input uint8 NumPy image array.
        min_height: Target minimum image height in pixels.
        min_width: Target minimum image width in pixels.
        max_scale: Maximum allowed upscaling factor.
        max_dimension: Safety cap for the longest output edge in pixels.

    Returns:
        Tuple of (output_image, was_resized).
    """
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions for resizing: {width}x{height}.")

    required_scale = max(min_height / height, min_width / width)
    if required_scale <= 1.0:
        return image, False

    max_allowed_for_dim = max_dimension / max(height, width)
    scale = min(required_scale, max_scale, max_allowed_for_dim)
    if scale <= 1.0 + 1e-3:
        return image, False

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    if new_width <= width and new_height <= height:
        return image, False

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_CUBIC,
    )
    logger.debug(
        "Resized image from %dx%d to %dx%d (scale=%.2f).",
        width,
        height,
        new_width,
        new_height,
        scale,
    )
    return resized, True


def denoise_image(
    image: np.ndarray,
    method: str = "bilateral",
    d: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
    kernel_size: int = 5,
) -> np.ndarray:
    """Apply deterministic noise removal while preserving text edges.

    Args:
        image: Input uint8 image array (grayscale or BGR).
        method: One of "bilateral", "gaussian", "median", or "nlm".
        d: Diameter of pixel neighborhood for bilateral filtering.
        sigma_color: Color-space sigma for bilateral filtering.
        sigma_space: Coordinate-space sigma for bilateral filtering.
        kernel_size: Odd kernel size for Gaussian or median filtering.

    Returns:
        Denoised uint8 image array.
    """
    if method == "bilateral":
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    if method == "median":
        return cv2.medianBlur(image, kernel_size)
    if method == "nlm":
        if image.ndim == 2:
            return cv2.fastNlMeansDenoising(
                image, None, h=10, templateWindowSize=7, searchWindowSize=21
            )
        return cv2.fastNlMeansDenoisingColored(
            image, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21
        )

    raise ValueError(f"Unsupported denoise method: '{method}'.")


def estimate_blur_score(image: np.ndarray) -> float:
    """Estimate image sharpness via variance of Laplacian (lower = blurrier)."""
    gray, _ = to_grayscale(image)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def sharpen_image(
    image: np.ndarray,
    amount: float = 1.2,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply deterministic unsharp masking to enhance slightly blurred text."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=float(sigma))
    return cv2.addWeighted(image, 1.0 + float(amount), blurred, -float(amount), 0)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast using CLAHE.

    Supports both grayscale and 3-channel BGR images (via LAB lightness channel).

    Args:
        image: Input uint8 image array.
        clip_limit: Contrast limiting threshold for CLAHE.
        tile_grid_size: Grid size (cols, rows) for local histogram equalization.

    Returns:
        Contrast-enhanced uint8 image array.
    """
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    if image.ndim == 2:
        return clahe.apply(image)

    if image.ndim == 3 and image.shape[2] == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_enhanced = clahe.apply(l_channel)
        merged = cv2.merge((l_enhanced, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    gray, _ = to_grayscale(image)
    return clahe.apply(gray)


def _prepare_binary_for_skew(image: np.ndarray) -> Optional[np.ndarray]:
    """Create a downscaled foreground mask (white text on black) for skew analysis."""
    gray, _ = to_grayscale(image)
    if _is_blank_image(gray):
        return None

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Invert if the input had light text on a dark background.
    if cv2.countNonZero(binary) > binary.size // 2:
        binary = cv2.bitwise_not(binary)

    if cv2.countNonZero(binary) < _MIN_FOREGROUND_PIXELS:
        return None

    height, width = binary.shape[:2]
    max_side = max(height, width)
    if max_side > _SKEW_ANALYSIS_MAX_SIDE:
        scale = _SKEW_ANALYSIS_MAX_SIDE / max_side
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        binary = cv2.resize(binary, (new_w, new_h), interpolation=cv2.INTER_AREA)
        _, binary = cv2.threshold(binary, 64, 255, cv2.THRESH_BINARY)

    # Pad onto a square canvas matching the diagonal so rotation never clips content.
    bh, bw = binary.shape[:2]
    diagonal = int(np.ceil(np.hypot(bh, bw)))
    canvas = np.zeros((diagonal, diagonal), dtype=np.uint8)
    y_offset = (diagonal - bh) // 2
    x_offset = (diagonal - bw) // 2
    canvas[y_offset : y_offset + bh, x_offset : x_offset + bw] = binary
    return canvas


def _projection_profile_score(canvas: np.ndarray, angle: float) -> float:
    """Measure horizontal alignment sharpness after rotating by angle degrees."""
    height, width = canvas.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        canvas,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    row_sums = rotated.sum(axis=1, dtype=np.float64)
    diffs = np.diff(row_sums)
    return float(np.sum(diffs * diffs))


def estimate_skew_angle(
    image: np.ndarray,
    max_angle: float = 45.0,
    coarse_step: float = 1.0,
    fine_step: float = 0.25,
) -> float:
    """Estimate the rotation angle (degrees) needed to deskew a document.

    Uses a deterministic two-stage (coarse-to-fine) horizontal projection
    profile search. Follows OpenCV's getRotationMatrix2D sign convention:
    returning the correction angle that straightens the image when passed to
    ``rotate_without_crop(image, angle)``.

    Args:
        image: Input uint8 image array.
        max_angle: Maximum absolute skew angle (degrees) to search.
        coarse_step: Step size (degrees) for the coarse sweep.
        fine_step: Step size (degrees) for the fine sweep around the coarse peak.

    Returns:
        Correction angle in degrees (0.0 for blank/uninformative images).
    """
    canvas = _prepare_binary_for_skew(image)
    if canvas is None:
        return 0.0

    score_zero = _projection_profile_score(canvas, 0.0)
    if score_zero <= 0.0:
        return 0.0

    coarse_angles = np.arange(-max_angle, max_angle + coarse_step / 2.0, coarse_step)
    best_angle = 0.0
    best_score = score_zero

    for angle in coarse_angles:
        score = _projection_profile_score(canvas, float(angle))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    fine_low = max(-max_angle, best_angle - coarse_step * 1.5)
    fine_high = min(max_angle, best_angle + coarse_step * 1.5)
    fine_angles = np.arange(fine_low, fine_high + fine_step / 2.0, fine_step)

    for angle in fine_angles:
        score = _projection_profile_score(canvas, float(angle))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    if best_score < score_zero * _SKEW_MIN_SCORE_IMPROVEMENT:
        return 0.0

    return round(best_angle, 2)


def _estimate_border_color(image: np.ndarray) -> int | tuple[int, ...]:
    """Estimate background fill value from the image border pixels."""
    if image.ndim == 2:
        border = np.concatenate([image[0, :], image[-1, :], image[:, 0], image[:, -1]])
        return int(np.median(border))

    border = np.concatenate(
        [image[0, :, :], image[-1, :, :], image[:, 0, :], image[:, -1, :]],
        axis=0,
    )
    medians = np.median(border, axis=0)
    return tuple(int(v) for v in medians)


def rotate_without_crop(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate an image around its center, expanding the canvas to avoid cropping.

    Args:
        image: Input uint8 image array.
        angle: Rotation angle in degrees (positive = counter-clockwise).

    Returns:
        Rotated uint8 image array containing the full original content.
    """
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos_val = abs(matrix[0, 0])
    sin_val = abs(matrix[0, 1])
    new_width = int(np.ceil((height * sin_val) + (width * cos_val)))
    new_height = int(np.ceil((height * cos_val) + (width * sin_val)))

    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]

    border_value = _estimate_border_color(image)
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def deskew_image(
    image: np.ndarray,
    min_angle: float = 0.5,
    max_angle: float = 45.0,
) -> tuple[np.ndarray, bool, float]:
    """Detect and correct skew if the estimated angle is non-negligible.

    Args:
        image: Input uint8 image array.
        min_angle: Minimum absolute angle (degrees) required to trigger rotation.
        max_angle: Maximum absolute angle (degrees) to consider.

    Returns:
        Tuple of (output_image, was_deskewed, applied_angle_degrees).
    """
    angle = estimate_skew_angle(image, max_angle=max_angle)
    if abs(angle) < min_angle:
        return image, False, 0.0

    rotated = rotate_without_crop(image, angle)
    logger.debug("Deskewed image by %.2f degrees.", angle)
    return rotated, True, angle


def apply_threshold(
    image: np.ndarray,
    method: str = "adaptive",
    block_size: int = 31,
    c_value: int = 10,
) -> tuple[np.ndarray, str]:
    """Binarize a grayscale image using adaptive or Otsu thresholding.

    Args:
        image: Input 2D grayscale uint8 image array.
        method: Either "adaptive" (Gaussian adaptive) or "otsu".
        block_size: Odd neighborhood size (>= 3) for adaptive thresholding.
        c_value: Constant subtracted from weighted mean in adaptive thresholding.

    Returns:
        Tuple of (binary_image, audit_step_name).
    """
    if image.ndim != 2:
        raise ValueError("Thresholding requires a 2D grayscale image.")

    if method == "adaptive":
        height, width = image.shape[:2]
        effective_block_size = min(block_size, min(height, width))
        if effective_block_size % 2 == 0:
            effective_block_size -= 1
        effective_block_size = max(3, effective_block_size)

        binary = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            effective_block_size,
            c_value,
        )
        return binary, "adaptive_threshold"

    if method == "otsu":
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary, "otsu_threshold"

    raise ValueError(f"Unsupported threshold method: '{method}'.")


def preprocess_image(
    image: Any,
    config: Optional[dict[str, Any]] = None,
) -> tuple[Any, list[str]]:
    """Apply deterministic OpenCV preprocessing steps to an image array.

    The original input array is never mutated. Only transformations that are
    actually performed are recorded in the returned audit list.

    Args:
        image: Input NumPy uint8 image array (BGR, BGRA, or grayscale).
        config: Optional step configuration flags overriding
            ``DEFAULT_PREPROCESSING_CONFIG``.

    Returns:
        Tuple of (processed_image, steps_applied) where steps_applied records
        each transformation performed in execution order.

    Raises:
        ValueError: If the image or config is invalid.
    """
    validated = _validate_image(image)
    cfg = _merge_config(config)

    working = validated.copy()
    steps_applied: list[str] = []

    if cfg["grayscale"]:
        working, converted = to_grayscale(working)
        if converted:
            steps_applied.append("grayscale")

    if cfg["resize"]:
        working, resized = resize_image_if_needed(
            working,
            min_height=int(cfg["resize_min_height"]),
            min_width=int(cfg["resize_min_width"]),
            max_scale=float(cfg["resize_max_scale"]),
            max_dimension=int(cfg["resize_max_dimension"]),
        )
        if resized:
            steps_applied.append("resize")

    if _is_blank_image(working):
        logger.debug("Blank/uniform image detected; skipping content-based preprocessing.")
        return working, steps_applied

    if cfg["denoise"]:
        working = denoise_image(
            working,
            method=cfg["denoise_method"],
            d=int(cfg["denoise_d"]),
            sigma_color=float(cfg["denoise_sigma_color"]),
            sigma_space=float(cfg["denoise_sigma_space"]),
            kernel_size=int(cfg["denoise_kernel_size"]),
        )
        steps_applied.append("denoise")

    if cfg["sharpen"]:
        blur_score = estimate_blur_score(working)
        if blur_score < float(cfg["sharpen_blur_threshold"]):
            working = sharpen_image(
                working,
                amount=float(cfg["sharpen_amount"]),
                sigma=float(cfg["sharpen_sigma"]),
            )
            steps_applied.append("sharpen")
            logger.debug(
                "Applied unsharp mask sharpening (blur_score=%.2f < %.2f).",
                blur_score,
                float(cfg["sharpen_blur_threshold"]),
            )

    if cfg["clahe"]:
        working = apply_clahe(
            working,
            clip_limit=float(cfg["clahe_clip_limit"]),
            tile_grid_size=tuple(cfg["clahe_tile_grid_size"]),
        )
        steps_applied.append("clahe")

    if cfg["deskew"]:
        working, deskewed, _ = deskew_image(
            working,
            min_angle=float(cfg["deskew_min_angle"]),
            max_angle=float(cfg["deskew_max_angle"]),
        )
        if deskewed:
            steps_applied.append("deskew")

    if cfg["threshold"]:
        if working.ndim != 2:
            working, converted = to_grayscale(working)
            if converted and "grayscale" not in steps_applied:
                logger.warning(
                    "Converted image to grayscale automatically before thresholding."
                )
                steps_applied.append("grayscale")
        working, step_name = apply_threshold(
            working,
            method=cfg["threshold_method"],
            block_size=int(cfg["adaptive_block_size"]),
            c_value=int(cfg["adaptive_c"]),
        )
        steps_applied.append(step_name)

    logger.info("Preprocessing completed with steps: %s", steps_applied)
    return working, steps_applied
