"""OpenCV image preprocessing pipeline for VeriDoc.

Owner: Member 1
Backlog: M1-03, M1-04, M1-05
"""

from __future__ import annotations

from typing import Any, Optional


def preprocess_image(
    image: Any,
    config: Optional[dict[str, Any]] = None,
) -> tuple[Any, list[str]]:
    """Apply deterministic OpenCV preprocessing steps to an image array.

    Args:
        image: Input NumPy image array (BGR or grayscale).
        config: Optional step configuration flags (e.g., denoise, deskew, threshold).

    Returns:
        Tuple of (processed_image, steps_applied) where steps_applied records
        each transformation performed in execution order.
    """
    raise NotImplementedError("M1-03: preprocess_image is not implemented yet.")
