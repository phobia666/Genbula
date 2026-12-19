"""Unit tests for OpenCV preprocessing (Member 1 / M1-03, M1-06)."""

from __future__ import annotations

import pytest

from veridoc.preprocessing import preprocess_image


def test_preprocess_image_placeholder_raises() -> None:
    with pytest.raises(NotImplementedError):
        preprocess_image(image=None)
