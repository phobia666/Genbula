"""Unit tests for Pydantic validation layer (Member 2 / M2-06, M2-07)."""

from __future__ import annotations

import pytest

from veridoc.validation import validate_extracted_data


def test_validate_extracted_data_placeholder_raises() -> None:
    with pytest.raises(NotImplementedError):
        validate_extracted_data({})
