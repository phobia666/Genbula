"""Unit tests for Regex field extraction (Member 2 / M2-03..M2-05, M2-07)."""

from __future__ import annotations

import pytest

from veridoc.extraction import extract_fields


def test_extract_fields_placeholder_raises() -> None:
    with pytest.raises(NotImplementedError):
        extract_fields("FreshMart Grocery\nTotal: 215.25")
