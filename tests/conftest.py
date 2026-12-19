"""Shared pytest fixtures for VeriDoc unit tests."""

from __future__ import annotations

import pytest

from veridoc.schemas import ExtractedDocument, LineItem


@pytest.fixture
def sample_extracted_document() -> ExtractedDocument:
    """Return a valid fictional invoice matching SPEC.md Section 5.1."""
    return ExtractedDocument(
        merchant="FreshMart Grocery",
        invoice_number="INV-2026-0042",
        date="2026-12-10",
        items=[
            LineItem(name="Whole Milk 1L", quantity=2.0, price=120.0),
            LineItem(name="Sourdough Bread", quantity=1.0, price=85.0),
        ],
        subtotal=205.0,
        tax=10.25,
        total=215.25,
    )
