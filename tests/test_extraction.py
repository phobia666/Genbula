"""Unit tests for Regex field extraction (Member 2 / M2-03, M2-04)."""

from __future__ import annotations

import pytest

from veridoc.extraction import extract_date, extract_fields, extract_items
from veridoc.schemas import OCRResult


def test_extract_fields_indian_receipt() -> None:
    text = """
    TAX INVOICE
    FreshMart Grocery
    GSTIN: 32ABCDE1234F1Z5
    Phone: 9876543210
    PIN: 682001
    Invoice No: INV-2026-0042
    Date: 10/12/2026
    Whole Milk 1L    2    ₹120.00
    Sourdough Bread  1    ₹85.00
    Sub Total: ₹1,205.00
    GST (5%): Rs. 60.25
    Grand Total: INR 1,265.25
    """
    result = extract_fields(text)

    assert result["merchant"] == "FreshMart Grocery"
    assert result["invoice_number"] == "INV-2026-0042"
    assert result["date"] == "2026-12-10"
    assert result["subtotal"] == 1205.0
    assert result["tax"] == 60.25
    assert result["total"] == 1265.25
    assert result["items"] == [
        {"name": "Whole Milk 1L", "quantity": 2.0, "price": 120.0},
        {"name": "Sourdough Bread", "quantity": 1.0, "price": 85.0},
    ]


def test_extract_fields_indian_lakh_and_currency_symbols() -> None:
    text = """
    Apex Electronics
    Bill No: A/2026/019
    Dated: 2026-11-05
    Subtotal: ₹1,23,456.78
    Tax: ₹22,222.22
    Total Amount: ₹1,45,679.00
    """
    result = extract_fields(text)

    assert result["merchant"] == "Apex Electronics"
    assert result["invoice_number"] == "A/2026/019"
    assert result["date"] == "2026-11-05"
    assert result["subtotal"] == 123456.78
    assert result["tax"] == 22222.22
    assert result["total"] == 145679.0


def test_extract_fields_usd_and_euro_formats() -> None:
    usd_text = """
    Coffee Corner
    Receipt # 10482
    Invoice Date: Dec 3, 2026
    Subtotal: $10.50
    Sales Tax: $0.84
    Total: $11.34
    """
    usd = extract_fields(usd_text)
    assert usd["merchant"] == "Coffee Corner"
    assert usd["invoice_number"] == "10482"
    assert usd["date"] == "2026-12-03"
    assert usd["subtotal"] == 10.5
    assert usd["tax"] == 0.84
    assert usd["total"] == 11.34

    eur_text = """
    Bistro Nord
    Inv # B-77
    05 Feb 2026
    Subtotal: €12,50
    VAT: €2,50
    Total: €15,00
    """
    eur = extract_fields(eur_text)
    assert eur["date"] == "2026-02-05"
    assert eur["subtotal"] == 12.5
    assert eur["tax"] == 2.5
    assert eur["total"] == 15.0


def test_avoids_phone_pin_invoice_id_and_total_qty_false_matches() -> None:
    text = """
    TAX INVOICE
    Phone: 9876543210
    PIN: 682001
    Invoice No: 20260099
    Total Qty: 4
    Total Items: 2
    GST: 18%
    """
    result = extract_fields(text)

    assert result["merchant"] is None
    assert result["invoice_number"] == "20260099"
    assert result["date"] is None
    assert result["subtotal"] is None
    assert result["tax"] is None
    assert result["total"] is None


def test_never_fabricates_missing_totals() -> None:
    text = """
    Daily Bakery
    Subtotal: 100.00
    Tax: 5.00
    """
    result = extract_fields(text)

    assert result["subtotal"] == 100.0
    assert result["tax"] == 5.0
    assert result["total"] is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Date: 2026-12-01", "2026-12-01"),
        ("Date: 12/25/2026", "2026-12-25"),
        ("Date: 25-12-2026", "2026-12-25"),
        ("Date: 32/13/2026", None),
        ("No date here", None),
    ],
)
def test_extract_date_variants_and_invalid(raw: str, expected: str | None) -> None:
    assert extract_date([raw]) == expected


def test_extract_fields_empty_input() -> None:
    assert extract_fields("   \n  ") == {
        "merchant": None,
        "invoice_number": None,
        "date": None,
        "items": [],
        "subtotal": None,
        "tax": None,
        "total": None,
    }


def test_extract_items_common_layouts_and_order() -> None:
    lines = [
        "FreshMart Grocery",
        "Item  Qty  Rate  Amount",
        "-----------------------",
        "Milk   2 x 60.00   120.00",
        "Bread   1   85.00",
        "Sparkling Water",
        "2 x 30.00  60.00",
        "Brown Eggs   ₹90.00",
        "Sub Total: 355.00",
        "GST (5%): 17.75",
        "Grand Total: 372.75",
    ]
    items = extract_items(lines)
    assert items == [
        {"name": "Milk", "quantity": 2.0, "price": 120.0},
        {"name": "Bread", "quantity": 1.0, "price": 85.0},
        {"name": "Sparkling Water", "quantity": 2.0, "price": 60.0},
        {"name": "Brown Eggs", "quantity": None, "price": 90.0},
    ]


def test_extract_items_four_column_and_empty_when_no_reliable_items() -> None:
    assert extract_items(["Whole Milk 1L  2  60.00  120.00"]) == [
        {"name": "Whole Milk 1L", "quantity": 2.0, "price": 120.0}
    ]
    assert extract_items(
        [
            "TAX INVOICE",
            "Phone: 9876543210",
            "Floor 2",
            "Subtotal: 100.00",
            "Tax: 5.00",
            "Total: 105.00",
        ]
    ) == []


def test_extract_fields_falls_back_to_ocr_result_and_handles_noisy_invoice_id() -> None:
    noisy_ocr = OCRResult(
        page_number=1,
        raw_text=(
            "  **  Green   Leaf   Cafe  ** \n"
            "Invoice No: N/A\n"
            "Date:  04/05/2026 \n"
            "Espresso   2  x  40.00   80.00\n"
            "Grand  Total :  Rs.  80.00\n"
        ),
    )
    result = extract_fields("", ocr_result=noisy_ocr)

    assert result["merchant"] == "Green   Leaf   Cafe"
    assert result["invoice_number"] is None
    assert result["date"] == "2026-05-04"
    assert result["items"] == [{"name": "Espresso", "quantity": 2.0, "price": 80.0}]
    assert result["total"] == 80.0


def test_numeric_ocr_cleanup_fixes_amounts_without_modifying_text() -> None:
    raw_text = (
        "Olive & Spice Oil\n"
        "Invoice No: INV-2026-01O\n"
        "Olive Oil   1   ₹l2O.00\n"
        "Soy Sauce   1   ₹S0.00\n"
        "Sub Total: ₹I7O.00\n"
        "GST (5%): ₹8.S0\n"
        "Grand Total: ₹178.5O\n"
    )
    result = extract_fields(raw_text)

    # Non-numeric text stays untouched.
    assert result["merchant"] == "Olive & Spice Oil"
    assert result["invoice_number"] == "INV-2026-01O"
    assert result["items"] == [
        {"name": "Olive Oil", "quantity": 1.0, "price": 120.0},
        {"name": "Soy Sauce", "quantity": 1.0, "price": 50.0},
    ]
    assert result["subtotal"] == 170.0
    assert result["tax"] == 8.5
    assert result["total"] == 178.50


def test_numeric_ocr_cleanup_rejects_pure_letter_confusion_tokens() -> None:
    text = "Corner Store\nSubtotal: SOO\nTax: Oil\nTotal: IOl"
    result = extract_fields(text)

    assert result["merchant"] == "Corner Store"
    assert result["subtotal"] is None
    assert result["tax"] is None
    assert result["total"] is None
