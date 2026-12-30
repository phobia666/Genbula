"""Unit tests for Regex field extraction (Member 2 / M2-03, M2-04)."""

from __future__ import annotations

import pytest

from veridoc.extraction import (
    extract_date,
    extract_fields,
    extract_fields_with_diagnostics,
    extract_items,
)
from veridoc.schemas import OCRResult, OCRToken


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


def test_column_first_reversed_ocr_layout_extracts_items_and_totals() -> None:
    text = (
        "GOLDEN CRUST BAKERY\n"
        "Receipt No. GC-2026-082\n"
        "Date: 2026-10-22\n"
        "PRICE\n"
        "QTY\n"
        "ITEM\n"
        "$8.50\n"
        "2\n"
        "Multigrain Bread\n"
        "$9.75\n"
        "3\n"
        "Cinnamon Rol1\n"
        "$4.25\n"
        "1\n"
        "Lemon Tart slice\n"
        "$3.50\n"
        "1\n"
        "Hot Chocolate\n"
        "$26.00\n"
        "Subtotal\n"
        "$2.08\n"
        "Tax (8%)\n"
        "$28.08\n"
        "TOTAL\n"
        "Freshly baked daily.\n"
    )
    result = extract_fields(text)
    assert set(result.keys()) == {
        "merchant", "invoice_number", "date", "items", "subtotal", "tax", "total"
    }
    assert result["merchant"] == "GOLDEN CRUST BAKERY"
    assert result["invoice_number"] == "GC-2026-082"
    assert result["date"] == "2026-10-22"
    assert result["items"] == [
        {"name": "Multigrain Bread", "quantity": 2.0, "price": 8.5},
        {"name": "Cinnamon Rol1", "quantity": 3.0, "price": 9.75},
        {"name": "Lemon Tart slice", "quantity": 1.0, "price": 4.25},
        {"name": "Hot Chocolate", "quantity": 1.0, "price": 3.5},
    ]
    assert result["subtotal"] == 26.0
    assert result["tax"] == 2.08
    assert result["total"] == 28.08


def test_row_first_columnar_ocr_layout_extracts_items_and_totals() -> None:
    text = (
        "GOLDEN CRUST BAKERY\n"
        "Receipt No. GC-2026-082\n"
        "Date: 2026-10-22\n"
        "ITEM\n"
        "QTY\n"
        "PRICE\n"
        "Multigrain Bread\n"
        "2\n"
        "$8.50\n"
        "Cinnamon Rol1\n"
        "3\n"
        "$9.75\n"
        "Lemon Tart slice\n"
        "1\n"
        "$4.25\n"
        "Hot Chocolate\n"
        "1\n"
        "$3.50\n"
        "Subtotal\n"
        "$26.00\n"
        "Tax (8%)\n"
        "$2.08\n"
        "TOTAL\n"
        "$28.08\n"
        "Freshly baked daily\n"
    )
    result = extract_fields(text)

    assert result["merchant"] == "GOLDEN CRUST BAKERY"
    assert result["invoice_number"] == "GC-2026-082"
    assert result["date"] == "2026-10-22"
    assert result["items"] == [
        {"name": "Multigrain Bread", "quantity": 2.0, "price": 8.5},
        {"name": "Cinnamon Rol1", "quantity": 3.0, "price": 9.75},
        {"name": "Lemon Tart slice", "quantity": 1.0, "price": 4.25},
        {"name": "Hot Chocolate", "quantity": 1.0, "price": 3.5},
    ]
    assert result["subtotal"] == 26.0
    assert result["tax"] == 2.08
    assert result["total"] == 28.08


def test_columnar_layout_handles_headers_only_and_malformed_or_missing_values() -> None:
    headers_only = "PRICE\nQTY\nITEM\nSubtotal\nTax (8%)\nTOTAL\n"
    res = extract_fields(headers_only)
    assert res["merchant"] is None
    assert res["items"] == []
    assert res["subtotal"] is None
    assert res["tax"] is None
    assert res["total"] is None

    # Bad quantity cell yields quantity=None without dropping valid item/price.
    bad_qty = "ITEM\nQTY\nPRICE\nCroissant\n?\n$4.50\nSubtotal\n$4.50\n"
    res_bad = extract_fields(bad_qty)
    assert res_bad["items"] == [{"name": "Croissant", "quantity": None, "price": 4.5}]
    assert res_bad["subtotal"] == 4.5
    assert res_bad["tax"] is None
    assert res_bad["total"] is None

    # Incomplete trailing triple is ignored rather than fabricating values.
    incomplete = "ITEM\nQTY\nPRICE\nMuffin\n2\n"
    assert extract_fields(incomplete)["items"] == []


def test_spaced_invoice_number_usd_currency_and_amount_due() -> None:
    text = (
        "Global Tech Solutions\n"
        "INV 2026-778\n"
        "Date: 2026-11-05\n"
        "Consulting Hours 5 100.00\n"
        "Subtotal 500.00 USD\n"
        "Sales Tax 40.00 USD\n"
        "Amount Due 540.00 USD\n"
    )
    result = extract_fields(text)
    assert result["merchant"] == "Global Tech Solutions"
    assert result["invoice_number"] == "2026-778"
    assert result["date"] == "2026-11-05"
    assert result["items"] == [{"name": "Consulting Hours", "quantity": 5.0, "price": 100.0}]
    assert result["subtotal"] == 500.0
    assert result["tax"] == 40.0
    assert result["total"] == 540.0

    # Ensure date/header words after Invoice are never mistaken for invoice numbers.
    no_id = "Invoice Date 2026-11-05\nBill To: Acme Ltd\n"
    assert extract_fields(no_id)["invoice_number"] is None


def test_indian_gst_cgst_sgst_bill_to_and_trailing_notes() -> None:
    text = (
        "TAX INVOICE\n"
        "Seller Address: 12 MG Road, Surat\n"
        "GSTIN: 24ABCDE1234F1Z5\n"
        "Phone: 9876543210\n"
        "Bill To: Acme Pvt Ltd\n"
        "Sunrise Electronics\n"
        "Invoice No 2026/0099\n"
        "Invoice Date 15-12-2026\n"
        "Subtotal: Rs. 1,000.00   Paid via UPI\n"
        "CGST 9%: 90.00   Included\n"
        "SGST 9%: 90.00   Included\n"
        "Grand Total: Rs. 1,180.00   Thank you\n"
    )
    result = extract_fields(text)
    assert result["merchant"] == "Sunrise Electronics"
    assert result["invoice_number"] == "2026/0099"
    assert result["date"] == "2026-12-15"
    assert result["subtotal"] == 1000.0
    assert result["tax"] == 180.0
    assert result["total"] == 1180.0


def test_normalizes_nbsp_and_soft_hyphens_from_pdf_text() -> None:
    text = (
        "Nordic\xa0Paper\xa0&\xa0Office\xa0Co.\n"
        "Invoice:\xa0NPO\xad2026\xad772\n"
        "Date:\xa02026\xad11\xad30\n"
        "Item\xa0Description\n"
        "Qty\n"
        "Amount\n"
        "A4\xa0Copy\xa0Paper\n"
        "4\n"
        "€96.00\n"
        "Subtotal\n"
        "€96.00\n"
        "VAT\xa0(18%)\n"
        "€17.28\n"
        "Grand\xa0Total\n"
        "€113.28\n"
    )
    result = extract_fields(text)
    assert result["merchant"] == "Nordic Paper & Office Co."
    assert result["invoice_number"] == "NPO-2026-772"
    assert result["date"] == "2026-11-30"
    assert result["items"] == [{"name": "A4 Copy Paper", "quantity": 4.0, "price": 96.0}]
    assert result["subtotal"] == 96.0
    assert result["tax"] == 17.28
    assert result["total"] == 113.28


def test_bbox_row_reconstruction_and_leading_qty_and_sku_cleanup() -> None:
    tokens = [
        OCRToken(text="CityCare Pharmacy", confidence=0.98, bbox=[[10, 10], [200, 10], [200, 30], [10, 30]]),
        OCRToken(text="Ref: CC-9914", confidence=0.95, bbox=[[10, 40], [140, 40], [140, 60], [10, 60]]),
        OCRToken(text="Rs. 240.00", confidence=0.96, bbox=[[300, 80], [380, 80], [380, 100], [300, 100]]),
        OCRToken(text="PH-104 Vitamin D3", confidence=0.94, bbox=[[10, 80], [200, 80], [200, 100], [10, 100]]),
        OCRToken(text="1", confidence=0.97, bbox=[[240, 80], [255, 80], [255, 100], [240, 100]]),
        OCRToken(text="2x Cappuccino", confidence=0.95, bbox=[[10, 115], [160, 115], [160, 135], [10, 135]]),
        OCRToken(text="7.60", confidence=0.95, bbox=[[300, 115], [360, 115], [360, 135], [300, 135]]),
        OCRToken(text="Total:", confidence=0.97, bbox=[[10, 150], [80, 150], [80, 170], [10, 170]]),
        OCRToken(text="Rs. 247.60", confidence=0.96, bbox=[[300, 150], [380, 150], [380, 170], [300, 170]]),
    ]
    ocr_result = OCRResult(page_number=1, raw_text="\n".join(t.text for t in tokens), tokens=tokens)
    result = extract_fields(ocr_result.raw_text, ocr_result=ocr_result)

    assert result["merchant"] == "CityCare Pharmacy"
    assert result["invoice_number"] == "CC-9914"
    assert result["items"] == [
        {"name": "Vitamin D3", "quantity": 1.0, "price": 240.0},
        {"name": "Cappuccino", "quantity": 2.0, "price": 7.6},
    ]
    assert result["total"] == 247.6


def test_multiline_description_and_diagnostics_for_ambiguous_values() -> None:
    text = (
        "Harbor Market\n"
        "Date: 04/05/2026\n"
        "Organic Cold Pressed\n"
        "Olive Oil\n"
        "2 x 15.00 30.00\n"
        "Total: 30.00\n"
        "Grand Total: 32.00\n"
    )
    extracted, diagnostics = extract_fields_with_diagnostics(text)
    assert set(extracted.keys()) == {
        "merchant", "invoice_number", "date", "items", "subtotal", "tax", "total"
    }
    assert extracted["items"] == [
        {"name": "Organic Cold Pressed Olive Oil", "quantity": 2.0, "price": 30.0}
    ]
    # Strong label 'Grand Total' wins over generic 'Total'.
    assert extracted["total"] == 32.0
    assert any("Ambiguous date" in note for note in diagnostics)
    assert any("Ambiguous 'total'" in note for note in diagnostics)
    assert any("Missing 'invoice_number'" in note for note in diagnostics)


def test_tilted_table_row_reconstruction_and_compact_vat_label() -> None:
    import math

    angle = math.radians(8.0)
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    def _rot_tok(text: str, x0: float, y0: float, x1: float, y1: float) -> OCRToken:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        rot = [[x * cos_a - y * sin_a, x * sin_a + y * cos_a] for x, y in pts]
        return OCRToken(text=text, confidence=0.98, bbox=rot)

    tokens = [
        _rot_tok("Atlas Tool & Garden", 80, 40, 420, 62),
        _rot_tok("Bill No: ATG-3142", 80, 80, 290, 100),
        _rot_tok("CODE", 80, 120, 150, 138),
        _rot_tok("DESCRIPTION", 200, 120, 340, 138),
        _rot_tok("PRICE", 700, 120, 770, 138),
        _rot_tok("AT-07", 80, 155, 145, 173),
        _rot_tok("Pruning Shears", 200, 155, 380, 173),
        _rot_tok("1", 560, 155, 580, 173),
        _rot_tok("24.00", 700, 155, 770, 173),
        _rot_tok("AT-19", 80, 190, 145, 208),
        _rot_tok("Garden Gloves Pair", 200, 190, 420, 208),
        _rot_tok("2", 560, 190, 580, 208),
        _rot_tok("16.00", 700, 190, 770, 208),
        _rot_tok("AT-44", 80, 225, 145, 243),
        _rot_tok("Soil Moisture Meter", 200, 225, 420, 243),
        _rot_tok("1", 560, 225, 580, 243),
        _rot_tok("18.50", 700, 225, 770, 243),
        _rot_tok("AT-61", 80, 260, 145, 278),
        _rot_tok("Plant Food 1kg", 200, 260, 380, 278),
        _rot_tok("1", 560, 260, 580, 278),
        _rot_tok("11.50", 700, 260, 770, 278),
        _rot_tok("AT-73", 80, 295, 145, 313),
        _rot_tok("Watering Nozzle", 200, 295, 380, 313),
        _rot_tok("1", 560, 295, 580, 313),
        _rot_tok("14.00", 700, 295, 770, 313),
        _rot_tok("Subtotal:", 480, 340, 590, 358),
        _rot_tok("84.00", 700, 340, 770, 358),
        _rot_tok("VAT20%", 480, 375, 590, 393),
        _rot_tok("16.80", 700, 375, 770, 393),
        _rot_tok("Total:", 480, 410, 570, 428),
        _rot_tok("100.80", 700, 410, 775, 428),
    ]
    ocr_result = OCRResult(
        page_number=1, raw_text="\n".join(t.text for t in tokens), tokens=tokens
    )
    result = extract_fields(ocr_result.raw_text, ocr_result=ocr_result)

    assert result["merchant"] == "Atlas Tool & Garden"
    assert result["invoice_number"] == "ATG-3142"
    assert result["date"] is None
    assert result["items"] == [
        {"name": "Pruning Shears", "quantity": 1.0, "price": 24.0},
        {"name": "Garden Gloves Pair", "quantity": 2.0, "price": 16.0},
        {"name": "Soil Moisture Meter", "quantity": 1.0, "price": 18.5},
        {"name": "Plant Food 1kg", "quantity": 1.0, "price": 11.5},
        {"name": "Watering Nozzle", "quantity": 1.0, "price": 14.0},
    ]
    assert result["subtotal"] == 84.0
    assert result["tax"] == 16.8
    assert result["total"] == 100.8


def test_bill_ocr_variant_and_lowercase_euro_misread_and_invalid_subtotal() -> None:
    text = (
        "Atlas Tool & Garden\n"
        "Bi11 No: ATG-3142\n"
        "AT-07  Pruning Shears  1  24.00\n"
        "AT-19  Garden Gloves Pair  2  e16.00\n"
        "AT-61  Plant Food 1kg  1  e11.50\n"
        "Subtotal:  -684.00\n"
        "VAT (20%):  e16.80\n"
        "Total:  E100.80\n"
    )
    result = extract_fields(text)

    assert result["invoice_number"] == "ATG-3142"
    assert result["items"] == [
        {"name": "Pruning Shears", "quantity": 1.0, "price": 24.0},
        {"name": "Garden Gloves Pair", "quantity": 2.0, "price": 16.0},
        {"name": "Plant Food 1kg", "quantity": 1.0, "price": 11.5},
    ]
    # Negative/corrupted OCR subtotal is safely left as None rather than guessed.
    assert result["subtotal"] is None
    assert result["tax"] == 16.8
    assert result["total"] == 100.8
