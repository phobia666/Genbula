"""Deterministic generator for VeriDoc's 24 fictional invoices and receipts (M3-01).

Generates 8 clean, 8 noisy, and 8 difficult synthetic samples under
``data/raw/{clean,noisy,difficult}/`` using only packages already listed in
``requirements.txt`` (Pillow, NumPy, OpenCV, PyMuPDF).

Safety:
- Contains exclusively fictional merchants, addresses, phone numbers, and IDs.
- Refuses to overwrite any existing file in ``data/raw/``.
- Does not create files in ``data/ground_truth/`` (handled separately in M3-02).

Usage:
    python scripts/generate_dataset.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SEED = 20261221
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
WINDOWS_FONTS_DIR = Path("C:/Windows/Fonts")


@dataclass(frozen=True)
class SampleItem:
    """Single fictional line item printed on a generated document."""

    name: str
    quantity: float
    price: float
    sku: Optional[str] = None


@dataclass(frozen=True)
class SampleSpec:
    """Specification describing one fictional invoice or receipt image/PDF."""

    category: str
    filename: str
    layout: str
    currency: str
    merchant: Optional[str]
    address: Optional[str]
    phone: Optional[str]
    invoice_label: str
    invoice_number: Optional[str]
    date_str: Optional[str]
    items: list[SampleItem] = field(default_factory=list)
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    tax_label: str = "Tax"
    total: Optional[float] = None
    note: Optional[str] = None
    degradation: Optional[str] = None
    is_pdf: bool = False
    is_scanned_pdf: bool = False
    jpeg_quality: int = 48


def _load_font(filename: str, size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType font from Windows Fonts with a clear error if missing."""
    font_path = WINDOWS_FONTS_DIR / filename
    if not font_path.exists():
        raise FileNotFoundError(
            f"Required font not found: {font_path}. "
            "Run on Windows with standard fonts installed."
        )
    return ImageFont.truetype(str(font_path), size=size)


def _format_money(amount: float, currency: str) -> str:
    """Format a monetary amount with its currency symbol/prefix."""
    if currency == "Rs.":
        return f"Rs. {amount:,.2f}"
    return f"{currency}{amount:,.2f}"


def _format_qty(qty: float) -> str:
    """Format integer quantities without trailing .0 and fractional cleanly."""
    if abs(qty - round(qty)) < 1e-9:
        return str(int(round(qty)))
    return f"{qty:.2f}"


def _build_samples() -> list[SampleSpec]:
    """Return the fixed list of 24 fictional invoices and receipts."""
    return [
        # --- CLEAN (8: 6 PNG, 2 vector PDF) ---
        SampleSpec(
            category="clean",
            filename="clean_01_freshmart.png",
            layout="thermal",
            currency="$",
            merchant="FreshMart Neighborhood Grocery",
            address="124 Maple Ridge Ave, Brookhaven",
            phone="555-0142",
            invoice_label="Receipt No.",
            invoice_number="FM-2026-0101",
            date_str="2026-12-10",
            items=[
                SampleItem("Whole Milk 1L", 2, 7.00),
                SampleItem("Sourdough Loaf", 1, 5.50),
                SampleItem("Free-Range Eggs 12pk", 1, 6.25),
                SampleItem("Organic Apples", 3, 4.50),
            ],
            subtotal=23.25,
            tax=1.86,
            tax_label="Sales Tax (8%)",
            total=25.11,
            note="Thank you for shopping at FreshMart!",
        ),
        SampleSpec(
            category="clean",
            filename="clean_02_greenleaf.png",
            layout="retail",
            currency="\u20b9",
            merchant="GreenLeaf Organics Store",
            address="42 Gardenia Plaza, Sector 14, Fictional City",
            phone="555-0198",
            invoice_label="Invoice No:",
            invoice_number="GL-2026-0204",
            date_str="24/11/2026",
            items=[
                SampleItem("Basmati Rice 5kg", 1, 540.00),
                SampleItem("Cold-Pressed Olive Oil", 1, 480.00),
                SampleItem("Almonds Roasted 250g", 2, 420.00),
                SampleItem("Green Tea Tin 100g", 1, 210.00),
            ],
            subtotal=1650.00,
            tax=82.50,
            tax_label="Tax (5%)",
            total=1732.50,
            note="Goods sold are eligible for exchange within 7 days.",
        ),
        SampleSpec(
            category="clean",
            filename="clean_03_bistro_luna.png",
            layout="cafe",
            currency="\u20ac",
            merchant="Bistro Luna Cafe",
            address="18 Harbor Walk, Westbay",
            phone="555-0117",
            invoice_label="Bill No:",
            invoice_number="BL-0482",
            date_str="18-Nov-2026",
            items=[
                SampleItem("Cappuccino", 2, 7.60),
                SampleItem("Almond Croissant", 2, 6.80),
                SampleItem("Avocado Toast", 1, 9.50),
                SampleItem("Sparkling Water", 1, 2.90),
            ],
            subtotal=26.80,
            tax=None,
            total=26.80,
            note="Tax-exempt educational voucher applied.",
        ),
        SampleSpec(
            category="clean",
            filename="clean_04_apex_books.png",
            layout="corporate",
            currency="$",
            merchant="Apex Academic Books",
            address="710 Campus Parkway, Northside",
            phone="555-0174",
            invoice_label="INV #",
            invoice_number=None,
            date_str="Dec 05, 2026",
            items=[
                SampleItem("Linear Algebra Workbook", 2, 48.00),
                SampleItem("Graph Paper Notebook A4", 3, 18.00),
                SampleItem("Archival Ink Pen Set", 1, 14.50),
            ],
            subtotal=80.50,
            tax=6.44,
            tax_label="Tax (8%)",
            total=86.94,
            note="No invoice number printed on counter copy.",
        ),
        SampleSpec(
            category="clean",
            filename="clean_05_city_pharma.png",
            layout="pharmacy",
            currency="Rs.",
            merchant="CityCare Pharmacy",
            address="9 Wellness Lane, Midtown",
            phone="555-0163",
            invoice_label="Ref:",
            invoice_number="CC-9914",
            date_str="14.10.2026",
            items=[
                SampleItem("Vitamin D3 Tablets", 1, 240.00, sku="PH-104"),
                SampleItem("Antiseptic Solution 100ml", 2, 170.00, sku="PH-219"),
                SampleItem("Digital Thermometer", 1, 320.00, sku="PH-308"),
                SampleItem("Bandage Roll Pack", 3, 120.00, sku="PH-412"),
            ],
            subtotal=None,
            tax=42.50,
            tax_label="GST (5%)",
            total=892.50,
            note="Keep receipt for prescription records.",
        ),
        SampleSpec(
            category="clean",
            filename="clean_06_brew_corner.png",
            layout="cafe",
            currency="$",
            merchant="Brew Corner Roasters",
            address="55 Cedar Street, Riverview",
            phone="555-0129",
            invoice_label="Order ID:",
            invoice_number="BC-3310",
            date_str="09 Oct 2026",
            items=[
                SampleItem("Pour-Over Coffee", 2, 9.00),
                SampleItem("Blueberry Muffin", 1, 4.50),
                SampleItem("Cold Brew Bottle", 1, 5.00),
            ],
            subtotal=18.50,
            tax=1.48,
            tax_label="Tax (8%)",
            total=19.00,
            note="Loyalty rounding applied (-$0.98).",
        ),
        SampleSpec(
            category="clean",
            filename="clean_07_corporate.pdf",
            layout="corporate",
            currency="\u20ac",
            merchant="Nordic Paper & Office Co.",
            address="210 Commerce Park, East District",
            phone="555-0181",
            invoice_label="Invoice:",
            invoice_number="NPO-2026-772",
            date_str="2026-11-30",
            items=[
                SampleItem("A4 Copy Paper Box (5 reams)", 4, 96.00),
                SampleItem("Laser Toner Cartridge Black", 1, 68.50),
                SampleItem("Ergonomic Mouse Pad", 3, 27.00),
                SampleItem("Manila File Folders (50pk)", 2, 19.00),
                SampleItem("Whiteboard Marker Pack", 2, 15.50),
            ],
            subtotal=226.00,
            tax=40.68,
            tax_label="VAT (18%)",
            total=266.68,
            note="Payment terms: Net 15 days. Fictional sample PDF.",
            is_pdf=True,
        ),
        SampleSpec(
            category="clean",
            filename="clean_08_wholesale.pdf",
            layout="wholesale",
            currency="\u20b9",
            merchant="Sunrise Wholesale Traders",
            address="88 Freight Market Rd, Industrial Zone",
            phone="555-0155",
            invoice_label="Invoice No:",
            invoice_number="SWT-2026-1408",
            date_str="03-Dec-2026",
            items=[
                SampleItem("Wheat Flour 10kg Bag", 2, 860.00),
                SampleItem("Refined Sugar 5kg Pack", 3, 690.00),
                SampleItem("Sunflower Oil 1L Carton", 4, 620.00),
                SampleItem("Toor Dal 2kg Pack", 2, 540.00),
                SampleItem("Iodized Salt 1kg Pack", 10, 280.00),
                SampleItem("Black Pepper Whole 250g", 2, 410.00),
                SampleItem("Instant Noodles Box", 1, 350.00),
                SampleItem("Paper Carry Bags (100pk)", 3, 450.00),
            ],
            subtotal=4200.00,
            tax=210.00,
            tax_label="Tax (5%)",
            total=4410.00,
            note="Fictional wholesale invoice generated for testing.",
            is_pdf=True,
        ),
        # --- NOISY (8: 5 PNG, 2 JPG, 1 scanned PDF) ---
        SampleSpec(
            category="noisy",
            filename="noisy_01_bakery.png",
            layout="thermal",
            currency="$",
            merchant="Golden Crust Bakery",
            address="31 Birch Street, Lakeside",
            phone="555-0104",
            invoice_label="Receipt No.",
            invoice_number="GC-2026-082",
            date_str="2026-10-22",
            items=[
                SampleItem("Multigrain Bread", 2, 8.50),
                SampleItem("Cinnamon Roll", 3, 9.75),
                SampleItem("Lemon Tart Slice", 1, 4.25),
                SampleItem("Hot Chocolate", 1, 3.50),
            ],
            subtotal=26.00,
            tax=2.08,
            tax_label="Tax (8%)",
            total=28.08,
            note="Freshly baked daily.",
            degradation="noisy_tilt_grain",
        ),
        SampleSpec(
            category="noisy",
            filename="noisy_02_spice_mart.png",
            layout="retail",
            currency="\u20b9",
            merchant="SpiceRoute Provision Mart",
            address="16 Market Square, Old Town",
            phone="555-0133",
            invoice_label="Invoice No:",
            invoice_number=None,
            date_str="19/09/2026",
            items=[
                SampleItem("Coriander Powder 500g", 2, 190.00),
                SampleItem("Turmeric Powder 250g", 2, 140.00),
                SampleItem("Mustard Oil 1L", 1, 215.00),
                SampleItem("Chickpeas 1kg", 2, 230.00),
            ],
            subtotal=775.00,
            tax=38.75,
            tax_label="Tax (5%)",
            total=813.75,
            note="Duplicate cash memo copy.",
            degradation="noisy_shadow_speckle",
        ),
        SampleSpec(
            category="noisy",
            filename="noisy_03_euro_cafe.png",
            layout="cafe",
            currency="\u20ac",
            merchant="Cafe Meridian",
            address="7 Station Plaza, Central",
            phone="555-0170",
            invoice_label="Bill No:",
            invoice_number="CM-519",
            date_str="07-Oct-2026",
            items=[
                SampleItem("Espresso Double", 2, 6.40),
                SampleItem("Panini Caprese", 1, 7.80),
                SampleItem("Orange Juice Fresh", 2, 7.00),
            ],
            subtotal=21.20,
            tax=None,
            total=21.20,
            note="Service included.",
            degradation="noisy_blur_lowcontrast",
        ),
        SampleSpec(
            category="noisy",
            filename="noisy_04_tech_gear.png",
            layout="corporate",
            currency="$",
            merchant="PixelCraft Computer Supplies",
            address="902 Silicon Terrace, Tech Park",
            phone="555-0188",
            invoice_label="INV #",
            invoice_number="PC-4402",
            date_str="Nov 02, 2026",
            items=[
                SampleItem("USB-C Braided Cable 2m", 2, 28.00),
                SampleItem("Wireless Optical Mouse", 1, 34.50),
                SampleItem("Laptop Cleaning Kit", 1, 12.50),
                SampleItem("HDMI Adapter 4K", 1, 22.00),
            ],
            subtotal=None,
            tax=7.76,
            tax_label="Tax (8%)",
            total=104.76,
            note="1-year store warranty.",
            degradation="noisy_illumination",
        ),
        SampleSpec(
            category="noisy",
            filename="noisy_05_pharmacy.png",
            layout="pharmacy",
            currency="Rs.",
            merchant="MediTrust Chemists",
            address="103 Oakwood Avenue, Southgate",
            phone="555-0149",
            invoice_label="Ref:",
            invoice_number="MT-7710",
            date_str=None,
            items=[
                SampleItem("Electrolyte Sachet Box", 1, 150.00, sku="MT-11"),
                SampleItem("Cough Syrup 120ml", 1, 118.00, sku="MT-24"),
                SampleItem("Surgical Mask Pack 20s", 2, 160.00, sku="MT-56"),
                SampleItem("Hand Sanitizer 250ml", 1, 95.00, sku="MT-82"),
            ],
            subtotal=523.00,
            tax=26.15,
            tax_label="GST (5%)",
            total=549.15,
            note="Date stamp omitted on register slip.",
            degradation="noisy_paper_tilt",
        ),
        SampleSpec(
            category="noisy",
            filename="noisy_06_hardware.jpg",
            layout="pharmacy",
            currency="$",
            merchant="Pinewood Hardware Co.",
            address="450 Mill Road, Foundry District",
            phone="555-0191",
            invoice_label="Order ID:",
            invoice_number="PW-618",
            date_str="15 Sep 2026",
            items=[
                SampleItem("Wood Screws Box (100ct)", 2, 14.00, sku="HW-201"),
                SampleItem("Measuring Tape 5m", 1, 11.50, sku="HW-305"),
                SampleItem("Masking Tape Roll", 3, 12.00, sku="HW-412"),
                SampleItem("Utility Knife", 1, 8.75, sku="HW-509"),
                SampleItem("Sandpaper Assortment", 2, 9.50, sku="HW-618"),
            ],
            subtotal=55.75,
            tax=4.46,
            tax_label="Tax (8%)",
            total=60.21,
            note="Exchange valid with original slip.",
            degradation="noisy_jpg_shadow",
            jpeg_quality=45,
        ),
        SampleSpec(
            category="noisy",
            filename="noisy_07_diner.jpg",
            layout="cafe",
            currency="\u20ac",
            merchant="Harborview Diner",
            address="29 Pier Street, Bayfront",
            phone="555-0122",
            invoice_label="Bill No:",
            invoice_number="HV-903",
            date_str="2026-11-12",
            items=[
                SampleItem("Grilled Veg Sandwich", 2, 13.00),
                SampleItem("Tomato Basil Soup", 2, 10.50),
                SampleItem("Iced Lemon Tea", 2, 6.00),
            ],
            subtotal=29.50,
            tax=2.95,
            tax_label="VAT (10%)",
            total=32.45,
            note="We appreciate your visit!",
            degradation="noisy_warm_jpg",
            jpeg_quality=42,
        ),
        SampleSpec(
            category="noisy",
            filename="noisy_08_stationery.pdf",
            layout="retail",
            currency="\u20b9",
            merchant="Scholar Stationery House",
            address="61 University Road, Academic Enclave",
            phone="555-0166",
            invoice_label="Invoice:",
            invoice_number="SSH-2026-309",
            date_str="21/10/2026",
            items=[
                SampleItem("Spiral Notebook 200pg", 4, 340.00),
                SampleItem("Gel Pen Blue (Box of 10)", 2, 220.00),
                SampleItem("Highlighter Set 6-color", 1, 145.00),
                SampleItem("Sticky Notes Cube", 3, 180.00),
                SampleItem("Scientific Calculator Case", 1, 165.00),
            ],
            subtotal=1050.00,
            tax=126.00,
            tax_label="Tax (12%)",
            total=1176.00,
            note="Scanned invoice copy (no embedded text).",
            degradation="noisy_shadow_speckle",
            is_pdf=True,
            is_scanned_pdf=True,
        ),
        # --- DIFFICULT (8: 5 PNG, 3 JPG) ---
        SampleSpec(
            category="difficult",
            filename="difficult_01_thermal_fade.png",
            layout="thermal",
            currency="$",
            merchant="NightOwl Express Mart",
            address="804 Elm Boulevard, Eastside",
            phone="555-0112",
            invoice_label="Receipt No.",
            invoice_number="NO-2026-994",
            date_str="2026-09-14",
            items=[
                SampleItem("Mineral Water 1L", 3, 4.50),
                SampleItem("Trail Mix Pouch", 2, 7.80),
                SampleItem("Granola Bar Box", 1, 6.20),
                SampleItem("AA Batteries 4pk", 1, 5.50),
            ],
            subtotal=24.00,
            tax=1.92,
            tax_label="Tax (8%)",
            total=25.92,
            note="Thermal copy — store away from heat.",
            degradation="difficult_thermal_fade",
        ),
        SampleSpec(
            category="difficult",
            filename="difficult_02_shadow_fold.png",
            layout="retail",
            currency="\u20b9",
            merchant="Evergreen Home Needs",
            address="12 Banyan Circle, Suburban Park",
            phone="555-0177",
            invoice_label="Invoice No:",
            invoice_number=None,
            date_str="17/08/2026",
            items=[
                SampleItem("Steel Lunch Box 3-Tier", 1, 620.00),
                SampleItem("Microfiber Cloth Pack", 2, 260.00),
                SampleItem("Dishwashing Liquid 750ml", 1, 185.00),
                SampleItem("Storage Jars Set of 4", 1, 490.00),
                SampleItem("Cotton Kitchen Towel", 3, 245.00),
            ],
            subtotal=1800.00,
            tax=90.00,
            tax_label="Tax (5%)",
            total=1890.00,
            note="Cash purchase receipt.",
            degradation="difficult_fold_shadow",
        ),
        SampleSpec(
            category="difficult",
            filename="difficult_03_no_merchant.png",
            layout="summary",
            currency="\u20ac",
            merchant=None,
            address=None,
            phone=None,
            invoice_label="Ref:",
            invoice_number="PAY-8821",
            date_str="22-Sep-2026",
            items=[],
            subtotal=150.00,
            tax=30.00,
            tax_label="VAT (20%)",
            total=180.00,
            note="Merchant header cropped off. Payment summary only.",
            degradation="difficult_vignette_grain",
        ),
        SampleSpec(
            category="difficult",
            filename="difficult_04_summary_slip.png",
            layout="summary",
            currency="$",
            merchant="Clearwater Courier Services",
            address="505 Depot Avenue, Harbor Industrial",
            phone="555-0138",
            invoice_label="Order ID:",
            invoice_number="CW-2026-501",
            date_str="Aug 29, 2026",
            items=[],
            subtotal=None,
            tax=None,
            total=342.50,
            note="Consolidated freight charge — itemized sheet separate.",
            degradation="difficult_paper_blur",
        ),
        SampleSpec(
            category="difficult",
            filename="difficult_05_dense_table.png",
            layout="wholesale",
            currency="Rs.",
            merchant="Valley Bulk Supply Depot",
            address="240 Ring Road, Warehouse Block C",
            phone="555-0195",
            invoice_label="INV #",
            invoice_number="VB-2026-6620",
            date_str="06.11.2026",
            items=[
                SampleItem("A4 Notepad 100pg", 5, 275.00),
                SampleItem("Ballpoint Pen Pack", 4, 240.00),
                SampleItem("Binder Clips Medium", 3, 135.00),
                SampleItem("Thermal Paper Roll 80mm", 6, 480.00),
                SampleItem("Shipping Labels 500s", 2, 390.00),
                SampleItem("Bubble Wrap Roll 10m", 1, 310.00),
                SampleItem("Brown Packing Tape", 4, 220.00),
                SampleItem("Permanent Marker Black", 3, 150.00),
                SampleItem("Envelope Kraft A5 Pack", 2, 180.00),
            ],
            subtotal=2380.00,
            tax=285.60,
            tax_label="GST (12%)",
            total=2665.60,
            note="Dense table sample — verify all 9 items.",
            degradation="difficult_dense_fade",
        ),
        SampleSpec(
            category="difficult",
            filename="difficult_06_creased.jpg",
            layout="pharmacy",
            currency="\u20ac",
            merchant="Atlas Tool & Garden",
            address="77 Quarry Road, Meadowvale",
            phone="555-0151",
            invoice_label="Bill No:",
            invoice_number="ATG-3142",
            date_str=None,
            items=[
                SampleItem("Pruning Shears", 1, 24.00, sku="AT-07"),
                SampleItem("Garden Gloves Pair", 2, 16.00, sku="AT-19"),
                SampleItem("Soil Moisture Meter", 1, 18.50, sku="AT-44"),
                SampleItem("Plant Food 1kg", 1, 11.50, sku="AT-61"),
                SampleItem("Watering Nozzle", 1, 14.00, sku="AT-73"),
            ],
            subtotal=84.00,
            tax=16.80,
            tax_label="VAT (20%)",
            total=100.80,
            note="Date missing on folded duplicate.",
            degradation="difficult_creased",
            jpeg_quality=48,
        ),
        SampleSpec(
            category="difficult",
            filename="difficult_07_perspective.jpg",
            layout="corporate",
            currency="$",
            merchant="BlueRidge Lighting Studio",
            address="312 Artisan Lane, West Quarter",
            phone="555-0126",
            invoice_label="Invoice:",
            invoice_number="BRL-2026-845",
            date_str="2026-10-03",
            items=[
                SampleItem("LED Desk Lamp Matte", 1, 64.00),
                SampleItem("Warm White Bulb E27", 4, 28.00),
                SampleItem("Braided Fabric Cord 3m", 2, 19.00),
                SampleItem("Smart Plug Mini", 2, 36.00),
                SampleItem("Wall Dimmer Switch", 1, 23.00),
            ],
            subtotal=170.00,
            tax=None,
            total=170.00,
            note="Tax-exempt trade resale.",
            degradation="difficult_perspective",
            jpeg_quality=50,
        ),
        SampleSpec(
            category="difficult",
            filename="difficult_08_low_ink.jpg",
            layout="retail",
            currency="\u20b9",
            merchant="Hillcrest General Emporium",
            address="19 Terrace Avenue, Ridgeview",
            phone="555-0183",
            invoice_label="Receipt No.",
            invoice_number="HGE-4209",
            date_str="29/11/2026",
            items=[
                SampleItem("Ceramic Mug Set (2)", 1, 360.00),
                SampleItem("Stainless Kettle 1.5L", 1, 780.00),
                SampleItem("Table Coasters (6pc)", 1, 210.00),
                SampleItem("Kitchen Timer Digital", 1, 290.00),
                SampleItem("Silicon Spatula", 2, 240.00),
                SampleItem("Napkin Holder Wood", 1, 170.00),
            ],
            subtotal=None,
            tax=102.50,
            tax_label="Tax (5%)",
            total=2152.50,
            note="Low-ink printout sample.",
            degradation="difficult_low_ink",
            jpeg_quality=50,
        ),
    ]


def _draw_right(draw: ImageDraw.ImageDraw, x_right: int, y: int, text: str,
                font: ImageFont.FreeTypeFont, fill: tuple[int, int, int]) -> None:
    """Draw right-aligned text ending at x_right."""
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    draw.text((x_right - width, y), text, font=font, fill=fill)


def _draw_center(draw: ImageDraw.ImageDraw, center_x: int, y: int, text: str,
                 font: ImageFont.FreeTypeFont, fill: tuple[int, int, int]) -> None:
    """Draw horizontally centered text."""
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    draw.text((center_x - width // 2, y), text, font=font, fill=fill)


def _render_thermal(spec: SampleSpec) -> Image.Image:
    """Render a narrow monospace thermal receipt."""
    width = 620
    margin = 40
    height = 760 + len(spec.items) * 44
    img = Image.new("RGB", (width, height), (252, 252, 250))
    draw = ImageDraw.Draw(img)
    ink = (25, 25, 28)
    muted = (85, 85, 92)

    f_title = _load_font("consolab.ttf", 26)
    f_body = _load_font("consola.ttf", 21)
    f_bold = _load_font("consolab.ttf", 23)
    f_small = _load_font("consola.ttf", 18)

    y = 42
    if spec.merchant:
        _draw_center(draw, width // 2, y, spec.merchant.upper(), f_title, ink)
        y += 38
    if spec.address:
        _draw_center(draw, width // 2, y, spec.address, f_small, muted)
        y += 26
    if spec.phone:
        _draw_center(draw, width // 2, y, f"Tel: {spec.phone}", f_small, muted)
        y += 28

    y += 10
    rule = "-" * 42
    _draw_center(draw, width // 2, y, rule, f_body, muted)
    y += 32

    if spec.invoice_number:
        draw.text((margin, y), f"{spec.invoice_label} {spec.invoice_number}", font=f_body, fill=ink)
        y += 30
    if spec.date_str:
        draw.text((margin, y), f"Date: {spec.date_str}", font=f_body, fill=ink)
        y += 30

    _draw_center(draw, width // 2, y, rule, f_body, muted)
    y += 30
    draw.text((margin, y), "ITEM", font=f_bold, fill=ink)
    draw.text((margin + 315, y), "QTY", font=f_bold, fill=ink)
    _draw_right(draw, width - margin, y, "PRICE", f_bold, ink)
    y += 34

    for item in spec.items:
        draw.text((margin, y), item.name[:24], font=f_body, fill=ink)
        draw.text((margin + 322, y), _format_qty(item.quantity), font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(item.price, spec.currency), f_body, ink)
        y += 38

    y += 8
    _draw_center(draw, width // 2, y, rule, f_body, muted)
    y += 32

    if spec.subtotal is not None:
        draw.text((margin, y), "Subtotal", font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.subtotal, spec.currency),
                    f_body, ink)
        y += 34
    if spec.tax is not None:
        draw.text((margin, y), spec.tax_label, font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.tax, spec.currency), f_body, ink)
        y += 34

    y += 6
    _draw_center(draw, width // 2, y, "=" * 42, f_body, ink)
    y += 30
    if spec.total is not None:
        draw.text((margin, y), "TOTAL", font=f_title, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.total, spec.currency), f_title, ink)
        y += 46

    if spec.note:
        y += 18
        _draw_center(draw, width // 2, y, spec.note, f_small, muted)
        y += 28

    return img.crop((0, 0, width, min(height, y + 45)))


def _render_retail(spec: SampleSpec) -> Image.Image:
    """Render a standard retail invoice with bordered table and summary box."""
    width = 1000
    height = 760 + len(spec.items) * 56
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    ink = (28, 32, 40)
    accent = (34, 82, 128)
    border = (180, 188, 200)
    tint = (242, 246, 252)

    f_title = _load_font("arialbd.ttf", 34)
    f_sub = _load_font("arial.ttf", 20)
    f_head = _load_font("arialbd.ttf", 22)
    f_body = _load_font("arial.ttf", 22)
    f_total = _load_font("arialbd.ttf", 28)

    margin = 60
    draw.rectangle((0, 0, width, 16), fill=accent)

    y = 46
    draw.ellipse((margin, y + 2, margin + 52, y + 54), fill=accent)
    _draw_center(draw, margin + 26, y + 10, (spec.merchant or "V")[0].upper(), f_title,
                 (255, 255, 255))
    if spec.merchant:
        draw.text((margin + 72, y), spec.merchant, font=f_title, fill=ink)
    y += 44
    if spec.address:
        draw.text((margin + 72, y), spec.address, font=f_sub, fill=(90, 96, 108))
        y += 28
    if spec.phone:
        draw.text((margin + 72, y), f"Phone: {spec.phone}", font=f_sub, fill=(90, 96, 108))
        y += 28

    _draw_right(draw, width - margin, 52, "INVOICE", f_title, accent)
    y = max(y + 24, 170)
    draw.line((margin, y, width - margin, y), fill=accent, width=2)
    y += 22

    if spec.invoice_number:
        draw.text((margin, y), f"{spec.invoice_label} {spec.invoice_number}", font=f_head, fill=ink)
    if spec.date_str:
        _draw_right(draw, width - margin, y, f"Date: {spec.date_str}", f_head, ink)
    y += 48

    # Table header
    table_top = y
    draw.rectangle((margin, y, width - margin, y + 48), fill=accent)
    draw.text((margin + 18, y + 11), "Item Description", font=f_head, fill=(255, 255, 255))
    draw.text((margin + 540, y + 11), "Qty", font=f_head, fill=(255, 255, 255))
    _draw_right(draw, width - margin - 20, y + 11, "Price", f_head, (255, 255, 255))
    y += 48

    for idx, item in enumerate(spec.items):
        row_bg = tint if idx % 2 == 1 else (255, 255, 255)
        draw.rectangle((margin, y, width - margin, y + 50), fill=row_bg, outline=border, width=1)
        draw.text((margin + 18, y + 12), item.name, font=f_body, fill=ink)
        draw.text((margin + 548, y + 12), _format_qty(item.quantity), font=f_body, fill=ink)
        _draw_right(draw, width - margin - 20, y + 12,
                    _format_money(item.price, spec.currency), f_body, ink)
        y += 50

    draw.rectangle((margin, table_top, width - margin, y), outline=accent, width=2)
    y += 28

    # Summary box
    box_left = width - margin - 380
    box_top = y
    lines: list[tuple[str, str, bool]] = []
    if spec.subtotal is not None:
        lines.append(("Subtotal", _format_money(spec.subtotal, spec.currency), False))
    if spec.tax is not None:
        lines.append((spec.tax_label, _format_money(spec.tax, spec.currency), False))
    if spec.total is not None:
        lines.append(("Total", _format_money(spec.total, spec.currency), True))

    box_height = 24 + len(lines) * 44 + 12
    draw.rectangle((box_left, box_top, width - margin, box_top + box_height),
                   fill=tint, outline=border, width=2)
    sy = box_top + 18
    for label, val, is_total in lines:
        if is_total:
            draw.line((box_left + 16, sy - 6, width - margin - 16, sy - 6), fill=accent, width=2)
            draw.text((box_left + 20, sy + 2), label, font=f_total, fill=accent)
            _draw_right(draw, width - margin - 20, sy + 2, val, f_total, accent)
            sy += 48
        else:
            draw.text((box_left + 20, sy), label, font=f_body, fill=ink)
            _draw_right(draw, width - margin - 20, sy, val, f_body, ink)
            sy += 40

    y = box_top + box_height + 34
    if spec.note:
        draw.text((margin, y), f"Note: {spec.note}", font=f_sub, fill=(90, 96, 108))
        y += 30

    return img.crop((0, 0, width, min(height, y + 44)))


def _render_corporate(spec: SampleSpec) -> Image.Image:
    """Render a two-column B2B/corporate invoice."""
    width = 1040
    height = 760 + len(spec.items) * 52
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    ink = (26, 30, 36)
    muted = (92, 98, 108)
    line_col = (200, 206, 214)
    header_col = (44, 62, 80)

    f_brand = _load_font("timesbd.ttf", 36)
    f_h = _load_font("segoeui.ttf", 20)
    f_hb = _load_font("segoeuib.ttf", 21)
    f_body = _load_font("segoeui.ttf", 22)
    f_total = _load_font("segoeuib.ttf", 28)

    margin = 65
    y = 55
    if spec.merchant:
        draw.text((margin, y), spec.merchant, font=f_brand, fill=header_col)
    _draw_right(draw, width - margin, y + 2, "TAX INVOICE", f_brand, header_col)
    y += 48

    if spec.address:
        draw.text((margin, y), spec.address, font=f_h, fill=muted)
    if spec.invoice_number:
        _draw_right(draw, width - margin, y, f"{spec.invoice_label} {spec.invoice_number}",
                    f_hb, ink)
    y += 30
    if spec.phone:
        draw.text((margin, y), f"Tel: {spec.phone}", font=f_h, fill=muted)
    if spec.date_str:
        _draw_right(draw, width - margin, y, f"Date: {spec.date_str}", f_hb, ink)
    y += 46

    draw.line((margin, y, width - margin, y), fill=header_col, width=3)
    y += 28

    draw.text((margin + 10, y), "DESCRIPTION", font=f_hb, fill=header_col)
    draw.text((margin + 560, y), "QTY", font=f_hb, fill=header_col)
    _draw_right(draw, width - margin - 10, y, "AMOUNT", f_hb, header_col)
    y += 36
    draw.line((margin, y, width - margin, y), fill=line_col, width=2)
    y += 14

    for item in spec.items:
        draw.text((margin + 10, y), item.name, font=f_body, fill=ink)
        draw.text((margin + 568, y), _format_qty(item.quantity), font=f_body, fill=ink)
        _draw_right(draw, width - margin - 10, y,
                    _format_money(item.price, spec.currency), f_body, ink)
        y += 44
        draw.line((margin, y, width - margin, y), fill=line_col, width=1)
        y += 8

    y += 26
    rx = width - margin - 10
    lx = width - margin - 360
    if spec.subtotal is not None:
        draw.text((lx, y), "Subtotal", font=f_body, fill=muted)
        _draw_right(draw, rx, y, _format_money(spec.subtotal, spec.currency), f_body, ink)
        y += 38
    if spec.tax is not None:
        draw.text((lx, y), spec.tax_label, font=f_body, fill=muted)
        _draw_right(draw, rx, y, _format_money(spec.tax, spec.currency), f_body, ink)
        y += 38

    draw.line((lx, y + 4, rx, y + 4), fill=header_col, width=2)
    y += 16
    if spec.total is not None:
        draw.text((lx, y), "TOTAL", font=f_total, fill=header_col)
        _draw_right(draw, rx, y, _format_money(spec.total, spec.currency), f_total, header_col)
        y += 50

    if spec.note:
        y += 20
        draw.text((margin, y), spec.note, font=f_h, fill=muted)
        y += 30

    return img.crop((0, 0, width, min(height, y + 45)))


def _render_cafe(spec: SampleSpec) -> Image.Image:
    """Render a compact cafe/restaurant order ticket with '2x Item' lines."""
    width = 680
    height = 700 + len(spec.items) * 48
    img = Image.new("RGB", (width, height), (255, 253, 248))
    draw = ImageDraw.Draw(img)
    ink = (42, 34, 28)
    accent = (128, 74, 42)
    muted = (110, 96, 86)

    f_title = _load_font("tahomabd.ttf", 30)
    f_body = _load_font("tahoma.ttf", 22)
    f_bold = _load_font("tahomabd.ttf", 24)
    f_small = _load_font("tahoma.ttf", 19)

    margin = 48
    draw.rectangle((22, 22, width - 22, height - 22), outline=accent, width=2)

    y = 48
    if spec.merchant:
        _draw_center(draw, width // 2, y, spec.merchant, f_title, accent)
        y += 42
    if spec.address:
        _draw_center(draw, width // 2, y, spec.address, f_small, muted)
        y += 28
    if spec.phone:
        _draw_center(draw, width // 2, y, f"Phone: {spec.phone}", f_small, muted)
        y += 30

    y += 10
    draw.line((margin, y, width - margin, y), fill=accent, width=2)
    y += 20

    if spec.invoice_number:
        draw.text((margin, y), f"{spec.invoice_label} {spec.invoice_number}", font=f_body, fill=ink)
    if spec.date_str:
        _draw_right(draw, width - margin, y, spec.date_str, f_body, ink)
    y += 42

    for item in spec.items:
        label = f"{_format_qty(item.quantity)}x {item.name}"
        draw.text((margin, y), label, font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(item.price, spec.currency), f_body, ink)
        y += 42

    y += 12
    draw.line((margin, y, width - margin, y), fill=muted, width=1)
    y += 22

    if spec.subtotal is not None:
        draw.text((margin, y), "Subtotal", font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.subtotal, spec.currency),
                    f_body, ink)
        y += 36
    if spec.tax is not None:
        draw.text((margin, y), spec.tax_label, font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.tax, spec.currency), f_body, ink)
        y += 36

    y += 8
    draw.line((margin, y, width - margin, y), fill=accent, width=2)
    y += 16
    if spec.total is not None:
        draw.text((margin, y), "TOTAL DUE", font=f_title, fill=accent)
        _draw_right(draw, width - margin, y, _format_money(spec.total, spec.currency),
                    f_title, accent)
        y += 50

    if spec.note:
        y += 12
        _draw_center(draw, width // 2, y, spec.note, f_small, muted)
        y += 30

    # Re-crop and re-border cleanly
    final_h = y + 40
    cropped = img.crop((0, 0, width, min(height, final_h)))
    cdraw = ImageDraw.Draw(cropped)
    cdraw.rectangle((22, 22, width - 22, cropped.height - 22), outline=accent, width=2)
    return cropped


def _render_pharmacy(spec: SampleSpec) -> Image.Image:
    """Render a compact pharmacy/hardware slip with SKU codes."""
    width = 860
    height = 720 + len(spec.items) * 46
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    ink = (20, 24, 30)
    teal = (22, 108, 104)
    muted = (90, 96, 102)

    f_title = _load_font("courbd.ttf", 30)
    f_body = _load_font("cour.ttf", 21)
    f_bold = _load_font("courbd.ttf", 21)
    f_small = _load_font("cour.ttf", 18)

    margin = 48
    y = 44
    if spec.merchant:
        draw.text((margin, y), spec.merchant, font=f_title, fill=teal)
        y += 38
    if spec.address:
        draw.text((margin, y), spec.address, font=f_small, fill=muted)
        y += 26
    if spec.phone:
        draw.text((margin, y), f"Ph: {spec.phone}", font=f_small, fill=muted)
        y += 28

    draw.line((margin, y, width - margin, y), fill=teal, width=3)
    y += 18
    if spec.invoice_number:
        draw.text((margin, y), f"{spec.invoice_label} {spec.invoice_number}", font=f_bold, fill=ink)
    if spec.date_str:
        _draw_right(draw, width - margin, y, f"Date: {spec.date_str}", f_bold, ink)
    y += 38

    draw.line((margin, y, width - margin, y), fill=muted, width=1)
    y += 14
    draw.text((margin, y), "CODE", font=f_bold, fill=teal)
    draw.text((margin + 120, y), "DESCRIPTION", font=f_bold, fill=teal)
    draw.text((margin + 520, y), "QTY", font=f_bold, fill=teal)
    _draw_right(draw, width - margin, y, "PRICE", f_bold, teal)
    y += 30
    draw.line((margin, y, width - margin, y), fill=muted, width=1)
    y += 14

    for item in spec.items:
        code = item.sku or "---"
        draw.text((margin, y), code, font=f_body, fill=muted)
        draw.text((margin + 120, y), item.name[:28], font=f_body, fill=ink)
        draw.text((margin + 528, y), _format_qty(item.quantity), font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(item.price, spec.currency), f_body, ink)
        y += 40

    y += 10
    draw.line((margin, y, width - margin, y), fill=teal, width=2)
    y += 22

    if spec.subtotal is not None:
        draw.text((margin + 420, y), "Subtotal:", font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.subtotal, spec.currency),
                    f_body, ink)
        y += 34
    if spec.tax is not None:
        draw.text((margin + 420, y), f"{spec.tax_label}:", font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.tax, spec.currency), f_body, ink)
        y += 34
    if spec.total is not None:
        draw.text((margin + 420, y), "Total:", font=f_title, fill=teal)
        _draw_right(draw, width - margin, y, _format_money(spec.total, spec.currency),
                    f_title, teal)
        y += 48

    if spec.note:
        y += 14
        draw.text((margin, y), spec.note, font=f_small, fill=muted)
        y += 28

    return img.crop((0, 0, width, min(height, y + 40)))


def _render_wholesale(spec: SampleSpec) -> Image.Image:
    """Render a dense wholesale invoice with many line items."""
    width = 1060
    height = 700 + len(spec.items) * 44
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    ink = (22, 26, 32)
    slate = (52, 70, 92)
    alt = (240, 244, 248)
    border = (176, 184, 196)

    f_title = _load_font("arialbd.ttf", 32)
    f_sub = _load_font("arial.ttf", 19)
    f_head = _load_font("arialbd.ttf", 20)
    f_body = _load_font("arial.ttf", 20)
    f_total = _load_font("arialbd.ttf", 26)

    margin = 52
    y = 42
    if spec.merchant:
        draw.text((margin, y), spec.merchant, font=f_title, fill=slate)
    _draw_right(draw, width - margin, y + 2, "WHOLESALE INVOICE", f_head, slate)
    y += 40
    if spec.address:
        draw.text((margin, y), spec.address, font=f_sub, fill=(90, 96, 108))
    if spec.invoice_number:
        _draw_right(draw, width - margin, y, f"{spec.invoice_label} {spec.invoice_number}",
                    f_head, ink)
    y += 28
    if spec.phone:
        draw.text((margin, y), f"Tel: {spec.phone}", font=f_sub, fill=(90, 96, 108))
    if spec.date_str:
        _draw_right(draw, width - margin, y, f"Date: {spec.date_str}", f_head, ink)
    y += 38

    draw.rectangle((margin, y, width - margin, y + 40), fill=slate)
    draw.text((margin + 14, y + 9), "#", font=f_head, fill=(255, 255, 255))
    draw.text((margin + 60, y + 9), "Item", font=f_head, fill=(255, 255, 255))
    draw.text((margin + 600, y + 9), "Qty", font=f_head, fill=(255, 255, 255))
    _draw_right(draw, width - margin - 18, y + 9, "Amount", f_head, (255, 255, 255))
    y += 40

    for idx, item in enumerate(spec.items, start=1):
        bg = alt if idx % 2 == 0 else (255, 255, 255)
        draw.rectangle((margin, y, width - margin, y + 38), fill=bg, outline=border, width=1)
        draw.text((margin + 14, y + 8), str(idx), font=f_body, fill=(100, 106, 118))
        draw.text((margin + 60, y + 8), item.name, font=f_body, fill=ink)
        draw.text((margin + 608, y + 8), _format_qty(item.quantity), font=f_body, fill=ink)
        _draw_right(draw, width - margin - 18, y + 8,
                    _format_money(item.price, spec.currency), f_body, ink)
        y += 38

    y += 24
    lx = width - margin - 360
    rx = width - margin - 18
    if spec.subtotal is not None:
        draw.text((lx, y), "Subtotal", font=f_body, fill=ink)
        _draw_right(draw, rx, y, _format_money(spec.subtotal, spec.currency), f_body, ink)
        y += 34
    if spec.tax is not None:
        draw.text((lx, y), spec.tax_label, font=f_body, fill=ink)
        _draw_right(draw, rx, y, _format_money(spec.tax, spec.currency), f_body, ink)
        y += 34
    draw.line((lx, y + 4, rx, y + 4), fill=slate, width=2)
    y += 14
    if spec.total is not None:
        draw.text((lx, y), "Grand Total", font=f_total, fill=slate)
        _draw_right(draw, rx, y, _format_money(spec.total, spec.currency), f_total, slate)
        y += 44

    if spec.note:
        y += 12
        draw.text((margin, y), spec.note, font=f_sub, fill=(90, 96, 108))
        y += 28

    return img.crop((0, 0, width, min(height, y + 40)))


def _render_summary(spec: SampleSpec) -> Image.Image:
    """Render a summary payment slip without itemized line items."""
    width = 860
    height = 560
    img = Image.new("RGB", (width, height), (252, 251, 248))
    draw = ImageDraw.Draw(img)
    ink = (30, 32, 38)
    accent = (74, 62, 118)
    muted = (96, 96, 108)

    f_title = _load_font("segoeuib.ttf", 30)
    f_body = _load_font("segoeui.ttf", 23)
    f_bold = _load_font("segoeuib.ttf", 24)
    f_total = _load_font("segoeuib.ttf", 32)
    f_small = _load_font("segoeui.ttf", 19)

    margin = 58
    y = 48
    if spec.merchant:
        draw.text((margin, y), spec.merchant, font=f_title, fill=accent)
        y += 42
    else:
        # Intentionally leave top cropped area blank/minimal (missing merchant)
        draw.text((margin, y), "PAYMENT SUMMARY SLIP", font=f_bold, fill=muted)
        y += 38

    if spec.address:
        draw.text((margin, y), spec.address, font=f_small, fill=muted)
        y += 26
    if spec.phone:
        draw.text((margin, y), f"Contact: {spec.phone}", font=f_small, fill=muted)
        y += 28

    y += 10
    draw.line((margin, y, width - margin, y), fill=accent, width=2)
    y += 24

    if spec.invoice_number:
        draw.text((margin, y), f"{spec.invoice_label} {spec.invoice_number}", font=f_bold, fill=ink)
        y += 38
    if spec.date_str:
        draw.text((margin, y), f"Date: {spec.date_str}", font=f_body, fill=ink)
        y += 38

    y += 12
    draw.rectangle((margin, y, width - margin, y + 6), fill=(228, 224, 240))
    y += 26

    if spec.subtotal is not None:
        draw.text((margin, y), "Subtotal", font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.subtotal, spec.currency),
                    f_body, ink)
        y += 40
    if spec.tax is not None:
        draw.text((margin, y), spec.tax_label, font=f_body, fill=ink)
        _draw_right(draw, width - margin, y, _format_money(spec.tax, spec.currency), f_body, ink)
        y += 40
    if spec.total is not None:
        draw.text((margin, y), "TOTAL PAID", font=f_total, fill=accent)
        _draw_right(draw, width - margin, y, _format_money(spec.total, spec.currency),
                    f_total, accent)
        y += 54

    if spec.note:
        y += 14
        draw.text((margin, y), spec.note, font=f_small, fill=muted)
        y += 30

    return img.crop((0, 0, width, min(height, y + 44)))


def _render_base_image(spec: SampleSpec) -> Image.Image:
    """Dispatch rendering to the template matching spec.layout."""
    renderers = {
        "thermal": _render_thermal,
        "retail": _render_retail,
        "corporate": _render_corporate,
        "cafe": _render_cafe,
        "pharmacy": _render_pharmacy,
        "wholesale": _render_wholesale,
        "summary": _render_summary,
    }
    return renderers[spec.layout](spec)


def _rotate_with_border(img: np.ndarray, angle_deg: float,
                        border_color: tuple[int, int, int] = (232, 230, 224)) -> np.ndarray:
    """Rotate image without clipping corners using a subtle paper background."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a = abs(matrix[0, 0])
    sin_a = abs(matrix[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        img,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_color,
    )


def _add_gaussian_noise(img: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    """Add deterministic Gaussian sensor/scan noise."""
    noise = rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _apply_gradient_shadow(img: np.ndarray, direction: str = "diag",
                           strength: float = 0.25) -> np.ndarray:
    """Apply a gentle uneven-lighting shadow gradient while preserving legibility."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if direction == "diag":
        grad = (xx / max(w - 1, 1) + yy / max(h - 1, 1)) * 0.5
    elif direction == "horizontal":
        grad = xx / max(w - 1, 1)
    else:
        grad = yy / max(h - 1, 1)
    mask = 1.0 - strength * grad
    return np.clip(img.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def _apply_crease_line(img: np.ndarray, y_ratio: float = 0.48,
                       angle_deg: float = 0.0, depth: float = 0.24,
                       width_px: float = 28.0) -> np.ndarray:
    """Blend a realistic soft fold/crease shadow across the page."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.deg2rad(angle_deg)
    y0 = h * y_ratio
    dist = np.abs((yy - y0) * np.cos(rad) - (xx - w * 0.5) * np.sin(rad))
    shadow = 1.0 - depth * np.exp(-0.5 * (dist / width_px) ** 2)
    return np.clip(img.astype(np.float32) * shadow[..., None], 0, 255).astype(np.uint8)


def _apply_vignette(img: np.ndarray, strength: float = 0.22) -> np.ndarray:
    """Darken outer corners gently to mimic phone-camera capture."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / (w * 0.5)
    ny = (yy - h * 0.5) / (h * 0.5)
    radius_sq = np.clip((nx ** 2 + ny ** 2) / 2.0, 0.0, 1.0)
    mask = 1.0 - strength * radius_sq
    return np.clip(img.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def _apply_degradation(pil_img: Image.Image, kind: Optional[str],
                       rng: np.random.Generator) -> Image.Image:
    """Apply reproducible, human-readable synthetic scan degradations."""
    if kind is None:
        return pil_img

    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    if kind == "noisy_tilt_grain":
        img = _rotate_with_border(img, 4.2, (238, 236, 230))
        img = _apply_gradient_shadow(img, "vertical", 0.16)
        img = _add_gaussian_noise(img, rng, 7.0)
    elif kind == "noisy_shadow_speckle":
        img = _rotate_with_border(img, -3.8, (235, 233, 228))
        img = _apply_gradient_shadow(img, "diag", 0.20)
        img = _add_gaussian_noise(img, rng, 8.0)
    elif kind == "noisy_blur_lowcontrast":
        img = cv2.GaussianBlur(img, (3, 3), 0.7)
        img = np.clip(img.astype(np.float32) * 0.86 + 24.0, 0, 255).astype(np.uint8)
        img = _rotate_with_border(img, 5.0, (234, 234, 232))
    elif kind == "noisy_illumination":
        img = _rotate_with_border(img, -5.2, (232, 234, 236))
        img = _apply_gradient_shadow(img, "horizontal", 0.22)
        img = _add_gaussian_noise(img, rng, 6.0)
    elif kind == "noisy_paper_tilt":
        tint = np.array([232, 240, 244], dtype=np.float32) / 255.0
        img = np.clip(img.astype(np.float32) * tint, 0, 255).astype(np.uint8)
        img = _rotate_with_border(img, 3.5, (226, 232, 235))
        img = _add_gaussian_noise(img, rng, 7.0)
    elif kind == "noisy_jpg_shadow":
        img = _rotate_with_border(img, -4.5, (236, 235, 230))
        img = _apply_gradient_shadow(img, "diag", 0.22)
        img = _add_gaussian_noise(img, rng, 6.0)
    elif kind == "noisy_warm_jpg":
        warm = np.array([220, 238, 250], dtype=np.float32) / 255.0
        img = np.clip(img.astype(np.float32) * warm, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0.65)
        img = _rotate_with_border(img, 6.0, (218, 230, 240))
    elif kind == "difficult_thermal_fade":
        # Faint thermal print: lower contrast toward warm off-white, still crisp to read
        img = np.clip(img.astype(np.float32) * 0.62 + 88.0, 0, 255).astype(np.uint8)
        img = _rotate_with_border(img, 7.5, (232, 230, 224))
        img = _apply_gradient_shadow(img, "vertical", 0.18)
        img = _add_gaussian_noise(img, rng, 8.0)
    elif kind == "difficult_fold_shadow":
        img = _apply_crease_line(img, y_ratio=0.46, angle_deg=-10.0, depth=0.28, width_px=34.0)
        img = _apply_gradient_shadow(img, "diag", 0.22)
        img = _rotate_with_border(img, -6.8, (226, 224, 218))
        img = _add_gaussian_noise(img, rng, 8.0)
    elif kind == "difficult_vignette_grain":
        img = _rotate_with_border(img, 6.2, (224, 222, 218))
        img = _apply_vignette(img, 0.26)
        img = _add_gaussian_noise(img, rng, 9.5)
    elif kind == "difficult_paper_blur":
        tint = np.array([226, 232, 238], dtype=np.float32) / 255.0
        img = np.clip(img.astype(np.float32) * tint, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0.85)
        img = _rotate_with_border(img, -7.0, (220, 226, 230))
        img = _apply_gradient_shadow(img, "horizontal", 0.22)
        img = _add_gaussian_noise(img, rng, 8.5)
    elif kind == "difficult_dense_fade":
        img = np.clip(img.astype(np.float32) * 0.72 + 58.0, 0, 255).astype(np.uint8)
        img = _rotate_with_border(img, 5.8, (228, 228, 226))
        img = _apply_vignette(img, 0.22)
        img = _add_gaussian_noise(img, rng, 7.5)
    elif kind == "difficult_creased":
        img = _apply_crease_line(img, y_ratio=0.35, angle_deg=3.0, depth=0.26, width_px=26.0)
        img = _apply_crease_line(img, y_ratio=0.68, angle_deg=-5.0, depth=0.24, width_px=28.0)
        img = _rotate_with_border(img, -8.0, (224, 222, 216))
        img = _add_gaussian_noise(img, rng, 8.5)
    elif kind == "difficult_perspective":
        h, w = img.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([
            [w * 0.04, h * 0.02],
            [w * 0.96, h * 0.05],
            [w * 0.99, h * 0.97],
            [w * 0.01, h * 0.94],
        ])
        matrix = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(
            img,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(228, 226, 220),
        )
        img = _apply_gradient_shadow(img, "vertical", 0.24)
        img = _add_gaussian_noise(img, rng, 7.0)
    elif kind == "difficult_low_ink":
        img = np.clip(img.astype(np.float32) * 0.64 + 78.0, 0, 255).astype(np.uint8)
        img = _apply_gradient_shadow(img, "diag", 0.26)
        img = _rotate_with_border(img, 8.2, (224, 222, 216))
        img = _add_gaussian_noise(img, rng, 8.5)
    else:
        raise ValueError(f"Unknown degradation preset: {kind}")

    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _save_vector_pdf(spec: SampleSpec, out_path: Path) -> None:
    """Create a crisp vector-text PDF using embedded Windows TrueType fonts."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 portrait
    font_reg = str(WINDOWS_FONTS_DIR / "arial.ttf")
    font_bold = str(WINDOWS_FONTS_DIR / "arialbd.ttf")

    def draw_text(x: float, y: float, text: str, size: float = 11,
                  bold: bool = False, color: tuple[float, float, float] = (0.1, 0.12, 0.16),
                  right_align: bool = False) -> None:
        fname = "arbd" if bold else "arreg"
        ffile = font_bold if bold else font_reg
        font_obj = fitz.Font(fontfile=ffile)
        if right_align:
            x -= font_obj.text_length(text, fontsize=size)
        page.insert_text(
            fitz.Point(x, y),
            text,
            fontname=fname,
            fontfile=ffile,
            fontsize=size,
            color=color,
        )

    slate = (0.16, 0.27, 0.38)
    muted = (0.36, 0.39, 0.44)
    margin = 46.0
    right_x = 595.0 - margin

    page.draw_rect(fitz.Rect(0, 0, 595, 16), fill=slate, color=None)
    y = 58.0
    if spec.merchant:
        draw_text(margin, y, spec.merchant, size=18, bold=True, color=slate)
    title = "WHOLESALE INVOICE" if spec.layout == "wholesale" else "TAX INVOICE"
    draw_text(right_x, y, title, size=13, bold=True, color=slate, right_align=True)
    y += 20
    if spec.address:
        draw_text(margin, y, spec.address, size=10, color=muted)
    if spec.invoice_number:
        draw_text(right_x, y, f"{spec.invoice_label} {spec.invoice_number}",
                  size=10.5, bold=True, right_align=True)
    y += 16
    if spec.phone:
        draw_text(margin, y, f"Tel: {spec.phone}", size=10, color=muted)
    if spec.date_str:
        draw_text(right_x, y, f"Date: {spec.date_str}", size=10.5, bold=True, right_align=True)
    y += 22

    page.draw_line(fitz.Point(margin, y), fitz.Point(right_x, y), color=slate, width=1.6)
    y += 16

    # Table header
    page.draw_rect(fitz.Rect(margin, y, right_x, y + 24), fill=slate, color=None)
    draw_text(margin + 10, y + 16, "Item Description", size=10.5, bold=True, color=(1, 1, 1))
    draw_text(margin + 320, y + 16, "Qty", size=10.5, bold=True, color=(1, 1, 1))
    draw_text(right_x - 10, y + 16, "Amount", size=10.5, bold=True,
              color=(1, 1, 1), right_align=True)
    y += 24

    for idx, item in enumerate(spec.items):
        row_h = 26.0
        if idx % 2 == 1:
            page.draw_rect(fitz.Rect(margin, y, right_x, y + row_h),
                           fill=(0.94, 0.96, 0.98), color=None)
        page.draw_rect(fitz.Rect(margin, y, right_x, y + row_h),
                       color=(0.76, 0.79, 0.84), width=0.5)
        draw_text(margin + 10, y + 17, item.name, size=10.5)
        draw_text(margin + 324, y + 17, _format_qty(item.quantity), size=10.5)
        draw_text(right_x - 10, y + 17, _format_money(item.price, spec.currency),
                  size=10.5, right_align=True)
        y += row_h

    y += 26
    lx = right_x - 210
    if spec.subtotal is not None:
        draw_text(lx, y, "Subtotal", size=11, color=muted)
        draw_text(right_x - 10, y, _format_money(spec.subtotal, spec.currency),
                  size=11, right_align=True)
        y += 20
    if spec.tax is not None:
        draw_text(lx, y, spec.tax_label, size=11, color=muted)
        draw_text(right_x - 10, y, _format_money(spec.tax, spec.currency),
                  size=11, right_align=True)
        y += 20

    page.draw_line(fitz.Point(lx, y - 4), fitz.Point(right_x, y - 4), color=slate, width=1.4)
    y += 16
    if spec.total is not None:
        draw_text(lx, y, "Grand Total", size=13, bold=True, color=slate)
        draw_text(right_x - 10, y, _format_money(spec.total, spec.currency),
                  size=13, bold=True, color=slate, right_align=True)
        y += 30

    if spec.note:
        y += 18
        draw_text(margin, y, spec.note, size=9.5, color=muted)

    doc.save(str(out_path))
    doc.close()


def _save_scanned_pdf(pil_img: Image.Image, out_path: Path) -> None:
    """Embed a degraded raster image into a PDF with no embedded text layer."""
    tmp_bytes = cv2.imencode(
        ".jpg",
        cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 80],
    )[1].tobytes()

    doc = fitz.open()
    page = doc.new_page(width=pil_img.width, height=pil_img.height)
    page.insert_image(fitz.Rect(0, 0, pil_img.width, pil_img.height), stream=tmp_bytes)
    doc.save(str(out_path))
    doc.close()


def generate_all(output_root: Path = RAW_DIR, seed: int = SEED) -> list[Path]:
    """Generate all 24 fictional samples, refusing to overwrite existing files."""
    samples = _build_samples()
    target_paths = [output_root / s.category / s.filename for s in samples]

    existing = [p for p in target_paths if p.exists()]
    if existing:
        joined = "\n  - ".join(str(p) for p in existing)
        raise FileExistsError(
            "Refusing to overwrite existing file(s) in data/raw/:\n  - "
            f"{joined}\nRemove or move them manually before regenerating."
        )

    for category in ("clean", "noisy", "difficult"):
        (output_root / category).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    created: list[Path] = []

    for spec, out_path in zip(samples, target_paths):
        if spec.is_pdf and not spec.is_scanned_pdf:
            _save_vector_pdf(spec, out_path)
        else:
            img = _render_base_image(spec)
            img = _apply_degradation(img, spec.degradation, rng)
            if spec.is_scanned_pdf:
                _save_scanned_pdf(img, out_path)
            elif out_path.suffix.lower() in {".jpg", ".jpeg"}:
                img.save(out_path, format="JPEG", quality=spec.jpeg_quality)
            else:
                img.save(out_path, format="PNG")
        created.append(out_path)

    return created


def main() -> None:
    """CLI entrypoint for dataset generation."""
    created = generate_all()
    print(f"Generated {len(created)} fictional samples under {RAW_DIR}")
    for path in created:
        print(f"  - {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
