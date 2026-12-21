"""Regex-based invoice/receipt information extraction.

Owner: Member 2
Backlog: M2-03, M2-04, M2-05, M2-08
"""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any, Optional

from veridoc.schemas import OCRResult

_CURRENCY_PREFIX = r"(?:₹|Rs\.?|INR|\$|€|£)"
_NUM_CHAR = r"[0-9OoIlS]"
_AMOUNT_CORE = (
    rf"{_NUM_CHAR}{{1,3}}(?:,{_NUM_CHAR}{{2,3}})+(?:\.{_NUM_CHAR}{{1,2}})?|"
    rf"{_NUM_CHAR}{{1,3}}(?:\.{_NUM_CHAR}{{3}})+,{_NUM_CHAR}{{2}}|"
    rf"{_NUM_CHAR}+(?:[.,]{_NUM_CHAR}{{1,2}})?"
)
_AMOUNT_PATTERN = rf"(?:{_CURRENCY_PREFIX}\s*)?(?P<amount>{_AMOUNT_CORE})(?!\s*%)(?:\s*{_CURRENCY_PREFIX})?"

_OCR_NUMERIC_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5"})
_OCR_NUMERIC_ALLOWED_RE = re.compile(r"^[0-9OoIlS.,]+$")

_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:tax\s+invoice|invoice|receipt|cash\s+memo|bill|original(?:\s+copy)?|"
    r"duplicate(?:\s+copy)?|welcome|thank\s+you|customer\s+copy|store\s+copy|"
    r"gst\s+invoice|retail\s+invoice)$",
    re.IGNORECASE,
)
_NON_MERCHANT_LINE_RE = re.compile(
    r"(?:\b(?:gstin|gst\s*no|gst|cgst|sgst|igst|vat|tax|pan|tin|phone|ph|tel|"
    r"mob|mobile|email|www|http|pin|pincode|zip|address|addr|road|street|"
    r"invoice|inv\s*no|bill\s*no|receipt\s*no|order\s*no|date|time|"
    r"sub[\s\-]*total|total|qty|quantity|items?|amount|balance|discount)\b|@)",
    re.IGNORECASE,
)

_INVOICE_NUMBER_RE = re.compile(
    r"\b(?:tax\s+invoice|invoice|inv\.?|bill|receipt|rcpt|order|doc)"
    r"\s*(?:no\.?|num(?:ber)?|id|#)\s*[:\-=#]?\s*"
    r"(?P<inv>[A-Za-z0-9][A-Za-z0-9\-/_]{1,31})\b",
    re.IGNORECASE,
)

_LABELED_DATE_RE = re.compile(
    r"\b(?:invoice\s+date|inv\.?\s+date|bill\s+date|receipt\s+date|dated?|issued?)\b"
    r"\s*[:\-]?\s*(?P<rest>.+)",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(?P<y>\d{4})[/\-.](?P<m>\d{1,2})[/\-.](?P<d>\d{1,2})\b")
_DMY_DATE_RE = re.compile(r"\b(?P<a>\d{1,2})[/\-.](?P<b>\d{1,2})[/\-.](?P<y>\d{2,4})\b")
_DMY_TEXT_DATE_RE = re.compile(
    r"\b(?P<d>\d{1,2})[\s\-/]+(?P<mon>[A-Za-z]{3,9})\.?,?[\s\-/]+(?P<y>\d{2,4})\b",
    re.IGNORECASE,
)
_MDY_TEXT_DATE_RE = re.compile(
    r"\b(?P<mon>[A-Za-z]{3,9})\.?\s+(?P<d>\d{1,2}),?\s+(?P<y>\d{2,4})\b",
    re.IGNORECASE,
)

_MONTHS: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_SUBTOTAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:sub[\s\-]*total|net\s+amount|taxable\s+amount|total\s+before\s+tax)"
        rf"\b\s*[:\-=]?\s*{_AMOUNT_PATTERN}\s*$",
        re.IGNORECASE,
    ),
)

_TAX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:total\s+tax|sales\s+tax|tax|vat|gst|igst)\b"
        rf"(?:\s*\(?\s*\d+(?:\.\d+)?\s*%\s*\)?)?\s*[:\-=]?\s*{_AMOUNT_PATTERN}\s*$",
        re.IGNORECASE,
    ),
)
_TAX_EXCLUDE_RE = re.compile(
    r"\b(?:tax\s+invoice|taxable|before\s+tax|gstin|gst\s*no|tax\s+id|excl\.?\s*tax)\b",
    re.IGNORECASE,
)

_STRONG_TOTAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:grand\s+total|total\s+amount|amount\s+payable|net\s+payable|"
        rf"balance\s+due|total\s+due|bill\s+total|invoice\s+total|final\s+total)"
        rf"\b\s*[:\-=]?\s*{_AMOUNT_PATTERN}\s*$",
        re.IGNORECASE,
    ),
)
_GENERIC_TOTAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\btotal\b\s*[:\-=]?\s*{_AMOUNT_PATTERN}\s*$",
        re.IGNORECASE,
    ),
)
_TOTAL_EXCLUDE_RE = re.compile(
    r"\b(?:sub[\s\-]*total|total\s+(?:tax|gst|vat|qty|quantity|items?|pcs|"
    r"savings?|discount|before\s+tax))\b",
    re.IGNORECASE,
)


def _clean_lines(text: str) -> list[str]:
    """Split OCR text into trimmed, non-empty lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _clean_ocr_numeric(raw: str) -> Optional[str]:
    """Normalize common OCR digit confusions only inside numeric tokens.

    Replaces O/o->0, I->1, l->1, S->5 strictly when the token contains at least
    one real digit and only digits, separators, or known confusion characters.
    Never modifies raw OCR text, merchant names, or item descriptions.
    """
    token = re.sub(r"\s+", "", raw.strip())
    if not token or not _OCR_NUMERIC_ALLOWED_RE.match(token):
        return None
    if not any(ch.isdigit() for ch in token):
        return None
    return token.translate(_OCR_NUMERIC_MAP)


def _parse_amount(raw: str) -> Optional[float]:
    """Parse Indian, international, or European decimal-comma currency strings."""
    cleaned = _clean_ocr_numeric(raw)
    if not cleaned:
        return None

    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            normalized = cleaned.replace(".", "").replace(",", ".")
        else:
            normalized = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) == 2:
            normalized = cleaned.replace(",", ".")
        elif all(len(part) in (2, 3) for part in parts[1:]):
            normalized = cleaned.replace(",", "")
        else:
            return None
    elif cleaned.count(".") > 1:
        normalized = cleaned.replace(".", "")
    else:
        normalized = cleaned

    try:
        value = float(normalized)
    except ValueError:
        return None

    if not math.isfinite(value) or value < 0:
        return None
    return round(value, 2)


def _extract_labeled_amount(
    lines: list[str],
    patterns: tuple[re.Pattern[str], ...],
    exclude: Optional[re.Pattern[str]] = None,
) -> Optional[float]:
    """Find the bottom-most line matching any labeled monetary pattern."""
    for line in reversed(lines):
        if exclude is not None and exclude.search(line):
            continue
        for pattern in patterns:
            match = pattern.search(line)
            if not match:
                continue
            amount = _parse_amount(match.group("amount"))
            if amount is not None:
                return amount
    return None


def _normalize_year(raw_year: str) -> Optional[int]:
    year = int(raw_year)
    if len(raw_year) == 2:
        return 2000 + year
    if 1990 <= year <= 2100:
        return year
    return None


def _safe_iso_date(year: Optional[int], month: int, day: int) -> Optional[str]:
    if year is None:
        return None
    try:
        return dt.date(year, month, day).isoformat()
    except ValueError:
        return None


def _parse_date_from_text(segment: str) -> Optional[str]:
    """Parse the first valid date found in a text segment into YYYY-MM-DD."""
    iso_match = _ISO_DATE_RE.search(segment)
    if iso_match:
        return _safe_iso_date(
            _normalize_year(iso_match.group("y")),
            int(iso_match.group("m")),
            int(iso_match.group("d")),
        )

    dmy_text = _DMY_TEXT_DATE_RE.search(segment)
    if dmy_text:
        month = _MONTHS.get(dmy_text.group("mon").lower())
        if month is not None:
            return _safe_iso_date(
                _normalize_year(dmy_text.group("y")),
                month,
                int(dmy_text.group("d")),
            )

    mdy_text = _MDY_TEXT_DATE_RE.search(segment)
    if mdy_text:
        month = _MONTHS.get(mdy_text.group("mon").lower())
        if month is not None:
            return _safe_iso_date(
                _normalize_year(mdy_text.group("y")),
                month,
                int(mdy_text.group("d")),
            )

    num_match = _DMY_DATE_RE.search(segment)
    if num_match:
        first = int(num_match.group("a"))
        second = int(num_match.group("b"))
        year = _normalize_year(num_match.group("y"))
        if first > 12:
            day, month = first, second
        elif second > 12:
            month, day = first, second
        else:
            day, month = first, second
        return _safe_iso_date(year, month, day)

    return None


def extract_merchant(lines: list[str]) -> Optional[str]:
    """Extract likely merchant/store name from the top receipt lines."""
    for line in lines[:5]:
        cleaned = line.strip(" \t:-*")
        if len(cleaned) < 2 or len(cleaned) > 80:
            continue
        if _BOILERPLATE_LINE_RE.match(cleaned):
            continue
        if _NON_MERCHANT_LINE_RE.search(cleaned):
            continue
        if sum(ch.isalpha() for ch in cleaned) < 2:
            continue
        return cleaned
    return None


def extract_invoice_number(text: str) -> Optional[str]:
    """Extract invoice or receipt identifier when explicitly labeled."""
    match = _INVOICE_NUMBER_RE.search(text)
    if not match:
        return None
    candidate = match.group("inv").strip(".,;:")
    if not any(ch.isdigit() for ch in candidate):
        return None
    return candidate


def extract_date(lines: list[str]) -> Optional[str]:
    """Extract and normalize a receipt/invoice date to ISO YYYY-MM-DD."""
    for line in lines:
        labeled = _LABELED_DATE_RE.search(line)
        if labeled:
            parsed = _parse_date_from_text(labeled.group("rest"))
            if parsed is not None:
                return parsed

    for line in lines:
        parsed = _parse_date_from_text(line)
        if parsed is not None:
            return parsed
    return None


def extract_subtotal(lines: list[str]) -> Optional[float]:
    """Extract subtotal amount before tax, if explicitly printed."""
    return _extract_labeled_amount(lines, _SUBTOTAL_PATTERNS)


def extract_tax(lines: list[str]) -> Optional[float]:
    """Extract total/summary tax amount, avoiding tax rate percentages."""
    return _extract_labeled_amount(lines, _TAX_PATTERNS, exclude=_TAX_EXCLUDE_RE)


def extract_total(lines: list[str]) -> Optional[float]:
    """Extract grand total amount, avoiding subtotals and count lines."""
    strong = _extract_labeled_amount(
        lines, _STRONG_TOTAL_PATTERNS, exclude=_TOTAL_EXCLUDE_RE
    )
    if strong is not None:
        return strong
    return _extract_labeled_amount(
        lines, _GENERIC_TOTAL_PATTERNS, exclude=_TOTAL_EXCLUDE_RE
    )


_ITEM_EXCLUDE_RE = re.compile(
    r"(?:\b(?:sub[\s\-]*total|grand\s+total|total|net\s+amount|taxable|"
    r"amount\s+payable|amount\s+due|balance|change|cash|card|upi|paid|"
    r"discount|round(?:ing|\s+off)|gstin|gst|cgst|sgst|igst|vat|sales\s+tax|"
    r"tax|invoice|inv\.?\s*(?:no|#)|bill\s*(?:no|#)|receipt|rcpt|order\s*(?:no|id|#)|"
    r"date|dated|time|phone|ph|tel|mob|mobile|email|pan|tin|pin|pincode|zip|"
    r"address|addr|www|http|thank\s+you|welcome|cashier|customer|payment|"
    r"qty\s+rate|item\s+qty|description\s+qty|particulars|sr\.?\s*no|sl\.?\s*no)\b|@)",
    re.IGNORECASE,
)
_DIVIDER_RE = re.compile(r"^[\s\-=_*|.:]+$")

_ITEM_QTY_X_TOTAL_RE = re.compile(
    rf"^(?P<name>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s*[xX×*]\s*"
    rf"(?:{_CURRENCY_PREFIX}\s*)?(?:\d+(?:[.,]\d{{1,2}})?)\s+"
    rf"(?:{_CURRENCY_PREFIX}\s*)?(?P<price>{_AMOUNT_CORE})\s*$"
)
_ITEM_QTY_UNIT_TOTAL_RE = re.compile(
    rf"^(?P<name>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s+"
    rf"(?:{_CURRENCY_PREFIX}\s*)?(?:\d{{1,3}}(?:,\d{{2,3}})*(?:\.\d{{1,2}})?|\d+\.\d{{1,2}})\s+"
    rf"(?:{_CURRENCY_PREFIX}\s*)?(?P<price>{_AMOUNT_CORE})\s*$"
)
_ITEM_QTY_PRICE_RE = re.compile(
    rf"^(?P<name>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s+"
    rf"(?P<curr>{_CURRENCY_PREFIX}\s*)?(?P<price>{_AMOUNT_CORE})\s*$"
)
_ITEM_PRICE_ONLY_RE = re.compile(
    rf"^(?P<name>.+?)\s+(?:(?P<curr>{_CURRENCY_PREFIX})\s*)?(?P<price>{_AMOUNT_CORE})\s*$"
)
_CONTINUATION_LINE_RE = re.compile(
    rf"^(?:\d+(?:\.\d+)?\s*[xX×*]\s*(?:{_CURRENCY_PREFIX}\s*)?\d+(?:[.,]\d{{1,2}})?\s+"
    rf"(?:{_CURRENCY_PREFIX}\s*)?(?:{_AMOUNT_CORE})|"
    rf"\d+(?:\.\d+)?\s+(?:{_CURRENCY_PREFIX}\s*)?(?:{_AMOUNT_CORE})|"
    rf"(?:{_CURRENCY_PREFIX})\s*(?:{_AMOUNT_CORE})|"
    rf"\d+(?:[.,]\d{{2}}))\s*$"
)


def _clean_item_name(raw_name: str) -> Optional[str]:
    name = re.sub(r"\s+", " ", raw_name).strip(" \t-:|.,")
    if len(name) < 2 or len(name) > 80:
        return None
    if sum(ch.isalpha() for ch in name) < 2:
        return None
    if _ITEM_EXCLUDE_RE.search(name):
        return None
    if _BOILERPLATE_LINE_RE.match(name):
        return None
    return name


def _parse_quantity(raw_qty: str) -> Optional[float]:
    cleaned = _clean_ocr_numeric(raw_qty)
    if not cleaned:
        return None
    try:
        qty = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(qty) or qty <= 0 or qty > 999:
        return None
    return qty


def _parse_item_line(line: str) -> Optional[dict[str, Any]]:
    """Attempt to parse a single receipt line into {name, quantity, price}."""
    if _DIVIDER_RE.match(line) or _ITEM_EXCLUDE_RE.search(line):
        return None
    if _ISO_DATE_RE.search(line) or _DMY_DATE_RE.search(line):
        return None

    m = _ITEM_QTY_X_TOTAL_RE.match(line)
    if m:
        name = _clean_item_name(m.group("name"))
        qty = _parse_quantity(m.group("qty"))
        price = _parse_amount(m.group("price"))
        if name and price is not None:
            return {"name": name, "quantity": qty, "price": price}

    m = _ITEM_QTY_UNIT_TOTAL_RE.match(line)
    if m:
        name = _clean_item_name(m.group("name"))
        qty = _parse_quantity(m.group("qty"))
        price = _parse_amount(m.group("price"))
        if name and price is not None:
            return {"name": name, "quantity": qty, "price": price}

    m = _ITEM_QTY_PRICE_RE.match(line)
    if m:
        raw_price = m.group("price")
        has_decimal = "." in raw_price or "," in raw_price
        if m.group("curr") or has_decimal:
            name = _clean_item_name(m.group("name"))
            qty = _parse_quantity(m.group("qty"))
            price = _parse_amount(raw_price)
            if name and price is not None:
                return {"name": name, "quantity": qty, "price": price}

    m = _ITEM_PRICE_ONLY_RE.match(line)
    if m:
        raw_price = m.group("price")
        has_decimal = "." in raw_price or "," in raw_price
        if m.group("curr") or has_decimal:
            name = _clean_item_name(m.group("name"))
            price = _parse_amount(raw_price)
            if name and price is not None:
                return {"name": name, "quantity": None, "price": price}

    return None


def _is_likely_item_name_only(line: str) -> bool:
    if _DIVIDER_RE.match(line) or _ITEM_EXCLUDE_RE.search(line):
        return False
    if _BOILERPLATE_LINE_RE.match(line) or _NON_MERCHANT_LINE_RE.search(line):
        return False
    if _ISO_DATE_RE.search(line) or _DMY_DATE_RE.search(line):
        return False
    cleaned = line.strip(" \t-:|.,")
    return 2 <= len(cleaned) <= 60 and sum(ch.isalpha() for ch in cleaned) >= 2


def extract_items(lines: list[str]) -> list[dict[str, Any]]:
    """Extract ordered line items ({name, quantity, price}) from OCR lines."""
    items: list[dict[str, Any]] = []
    idx = 0
    while idx < len(lines):
        line = re.sub(r"\s+", " ", lines[idx]).strip()
        if _DIVIDER_RE.match(line):
            idx += 1
            continue

        # Handle OCR line breaks: item name on one line, qty/price on the next.
        if (
            idx + 1 < len(lines)
            and _is_likely_item_name_only(line)
            and _CONTINUATION_LINE_RE.match(lines[idx + 1].strip())
        ):
            combined = f"{line} {lines[idx + 1].strip()}"
            parsed_combined = _parse_item_line(combined)
            if parsed_combined is not None:
                items.append(parsed_combined)
                idx += 2
                continue

        parsed = _parse_item_line(line)
        if parsed is not None:
            items.append(parsed)
        idx += 1

    return items


def extract_fields(
    ocr_text: str,
    ocr_result: Optional[OCRResult] = None,
) -> dict[str, Any]:
    """Extract structured invoice/receipt fields from OCR output.

    Missing values must be returned as None (or [] for items). Never fabricate
    values or calculate missing totals.

    Args:
        ocr_text: Combined raw text from OCR.
        ocr_result: Optional OCRResult with bounding boxes and confidences.

    Returns:
        Dictionary matching ExtractedDocument field names.
    """
    source_text = ocr_text if ocr_text.strip() else (ocr_result.raw_text if ocr_result else "")
    lines = _clean_lines(source_text)
    if not lines:
        return {
            "merchant": None,
            "invoice_number": None,
            "date": None,
            "items": [],
            "subtotal": None,
            "tax": None,
            "total": None,
        }

    return {
        "merchant": extract_merchant(lines),
        "invoice_number": extract_invoice_number(source_text),
        "date": extract_date(lines),
        "items": extract_items(lines),
        "subtotal": extract_subtotal(lines),
        "tax": extract_tax(lines),
        "total": extract_total(lines),
    }
