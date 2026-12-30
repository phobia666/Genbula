"""Regex-based invoice/receipt information extraction.

Owner: Member 2
Backlog: M2-03, M2-04, M2-05, M2-08
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import re
from typing import Any, Optional

from veridoc.schemas import OCRResult

logger = logging.getLogger(__name__)

_CURRENCY_PREFIX = (
    r"(?:₹|Rs\.?|INR|USD|EUR|GBP|CAD|AUD|\$|€|£|<|[Ee](?=\d+[.,]\d{2}\b))"
)
_NUM_CHAR = r"[0-9OoIlS]"
_AMOUNT_CORE = (
    rf"{_NUM_CHAR}{{1,3}}(?:,{_NUM_CHAR}{{2,3}})+(?:\.{_NUM_CHAR}{{1,2}})?|"
    rf"{_NUM_CHAR}{{1,3}}(?:\.{_NUM_CHAR}{{3}})+,{_NUM_CHAR}{{2}}|"
    rf"{_NUM_CHAR}+(?:[.,]{_NUM_CHAR}{{1,2}})?"
)
_AMOUNT_PATTERN = rf"(?:{_CURRENCY_PREFIX}\s*)?(?P<amount>{_AMOUNT_CORE})(?!\s*%)(?:\s*{_CURRENCY_PREFIX})?"
_TRAILING_SUMMARY_TAIL = r"(?:\s+[^0-9%\n][^\n]*)?$"

_OCR_NUMERIC_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5"})
_OCR_NUMERIC_ALLOWED_RE = re.compile(r"^[0-9OoIlS.,]+$")

_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:tax\s+invoice|invoice|receipt|cash\s+memo|bill|original(?:\s+copy)?|"
    r"duplicate(?:\s+copy)?|welcome|thank\s+you|customer\s+copy|store\s+copy|"
    r"gst\s+invoice|retail\s+invoice|item|items|item\s+description|qty|quantity|"
    r"price|rate|amount|description|particulars|code)$",
    re.IGNORECASE,
)
_NON_MERCHANT_LINE_RE = re.compile(
    r"(?:\b(?:gstin|gst\s*no|gst|cgst|sgst|igst|vat|tax|pan|tin|phone|ph|tel|"
    r"mob|mobile|email|www|http|pin|pincode|zip|address|addr|road|street|"
    r"bill\s+to|ship\s+to|sold\s+to|customer\s+name|buyer|"
    r"invoice|inv\s*no|bill\s*no|receipt\s*no|order\s*no|date|time|"
    r"sub[\s\-]*total|total|qty|quantity|items?|amount|balance|discount)\b|@)",
    re.IGNORECASE,
)

_INVOICE_NUMBER_RE = re.compile(
    r"\b(?:tax\s+invoice|inv[o0]j?ce|invoice|inv\.?|b[il1]{3}|receipt|rcpt|order|doc|ref(?:erence)?)"
    r"(?:\s*(?:no\.?|num(?:ber)?|id|#))?\s*[:\-=#.]+\s*"
    r"(?P<inv>[A-Za-z0-9][A-Za-z0-9\-/_]{1,31})\b",
    re.IGNORECASE,
)
_INVOICE_NUMBER_SPACED_RE = re.compile(
    r"\b(?:"
    r"(?:tax\s+invoice|inv[o0]j?ce|invoice|inv\.?|b[il1]{3}|receipt|rcpt|order|doc|ref(?:erence)?)"
    r"\s+(?:no\.?|num(?:ber)?|id|#)"
    r"|inv\.?"
    r")\s+"
    r"(?!(?:date|dated|issued|total|amount|tax|gst|to|from|copy|summary|page)\b)"
    r"(?P<inv>(?=[A-Za-z0-9\-/_]*\d)[A-Za-z0-9][A-Za-z0-9\-/_]{1,31})\b",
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
        rf"\b\s*[:\-=.,;]*\s*{_AMOUNT_PATTERN}{_TRAILING_SUMMARY_TAIL}",
        re.IGNORECASE,
    ),
)

_TAX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:total\s+tax|sales\s+tax|tax|vat|gst|igst)"
        rf"(?:\s*\(?\s*\d+(?:\.\d+)?\s*%\s*\)?)?\s*[:\-=.,;]*\s*{_AMOUNT_PATTERN}"
        rf"{_TRAILING_SUMMARY_TAIL}",
        re.IGNORECASE,
    ),
)
_COMPONENT_TAX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\bcgst\b(?:\s*\(?\s*\d+(?:\.\d+)?\s*%\s*\)?)?\s*[:\-=.,;]*\s*"
        rf"{_AMOUNT_PATTERN}{_TRAILING_SUMMARY_TAIL}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bsgst\b(?:\s*\(?\s*\d+(?:\.\d+)?\s*%\s*\)?)?\s*[:\-=.,;]*\s*"
        rf"{_AMOUNT_PATTERN}{_TRAILING_SUMMARY_TAIL}",
        re.IGNORECASE,
    ),
)
_TAX_EXCLUDE_RE = re.compile(
    r"\b(?:tax\s+invoice|taxable|before\s+tax|gstin|gst\s*no|tax\s+id|excl\.?\s*tax|tax[\-\s]?exempt)\b",
    re.IGNORECASE,
)

_STRONG_TOTAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:grand\s+total|total\s+amount|amount\s+payable|net\s+payable|"
        rf"amount\s+due|balance\s+due|total\s+due|bill\s+total|invoice\s+total|final\s+total)"
        rf"\b\s*[:\-=.,;]*\s*{_AMOUNT_PATTERN}{_TRAILING_SUMMARY_TAIL}",
        re.IGNORECASE,
    ),
)
_GENERIC_TOTAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\btot[ao][l!1]\b\s*[:\-=.,;]*\s*{_AMOUNT_PATTERN}{_TRAILING_SUMMARY_TAIL}",
        re.IGNORECASE,
    ),
)
_TOTAL_EXCLUDE_RE = re.compile(
    r"\b(?:sub[\s\-]*total|total\s+(?:tax|gst|vat|qty|quantity|items?|pcs|"
    r"savings?|discount|before\s+tax))\b",
    re.IGNORECASE,
)

# Standalone summary label patterns for multi-line OCR layouts (label/amount on separate lines).
_SUBTOTAL_LABEL_ONLY_RE = re.compile(
    r"^[.,;:\s]*(?:sub[\s\-]*total|net\s+amount|taxable\s+amount|total\s+before\s+tax)\s*[:\-=.,;!]*\s*$",
    re.IGNORECASE,
)
_TAX_LABEL_ONLY_RE = re.compile(
    r"^[.,;:\s]*(?:total\s+tax|sales\s+tax|tax|vat|gst|igst)(?:\s*\(?\s*\d+(?:\.\d+)?\s*%\s*\)?)?\s*[:\-=.,;!]*\s*$",
    re.IGNORECASE,
)
_STRONG_TOTAL_LABEL_ONLY_RE = re.compile(
    r"^[.,;:\s]*(?:grand\s+total|total\s+amount|amount\s+payable|net\s+payable|"
    r"amount\s+due|balance\s+due|total\s+due|bill\s+total|invoice\s+total|final\s+total)\s*[:\-=.,;!]*\s*$",
    re.IGNORECASE,
)
_GENERIC_TOTAL_LABEL_ONLY_RE = re.compile(
    r"^[.,;:\s]*tot[ao][l!1]\s*[:\-=.,;!]*\s*$",
    re.IGNORECASE,
)
_ANY_SUMMARY_LABEL_ONLY_RE = re.compile(
    r"^[.,;:\s]*(?:sub[\s\-]*total|grand\s+total|total\s+amount|amount\s+payable|net\s+payable|"
    r"net\s+amount|taxable\s+amount|total\s+before\s+tax|amount\s+due|balance\s+due|total\s+due|"
    r"bill\s+total|invoice\s+total|final\s+total|total\s+tax|sales\s+tax|tax|vat|gst|igst|tot[ao][l!1])"
    r"(?:\s*\(?\s*\d+(?:\.\d+)?\s*%\s*\)?)?\s*[:\-=.,;!]*\s*$",
    re.IGNORECASE,
)
_STANDALONE_AMOUNT_RE = re.compile(
    rf"^\s*(?:(?P<curr_pre>{_CURRENCY_PREFIX})\s*)?(?P<amount>{_AMOUNT_CORE})"
    rf"(?!\s*%)(?:\s*(?P<curr_post>{_CURRENCY_PREFIX}))?[:.,;]*\s*$"
)
_TRAILING_COLON_DECIMAL_RE = re.compile(r"^(\d+):(\d{2})$")
_COLUMN_HEADER_ROLES: dict[str, str] = {
    "item": "name",
    "items": "name",
    "item description": "name",
    "item name": "name",
    "description": "name",
    "desc": "name",
    "product": "name",
    "product name": "name",
    "goods description": "name",
    "particulars": "name",
    "menu": "name",
    "article": "name",
    "qty": "quantity",
    "quantity": "quantity",
    "count": "quantity",
    "pcs": "quantity",
    "units": "quantity",
    "price": "price",
    "amount": "price",
    "amt": "price",
    "rate": "price",
    "cost": "price",
}


def _clean_lines(text: str) -> list[str]:
    """Split OCR text into trimmed, non-empty lines with normalized spaces/hyphens."""
    normalized = text.replace("\xa0", " ").replace("\xad", "-")
    return [line.strip() for line in normalized.splitlines() if line.strip()]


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
    stripped = raw.strip().rstrip(":.,;")
    colon_match = _TRAILING_COLON_DECIMAL_RE.match(stripped)
    if colon_match:
        stripped = f"{colon_match.group(1)}.{colon_match.group(2)}"
    cleaned = _clean_ocr_numeric(stripped)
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


def _parse_standalone_amount(line: str) -> Optional[float]:
    """Parse a line containing only a monetary amount (currency or decimal required)."""
    match = _STANDALONE_AMOUNT_RE.match(line)
    if not match:
        return None
    raw_amount = match.group("amount")
    has_currency = bool(match.group("curr_pre") or match.group("curr_post"))
    has_decimal = "." in raw_amount or "," in raw_amount
    if not (has_currency or has_decimal):
        return None
    return _parse_amount(raw_amount)


def _detect_summary_direction(lines: list[str]) -> Optional[str]:
    """Determine whether standalone summary amounts appear 'after' or 'before' labels."""
    label_indices = [
        idx for idx, line in enumerate(lines) if _ANY_SUMMARY_LABEL_ONLY_RE.match(line)
    ]
    if not label_indices:
        return None

    last_idx = label_indices[-1]
    if last_idx + 1 < len(lines) and _parse_standalone_amount(lines[last_idx + 1]) is not None:
        return "after"
    if last_idx - 1 >= 0 and _parse_standalone_amount(lines[last_idx - 1]) is not None:
        return "before"

    # Fall back to checking whether standalone amounts predominantly precede or follow labels.
    after_hits = sum(
        1
        for idx in label_indices
        if idx + 1 < len(lines) and _parse_standalone_amount(lines[idx + 1]) is not None
    )
    before_hits = sum(
        1
        for idx in label_indices
        if idx - 1 >= 0 and _parse_standalone_amount(lines[idx - 1]) is not None
    )
    if after_hits > before_hits:
        return "after"
    if before_hits > after_hits:
        return "before"
    return None


def _extract_labeled_amount(
    lines: list[str],
    patterns: tuple[re.Pattern[str], ...],
    exclude: Optional[re.Pattern[str]] = None,
    label_only_patterns: tuple[re.Pattern[str], ...] = (),
) -> Optional[float]:
    """Find the bottom-most line matching a labeled monetary pattern (single or two-line)."""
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

    if not label_only_patterns:
        return None

    direction = _detect_summary_direction(lines)
    if direction is None:
        return None

    for idx in range(len(lines) - 1, -1, -1):
        line = lines[idx]
        if exclude is not None and exclude.search(line):
            continue
        if not any(pattern.match(line) for pattern in label_only_patterns):
            continue

        neighbor_idx = idx + 1 if direction == "after" else idx - 1
        if 0 <= neighbor_idx < len(lines):
            amount = _parse_standalone_amount(lines[neighbor_idx])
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
    for line in lines[:8]:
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
    match = _INVOICE_NUMBER_RE.search(text) or _INVOICE_NUMBER_SPACED_RE.search(text)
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
    return _extract_labeled_amount(
        lines,
        _SUBTOTAL_PATTERNS,
        label_only_patterns=(_SUBTOTAL_LABEL_ONLY_RE,),
    )


def extract_tax(lines: list[str]) -> Optional[float]:
    """Extract total/summary tax amount, avoiding tax rate percentages."""
    summary_tax = _extract_labeled_amount(
        lines,
        _TAX_PATTERNS,
        exclude=_TAX_EXCLUDE_RE,
        label_only_patterns=(_TAX_LABEL_ONLY_RE,),
    )
    if summary_tax is not None:
        return summary_tax

    components: list[float] = []
    for pattern in _COMPONENT_TAX_PATTERNS:
        value = _extract_labeled_amount(lines, (pattern,), exclude=_TAX_EXCLUDE_RE)
        if value is not None:
            components.append(value)
    if components:
        return round(sum(components), 2)
    return None


def extract_total(lines: list[str]) -> Optional[float]:
    """Extract grand total amount, avoiding subtotals and count lines."""
    strong = _extract_labeled_amount(
        lines,
        _STRONG_TOTAL_PATTERNS,
        exclude=_TOTAL_EXCLUDE_RE,
        label_only_patterns=(_STRONG_TOTAL_LABEL_ONLY_RE,),
    )
    if strong is not None:
        return strong
    return _extract_labeled_amount(
        lines,
        _GENERIC_TOTAL_PATTERNS,
        exclude=_TOTAL_EXCLUDE_RE,
        label_only_patterns=(_GENERIC_TOTAL_LABEL_ONLY_RE,),
    )


_ITEM_EXCLUDE_RE = re.compile(
    r"(?:\b(?:sub[\s\-]*total|grand\s+total|total|net\s+amount|taxable|"
    r"amount\s+payable|amount\s+due|balance|change|cash|card|upi|paid|"
    r"discount|round(?:ing|\s+off)|gstin|(?:gst|cgst|sgst|igst|vat|tax)\d*%?|"
    r"sales\s+tax|invoice|inv\.?\s*(?:no|#)|bill\s*(?:no|#)|receipt|rcpt|order\s*(?:no|id|#)|"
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


_ITEM_CODE_PREFIX_RE = re.compile(r"^[A-Z]{1,4}-\d{2,6}\s+", re.IGNORECASE)
_LEADING_QTY_PREFIX_RE = re.compile(r"^(?P<qty>\d+(?:\.\d+)?)\s*[xX×]\s+(?P<name>.+)$")
_CURRENCY_ONLY_NAME_RE = re.compile(r"^(?:rs|inr|usd|eur|gbp|subtotal|total)$", re.IGNORECASE)


def _clean_item_name(raw_name: str) -> Optional[str]:
    name = re.sub(r"\s+", " ", raw_name).strip(" \t-:|.,'")
    name = _ITEM_CODE_PREFIX_RE.sub("", name).strip()
    if len(name) < 2 or len(name) > 80:
        return None
    if sum(ch.isalpha() for ch in name) < 2:
        return None
    if _CURRENCY_ONLY_NAME_RE.match(name):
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
    line = _ITEM_CODE_PREFIX_RE.sub("", line.strip())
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
            raw_name = m.group("name").strip()
            qty: Optional[float] = None
            lead = _LEADING_QTY_PREFIX_RE.match(raw_name)
            if lead:
                qty = _parse_quantity(lead.group("qty"))
                raw_name = lead.group("name")
            name = _clean_item_name(raw_name)
            price = _parse_amount(raw_price)
            if name and price is not None:
                return {"name": name, "quantity": qty, "price": price}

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


def _detect_column_header(lines: list[str]) -> Optional[tuple[int, list[str]]]:
    """Find a consecutive 3-line table header mapping to distinct (name, quantity, price) roles."""
    for idx in range(len(lines) - 2):
        roles: list[str] = []
        for offset in range(3):
            key = lines[idx + offset].strip(" \t:-*").lower()
            role = _COLUMN_HEADER_ROLES.get(key)
            if role is None:
                break
            roles.append(role)
        if len(roles) == 3 and set(roles) == {"name", "quantity", "price"}:
            return idx + 3, roles
    return None


def _extract_columnar_items(lines: list[str]) -> Optional[list[dict[str, Any]]]:
    """Extract line items from 3-line OCR cell triples guided by a table header."""
    header = _detect_column_header(lines)
    if header is None:
        return None

    start_idx, roles = header
    items: list[dict[str, Any]] = []
    idx = start_idx

    while idx + 2 < len(lines):
        triple = [lines[idx], lines[idx + 1], lines[idx + 2]]
        # Stop once we reach a summary label line.
        if any(_ANY_SUMMARY_LABEL_ONLY_RE.match(cell) for cell in triple):
            break

        mapped = dict(zip(roles, triple))
        name = _clean_item_name(mapped["name"])
        price = _parse_standalone_amount(mapped["price"])
        if name is None or price is None or _parse_standalone_amount(mapped["name"]) is not None:
            break

        qty = _parse_quantity(mapped["quantity"])
        items.append({"name": name, "quantity": qty, "price": price})
        idx += 3

    return items if items else None


def _estimate_token_tilt_angle(ocr_result: OCRResult) -> float:
    """Estimate document tilt angle (radians) from wide OCR polygon top edges."""
    angles: list[float] = []
    for token in ocr_result.tokens:
        bbox = token.bbox
        if not bbox or len(bbox) < 2:
            continue
        dx = float(bbox[1][0]) - float(bbox[0][0])
        dy = float(bbox[1][1]) - float(bbox[0][1])
        edge_len = math.hypot(dx, dy)
        if edge_len < 40.0 or dx <= 0:
            continue
        angle = math.atan2(dy, dx)
        if abs(angle) <= math.radians(35.0):
            angles.append(angle)
    if not angles:
        return 0.0
    angles.sort()
    median_angle = angles[len(angles) // 2]
    # Ignore negligible jitter (< 1 degree) so straight scans stay exact.
    if abs(median_angle) < math.radians(1.0):
        return 0.0
    return median_angle


def _reconstruct_rows_from_tokens(ocr_result: Optional[OCRResult]) -> Optional[list[str]]:
    """Group OCR tokens with bounding boxes into left-to-right visual rows.

    Compensates for document rotation using the median angle of wide token
    polygons before clustering rows, so tilted Baseline scans keep descriptions,
    quantities, and prices aligned. Returns None when ocr_result is missing or
    tokens lack valid 2D bboxes, allowing callers to fall back to raw line order.
    """
    if ocr_result is None or not ocr_result.tokens:
        return None

    tilt = _estimate_token_tilt_angle(ocr_result)
    cos_t = math.cos(-tilt)
    sin_t = math.sin(-tilt)

    positioned: list[tuple[float, float, float, str]] = []
    heights: list[float] = []
    for token in ocr_result.tokens:
        text = token.text.strip()
        if not text:
            continue
        if not token.bbox or len(token.bbox) < 2:
            return None
        xs = [pt[0] for pt in token.bbox]
        ys = [pt[1] for pt in token.bbox]
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        rot_x = cx * cos_t - cy * sin_t
        rot_y = cx * sin_t + cy * cos_t
        # Use rotated polygon height when tilted so row tolerance stays tight.
        if tilt != 0.0:
            rot_ys = [pt[0] * sin_t + pt[1] * cos_t for pt in token.bbox]
            height = max(1.0, max(rot_ys) - min(rot_ys))
            rot_xs = [pt[0] * cos_t - pt[1] * sin_t for pt in token.bbox]
            x_left = min(rot_xs)
        else:
            height = max(1.0, max(ys) - min(ys))
            x_left = min(xs)
        positioned.append((rot_y, x_left, height, text))
        heights.append(height)

    if not positioned:
        return None

    heights.sort()
    median_height = heights[len(heights) // 2]
    row_threshold = max(6.0, median_height * 0.6)

    positioned.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, float, str]]] = []
    row_centers: list[float] = []

    for y_center, x_left, _, text in positioned:
        if rows and abs(y_center - row_centers[-1]) <= row_threshold:
            rows[-1].append((x_left, y_center, text))
            row_centers[-1] = sum(entry[1] for entry in rows[-1]) / len(rows[-1])
        else:
            rows.append([(x_left, y_center, text)])
            row_centers.append(y_center)

    reconstructed: list[str] = []
    for row in rows:
        row.sort(key=lambda entry: entry[0])
        reconstructed.append("  ".join(entry[2] for entry in row))
    return reconstructed


def _collect_diagnostics(
    lines: list[str],
    extracted: dict[str, Any],
) -> list[str]:
    """Collect human-readable reasons for missing or ambiguous fields."""
    notes: list[str] = []
    for field_name in ("merchant", "invoice_number", "date", "subtotal", "tax", "total"):
        if extracted.get(field_name) is None:
            notes.append(f"Missing '{field_name}': no reliable match found.")
    if not extracted.get("items"):
        notes.append("Missing 'items': no reliable line items matched.")

    # Flag ambiguous numeric dates where both day and month are <= 12.
    for line in lines:
        match = _DMY_DATE_RE.search(line)
        if match:
            first, second = int(match.group("a")), int(match.group("b"))
            if first != second and first <= 12 and second <= 12:
                notes.append(
                    f"Ambiguous date '{match.group(0)}': interpreted as DD/MM."
                )
                break

    # Flag multiple distinct total candidates.
    distinct_totals: set[float] = set()
    for line in lines:
        if _TOTAL_EXCLUDE_RE.search(line):
            continue
        for pattern in _STRONG_TOTAL_PATTERNS + _GENERIC_TOTAL_PATTERNS:
            match = pattern.search(line)
            if match:
                val = _parse_amount(match.group("amount"))
                if val is not None:
                    distinct_totals.add(val)
    if len(distinct_totals) > 1:
        notes.append(
            f"Ambiguous 'total': multiple distinct candidates found ({sorted(distinct_totals)})."
        )
    return notes


def extract_items(lines: list[str]) -> list[dict[str, Any]]:
    """Extract ordered line items ({name, quantity, price}) from OCR lines."""
    columnar = _extract_columnar_items(lines)
    if columnar is not None:
        return columnar

    summary_direction = _detect_summary_direction(lines)
    items: list[dict[str, Any]] = []
    idx = 0
    while idx < len(lines):
        line = re.sub(r"\s+", " ", lines[idx]).strip()
        if _DIVIDER_RE.match(line):
            idx += 1
            continue

        # Handle multi-line item descriptions: two name-only lines followed by qty/price.
        if (
            idx + 2 < len(lines)
            and _parse_item_line(line) is None
            and _is_likely_item_name_only(line)
            and _parse_item_line(lines[idx + 1].strip()) is None
            and _is_likely_item_name_only(lines[idx + 1].strip())
            and _CONTINUATION_LINE_RE.match(lines[idx + 2].strip())
        ):
            combined_desc = f"{line} {lines[idx + 1].strip()} {lines[idx + 2].strip()}"
            parsed_desc = _parse_item_line(combined_desc)
            if parsed_desc is not None:
                items.append(parsed_desc)
                idx += 3
                continue

        # Handle OCR line breaks: item name on one line, qty/price on the next.
        if (
            idx + 1 < len(lines)
            and _is_likely_item_name_only(line)
            and _CONTINUATION_LINE_RE.match(lines[idx + 1].strip())
        ):
            # Do not steal a standalone amount that belongs to the following summary label.
            next_is_summary_amount = (
                summary_direction == "before"
                and idx + 2 < len(lines)
                and _ANY_SUMMARY_LABEL_ONLY_RE.match(lines[idx + 2].strip())
            )
            if not next_is_summary_amount:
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


def extract_fields_with_diagnostics(
    ocr_text: str,
    ocr_result: Optional[OCRResult] = None,
) -> tuple[dict[str, Any], list[str]]:
    """Extract the 7-field dictionary alongside non-contract diagnostic notes."""
    source_text = ocr_text if ocr_text.strip() else (ocr_result.raw_text if ocr_result else "")
    raw_lines = _clean_lines(source_text)
    if not raw_lines:
        empty = {
            "merchant": None,
            "invoice_number": None,
            "date": None,
            "items": [],
            "subtotal": None,
            "tax": None,
            "total": None,
        }
        return empty, ["Empty OCR text: all fields missing."]

    # Prefer raw line order when it already forms a clean header-guided 3-line table
    # (prevents tilted/skewed bbox row clustering from shifting rows across columns).
    if _extract_columnar_items(raw_lines) is not None:
        lines = raw_lines
    else:
        reconstructed = _reconstruct_rows_from_tokens(ocr_result)
        lines = reconstructed if reconstructed is not None else raw_lines

    text_for_id = "\n".join(lines)
    extracted = {
        "merchant": extract_merchant(raw_lines),
        "invoice_number": extract_invoice_number(text_for_id),
        "date": extract_date(lines),
        "items": extract_items(lines),
        "subtotal": extract_subtotal(lines),
        "tax": extract_tax(lines),
        "total": extract_total(lines),
    }
    diagnostics = _collect_diagnostics(lines, extracted)
    for note in diagnostics:
        logger.debug("Extraction diagnostic: %s", note)
    return extracted, diagnostics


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
        Dictionary matching the seven ExtractedDocument field names.
    """
    extracted, _ = extract_fields_with_diagnostics(ocr_text, ocr_result=ocr_result)
    return extracted
