"""Header-field, totals, and payment extraction for purchase invoices.

Regex-based, but broadened well beyond the single Tally layout the legacy
`patterns` dict in helpers.py assumes. Three defects in that dict are fixed here:

  * `Seller Name` had no capture group and used `^` without re.MULTILINE, so it
    could never return a value (and would have raised IndexError on .group(1)).
  * `Seller gstin` and `Consignee GSTIN` used the *identical* pattern, so both
    always returned the first GSTIN on the page — buyer GSTIN was unreachable.
  * There was no invoice-date pattern at all, only the IRP acknowledgement date.

Every function returns None when it finds nothing. Nothing is ever guessed.
"""

import re
from typing import Dict, List, Optional

GSTIN_RE = re.compile(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9][Zz][A-Z0-9])\b")

# Any 15-char alphanumeric run is a GSTIN candidate; OCR confusions are repaired
# positionally before validation (see normalise_gstin).
GSTIN_CANDIDATE_RE = re.compile(r"\b([A-Za-z0-9]{15})\b")

# A GSTIN's character class is fixed per position:
#   0-1 digits (state) | 2-6 letters | 7-10 digits | 11 letter | 12 alnum | 13 "Z" | 14 alnum
_GSTIN_DIGIT_POSITIONS = {0, 1, 7, 8, 9, 10}
_GSTIN_LETTER_POSITIONS = {2, 3, 4, 5, 6, 11}

# Tesseract's usual glyph confusions, applied only where the position demands it.
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
             "S": "5", "G": "6", "T": "7", "B": "8"}
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}

# Anchors that mark the start of the buyer/recipient block.
BUYER_ANCHOR_RE = re.compile(
    r"(?i)\b(bill(ed)?\s*to|buyer|consignee|ship(ped)?\s*to|customer|party)\b"
)

INVOICE_NO_RE = re.compile(
    r"(?i)\b(?:invoice|bill|inv)\.?\s*(?:no|number|nos|#)?\.?\s*[.:\-#]?\s*"
    r"([A-Za-z0-9][A-Za-z0-9/\-]{1,30})"
)
# A bare "TAX INVOICE" heading followed by the company name would otherwise be
# read as an invoice number, so a candidate must contain a digit.
_HAS_DIGIT_RE = re.compile(r"\d")

# dd/mm/yyyy, dd-mm-yy, dd.mm.yyyy, and dd-Mon-yyyy.
_NUMERIC_DATE = r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})"
_MONTH_DATE = r"(\d{1,2})[\s/\-]([A-Za-z]{3,9})[\s/\-](\d{2,4})"

INVOICE_DATE_RE = re.compile(
    r"(?i)\b(?:invoice\s*date|bill\s*date|dated|date)\s*[.:\-]?\s*(?:"
    + _NUMERIC_DATE + r"|" + _MONTH_DATE + r")"
)
DUE_DATE_RE = re.compile(
    r"(?i)\b(?:due\s*date|payment\s*due|due\s*on)\s*[.:\-]?\s*(?:"
    + _NUMERIC_DATE + r"|" + _MONTH_DATE + r")"
)

EMAIL_RE = re.compile(r"\b([\w.\-+]+@[\w\-]+\.[\w.\-]+)\b")
PHONE_RE = re.compile(r"(?i)\b(?:mobile|phone|ph|contact|tel)\b[\s.:\-]*(\+?\d[\d\s\-]{8,14}\d)")

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

# label -> regex fragment for the totals block
TOTAL_LABELS = {
    "subtotal": r"sub\s*total|taxable\s*(?:value|amount)|total\s*before\s*tax",
    "cgst": r"cgst",
    "sgst": r"sgst|utgst",
    "igst": r"igst",
    "other_charges": r"freight|shipping|packing|courier|delivery|other\s*charges|round\s*off",
    "grand_total": r"grand\s*total|invoice\s*total|net\s*(?:amount|payable)|amount\s*payable|total\s*amount",
}

# Only these mean the invoice is actually settled.
SETTLED_RE = re.compile(
    r"(?i)\b(paid\s*in\s*full|fully\s*paid|payment\s*received|cash\s*received|amount\s*received"
    r"|received\s*with\s*thanks|\bpaid\b(?!\s*(?:by|on\s*or|within|before))"
    r"|(?:upi|neft|rtgs|imps|cheque|chq|txn|transaction)\s*(?:ref|no|id)?\s*[.:\-#]?\s*\w{4,})"
)
# Describes intent, not a completed payment — must NOT mark the invoice settled.
INTENT_RE = re.compile(r"(?i)\b(payment\s*terms|due\s*on\s*receipt|net\s*\d+\s*days|credit\s*period)\b")

MODE_PATTERNS = [
    ("bank", r"(?i)\b(neft|rtgs|imps|upi|bank\s*transfer|online|cheque|chq|dd\b|demand\s*draft)"),
    ("cash", r"(?i)\bcash\b"),
]


def _normalise_year(year: str) -> int:
    value = int(year)
    if value < 100:
        # Two-digit years on invoices are this century.
        return 2000 + value
    return value


def _to_iso(day: str, month: str, year: str) -> Optional[str]:
    """Build an ISO date. Month may be numeric or a name. Returns None if implausible."""
    try:
        day_i = int(day)
    except (TypeError, ValueError):
        return None

    if month.isdigit():
        month_i = int(month)
    else:
        month_i = MONTHS.get(month[:3].lower(), 0)

    if not (1 <= day_i <= 31 and 1 <= month_i <= 12):
        return None
    return f"{_normalise_year(year):04d}-{month_i:02d}-{day_i:02d}"


def _extract_date(pattern: re.Pattern, text: str) -> Optional[str]:
    match = pattern.search(text)
    if not match:
        return None
    groups = match.groups()
    # Either the numeric triple (0-2) or the month-name triple (3-5) matched.
    if groups[0] is not None:
        return _to_iso(groups[0], groups[1], groups[2])
    if len(groups) > 3 and groups[3] is not None:
        return _to_iso(groups[3], groups[4], groups[5])
    return None


def normalise_gstin(candidate: str) -> Optional[str]:
    """Repair OCR glyph confusions in a 15-char GSTIN candidate.

    Scans read "09AABCU..." as "O9AABCU..." (letter O for zero) often enough that
    a strict pattern silently loses the supplier's GSTIN on every photographed
    invoice. Because a GSTIN's character class is fixed per position, confusions
    can be corrected without ambiguity. Returns None if the result still isn't a
    valid GSTIN, so nothing is invented.
    """
    if len(candidate) != 15:
        return None

    chars = list(candidate.upper())
    for index, char in enumerate(chars):
        if index in _GSTIN_DIGIT_POSITIONS and not char.isdigit():
            chars[index] = _TO_DIGIT.get(char, char)
        elif index in _GSTIN_LETTER_POSITIONS and not char.isalpha():
            chars[index] = _TO_LETTER.get(char, char)
        elif index == 13 and char != "Z":
            chars[index] = "Z" if char in {"2", "7"} else char

    repaired = "".join(chars)
    return repaired if GSTIN_RE.fullmatch(repaired) else None


def find_gstins(text: str) -> List[re.Match]:
    """All GSTIN occurrences in document order, OCR-tolerant.

    Returns match objects so callers can compare positions against the buyer
    anchor; use `normalise_gstin(m.group(1))` for the corrected value.
    """
    return [
        match
        for match in GSTIN_CANDIDATE_RE.finditer(text)
        if normalise_gstin(match.group(1)) is not None
    ]


def extract_gstins(text: str) -> Dict[str, Optional[str]]:
    """Separate seller from buyer GSTIN.

    The legacy code used one pattern for both, so buyer GSTIN was unreachable.
    Here: any GSTIN appearing after a "Bill To"/"Buyer"/"Consignee" anchor is the
    buyer's; the first GSTIN before that anchor is the seller's.
    """
    matches = find_gstins(text)
    if not matches:
        return {"seller": None, "buyer": None}

    anchor = BUYER_ANCHOR_RE.search(text)
    anchor_pos = anchor.start() if anchor else None

    if anchor_pos is None:
        # No buyer block to anchor on: fall back to document order, deduped.
        ordered = list(dict.fromkeys(normalise_gstin(m.group(1)) for m in matches))
        return {
            "seller": ordered[0] if ordered else None,
            "buyer": ordered[1] if len(ordered) > 1 else None,
        }

    seller = buyer = None
    for match in matches:
        value = normalise_gstin(match.group(1))
        if match.start() > anchor_pos:
            if buyer is None:
                buyer = value
        elif seller is None:
            seller = value

    if seller is None:
        # Every GSTIN sat after the anchor; treat the first as the seller's.
        seller = normalise_gstin(matches[0].group(1))
        buyer = None if buyer == seller else buyer

    return {"seller": seller, "buyer": buyer}


def state_code_from_gstin(gstin: Optional[str]) -> Optional[str]:
    """First two digits of a GSTIN are the state code (Vyapar/Tally convention)."""
    if gstin and len(gstin) >= 2 and gstin[:2].isdigit():
        return gstin[:2]
    return None


def extract_supplier_name(lines: List[str], seller_gstin: Optional[str]) -> Optional[str]:
    """Best-effort supplier name.

    Invoices almost always print the seller's name as the most prominent line at
    the top, above the buyer block. Take the first substantial line that isn't a
    document title, an address fragment, or a label.
    """
    noise = re.compile(
        r"(?i)^\s*(tax\s*invoice|invoice|bill\s*of\s*supply|proforma|original|duplicate"
        r"|triplicate|for\s+recipient|gstin|state|e-?way|irn|ack)\b"
    )
    for raw in lines[:12]:
        line = raw.strip(" |:-\t")
        if len(line) < 4 or len(line) > 80:
            continue
        if noise.match(line):
            continue
        if GSTIN_RE.search(line) or EMAIL_RE.search(line):
            continue
        if re.fullmatch(r"[\d\W]+", line):
            continue
        return line
    return None


def extract_invoice_number(text: str) -> Optional[str]:
    """Find the invoice number.

    A permissive pattern would match the "INVOICE" in a "TAX INVOICE" heading and
    return whatever word follows (typically the supplier's name), so candidates
    must contain a digit to be accepted.
    """
    for match in INVOICE_NO_RE.finditer(text):
        candidate = match.group(1).strip(" .:-")
        if candidate and _HAS_DIGIT_RE.search(candidate):
            return candidate
    return None


def extract_totals(text: str) -> Dict[str, Optional[float]]:
    """Pull the totals block. Each label takes the *last* match, since invoices
    often print a running subtotal before the final one."""
    from app.utils.purchase_invoice import parse_number

    totals: Dict[str, Optional[float]] = {}
    for key, label in TOTAL_LABELS.items():
        pattern = re.compile(
            r"(?i)\b(?:" + label + r")\b"
            # Skip an inline tax rate: "CGST 9% 90.00" must yield 90.00, not 9.
            r"\s*(?:@?\s*\d{1,2}(?:\.\d+)?\s*%)?"
            r"[^\d\-()]{0,24}?"
            r"((?:\(\s*)?(?:₹|rs\.?|inr)?\s*-?[\d,]+(?:\.\d{1,2})?(?:\s*\))?)"
        )
        found = pattern.findall(text)
        totals[key] = parse_number(found[-1]) if found else None
    return totals


def extract_payment(text: str) -> Dict[str, Optional[object]]:
    """Determine payment mode, biased hard toward 'credit'.

    In engine.createInvoice a payMode of cash/bank posts a second settlement PMT
    voucher, sets amountPaid and marks the invoice Paid. A wrong 'credit' costs
    the user one tap; a wrong 'cash' fabricates a payment in the ledger. So this
    reports settled only on explicit evidence of a *completed* payment, never on
    payment terms.
    """
    settled = bool(SETTLED_RE.search(text))
    if settled and INTENT_RE.search(text):
        # Ambiguous: terms present too. Only trust an unambiguous settlement marker.
        settled = bool(re.search(r"(?i)\b(paid\s*in\s*full|fully\s*paid|payment\s*received"
                                 r"|cash\s*received|amount\s*received)\b", text))

    if not settled:
        return {"mode": "credit", "is_settled": False}

    for mode, pattern in MODE_PATTERNS:
        if re.search(pattern, text):
            return {"mode": mode, "is_settled": True}
    return {"mode": "cash", "is_settled": True}


def extract_header_fields(text: str) -> Dict:
    """Extract everything outside the line-item table."""
    lines = [line for line in text.splitlines() if line.strip()]
    gstins = extract_gstins(text)
    seller_gstin = gstins["seller"]

    invoice_number = extract_invoice_number(text)
    email_match = EMAIL_RE.search(text)
    phone_match = PHONE_RE.search(text)

    return {
        "supplier": {
            "name": extract_supplier_name(lines, seller_gstin),
            "gstin": seller_gstin,
            "address": None,
            "phone": phone_match.group(1).strip() if phone_match else None,
            "email": email_match.group(1) if email_match else None,
            "state_code": state_code_from_gstin(seller_gstin),
        },
        "buyer_gstin": gstins["buyer"],
        "invoice": {
            "number": invoice_number,
            "date": _extract_date(INVOICE_DATE_RE, text),
            "due_date": _extract_date(DUE_DATE_RE, text),
        },
        "totals": extract_totals(text),
        "payment": extract_payment(text),
    }
