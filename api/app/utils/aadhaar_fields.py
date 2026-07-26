"""Aadhaar front-side field extraction from OCR text.

Replaces the fragile whole-image regexes previously inlined in helpers.py, which
had four defects:

  * Gender matched case-sensitively (``(MALE|FEMALE)``), so the usual mixed-case
    "Male"/"Female" printed on cards never matched.
  * Name took the first Title-case token in the whole OCR dump, which is almost
    always a header word ("Government", "India") rather than the person.
  * The Aadhaar number required exact ``dddd dddd dddd`` spacing.
  * DOB only matched ``DD/MM/YYYY``, missing "Year of Birth: 1990" cards.

There is no Aadhaar-trained detector, so this works on the whole-image OCR text
(the previous stock-COCO YOLO step localised nothing useful and only added
noise). Output keeps the SAME dict shape the mobile app already consumes
(``extracted_fields`` with list values, best candidate first) so no client
change is needed.
"""

import re
from typing import Dict, List

# A maximal run of 4-digit groups on ONE line, each separated by at most one
# non-digit (space / dash / dot / none — never a line break, so a VID on one
# line and the Aadhaar number on the next don't merge into a single run).
# Capturing the whole run then filtering to exactly 12 digits lets us reject a
# 16-digit VID while still accepting an Aadhaar number printed with any spacing
# (or none). Lookarounds stop us matching a fragment of a longer digit string.
_GROUP_SEQ_RE = re.compile(r"(?<!\d)(\d{4}(?:[^\d\r\n]?\d{4})+)(?!\d)")

# DOB as DD/MM/YYYY with any of / - . separators.
_DATE_RE = re.compile(r"\b(\d{2})[/\-.](\d{2})[/\-.](\d{4})\b")

# "Year of Birth: 1990" / "YOB 1990" — a bare year when no full date is printed.
_YOB_RE = re.compile(r"(?:year of birth|yob|birth)\D{0,10}(\d{4})", re.IGNORECASE)

# Case-insensitive; alternation order + word boundaries stop "male" matching
# inside "Female".
_GENDER_RE = re.compile(r"\b(female|male|transgender)\b", re.IGNORECASE)

_PIN_RE = re.compile(r"\b\d{6}\b")

# Tokens whose presence means a line is NOT a person's name.
_NAME_NOISE = (
    "government", "india", "unique", "identification", "authority", "uidai",
    "aadhaar", "aadhar", "vid", "dob", "birth", "year", "male", "female",
    "address", "www", "gov", "help", "mobile", "issue", "download", "enroll",
    "print", "date",
)


def _lines(text: str) -> List[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _extract_aadhaar_numbers(text: str) -> List[str]:
    """The 12-digit Aadhaar number, normalised to ``dddd dddd dddd``.

    Skips runs that aren't exactly 12 digits (e.g. a 16-digit VID).
    """
    for m in _GROUP_SEQ_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        if len(digits) == 12:
            return [f"{digits[0:4]} {digits[4:8]} {digits[8:12]}"]
    return []


def _extract_dob(text: str) -> List[str]:
    m = _DATE_RE.search(text)
    if m:
        return [f"{m.group(1)}/{m.group(2)}/{m.group(3)}"]
    y = _YOB_RE.search(text)
    if y:
        return [y.group(1)]  # year only; the user completes day/month in the form
    return []


def _extract_gender(text: str) -> List[str]:
    m = _GENDER_RE.search(text)
    return [m.group(1).capitalize()] if m else []


def _is_name_line(line: str) -> bool:
    low = line.lower()
    if any(tok in low for tok in _NAME_NOISE):
        return False
    if re.search(r"\d", line):  # a name has no digits
        return False
    if len(re.sub(r"[^A-Za-z]", "", line)) < 3:
        return False
    words = [w for w in re.split(r"\s+", line) if w]
    if not 1 <= len(words) <= 5:
        return False
    return all(re.fullmatch(r"[A-Za-z.]+", w) for w in words)


def _extract_names(text: str) -> List[str]:
    """The person's name — the name-like line just above the DOB/gender line.

    Anchoring to the DOB/gender row avoids returning a header ("Government of
    India") the way "first Title-case token" did.
    """
    lines = _lines(text)
    anchor = None
    for i, ln in enumerate(lines):
        if _DATE_RE.search(ln) or _YOB_RE.search(ln) or _GENDER_RE.search(ln):
            anchor = i
            break

    candidates: List[str] = []
    if anchor is not None:
        for ln in reversed(lines[:anchor]):
            if _is_name_line(ln):
                candidates.append(ln)
                break
    if not candidates:
        for ln in lines:
            if _is_name_line(ln):
                candidates.append(ln)
                break
    return candidates[:1]


def _extract_address(text: str) -> List[str]:
    """Best-effort address: the block from an "Address" label to the 6-digit PIN."""
    lines = _lines(text)
    start = 0
    for i, ln in enumerate(lines):
        if re.search(r"\baddress\b", ln, re.IGNORECASE):
            start = i
            break

    collected: List[str] = []
    for ln in lines[start:]:
        cleaned = re.sub(r"(?i)^address\s*[:\-]?\s*", "", ln).strip(" ,")
        if cleaned:
            collected.append(cleaned)
        if _PIN_RE.search(ln):
            break

    if collected and any(_PIN_RE.search(c) for c in collected):
        return [", ".join(collected)]
    return []


def extract_fields(ocr_text: str) -> Dict[str, List[str]]:
    """Extract Aadhaar fields, keeping the app's expected ``extracted_fields`` shape."""
    return {
        "Aadhar Numbers": _extract_aadhaar_numbers(ocr_text),
        "Date of Birth": _extract_dob(ocr_text),
        "Gender": _extract_gender(ocr_text),
        "Mobile Numbers": [],  # kept for output-shape compatibility
        "Names": _extract_names(ocr_text),
        "address": _extract_address(ocr_text),
    }
