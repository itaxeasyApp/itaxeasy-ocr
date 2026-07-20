"""Purchase-invoice extraction.

Recovers line items from an invoice by geometry rather than by regex: every word
carries x/y coordinates, so rows come from y-clustering and columns come from the
x-positions of the header row. Works the same on a digital PDF (pdfplumber gives
exact coordinates) and on a photo (pytesseract gives noisy ones).

Same technique as `_f16_extract_parties_impl` in helpers.py, applied to a table.

Everything above `parse_purchase_invoice` is pure and unit-testable; only the
orchestrator touches the filesystem.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Word:
    """A single OCR/PDF word with its bounding box."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


Row = List[Word]

# Column keywords, longest-first within each group so "unit price" wins over "price".
COLUMN_KEYWORDS: Dict[str, List[str]] = {
    "description": ["description", "particulars", "item name", "item", "goods", "product"],
    "hsn_sac": ["hsn/sac", "hsn", "sac"],
    "quantity": ["quantity", "qty"],
    "rate": ["unit price", "rate", "price", "mrp"],
    "discount": ["discount", "disc"],
    "tax_percent": ["gst%", "gst %", "tax%", "tax %", "gst", "igst", "cgst"],
    "amount": ["amount", "value", "total"],
}

# A row matching any of these ends the table.
TERMINATOR_RE = re.compile(
    r"\b(sub\s*total|grand\s*total|total\s+amount|taxable\s+value|amount\s+in\s+words"
    r"|terms\s+and\s+conditions|declaration|for\s+.*\bauthoris?ed\s+signator)",
    re.IGNORECASE,
)

# Standalone "total" only terminates when the row has no description-side content.
BARE_TOTAL_RE = re.compile(r"^\W*total\b", re.IGNORECASE)


def parse_number(raw: Optional[str]) -> Optional[float]:
    """Parse an invoice numeric. Handles Indian grouping, currency, and (1.00) negatives.

    Returns None for anything that isn't a number, so callers can leave the field
    blank rather than guess.
    """
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None

    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1]

    # Drop currency symbols/codes, unit suffixes, and thousands separators.
    # The trailing dot is consumed *after* the word boundary, otherwise "Rs. 99"
    # leaves a stray "." that later reads as a decimal point ("Rs. 99" -> 0.99).
    s = re.sub(r"(?i)\b(inr|rs|cr|dr)\b\.?", "", s)
    s = s.replace("₹", "").replace(",", "").replace("%", "").strip()
    s = re.sub(r"[^0-9.\-]", "", s)

    if not s or s in {"-", ".", "-."}:
        return None
    # Reject multiple decimal points (OCR noise like "1.2.3").
    if s.count(".") > 1:
        return None

    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def group_rows(words: List[Word], tol_ratio: float = 0.6) -> List[Row]:
    """Cluster words into visual rows by y-centre.

    Tolerance scales with median word height so it adapts to page DPI instead of
    assuming a fixed pixel gap.
    """
    real = [w for w in words if w.text and w.text.strip()]
    if not real:
        return []

    heights = sorted(w.height for w in real if w.height > 0)
    median_h = heights[len(heights) // 2] if heights else 10.0
    tol = max(median_h * tol_ratio, 1.0)

    rows: List[Row] = []
    for word in sorted(real, key=lambda w: (w.cy, w.x0)):
        for row in reversed(rows):
            if abs(row[0].cy - word.cy) <= tol:
                row.append(word)
                break
        else:
            rows.append([word])

    for row in rows:
        row.sort(key=lambda w: w.x0)
    rows.sort(key=lambda r: min(w.cy for w in r))
    return rows


def row_text(row: Row) -> str:
    return " ".join(w.text for w in row).strip()


def _match_columns(row: Row) -> Dict[str, Word]:
    """Map column name -> the header word that names it, for one candidate row."""
    matched: Dict[str, Word] = {}
    used: set = set()

    # Try multi-word keywords against the joined row first, then single words.
    for column, keywords in COLUMN_KEYWORDS.items():
        for keyword in keywords:
            found = None
            if " " in keyword or "/" in keyword:
                parts = keyword.split()
                for i, word in enumerate(row):
                    if id(word) in used:
                        continue
                    window = " ".join(w.text for w in row[i : i + len(parts)]).lower()
                    if window.strip(" .:").replace(" ", "") == keyword.replace(" ", ""):
                        found = word
                        break
            else:
                for word in row:
                    if id(word) in used:
                        continue
                    if word.text.lower().strip(" .:#%()") == keyword:
                        found = word
                        break
            if found is not None:
                matched[column] = found
                used.add(id(found))
                break
    return matched


def find_header_row(rows: List[Row]) -> Optional[Tuple[int, Dict[str, Word]]]:
    """Locate the table header. Returns (row index, column -> header word).

    Requires at least two matched columns including one of amount/rate/quantity,
    which keeps prose lines that happen to contain "total" from being read as a
    header.
    """
    best: Optional[Tuple[int, Dict[str, Word]]] = None
    for index, row in enumerate(rows):
        matched = _match_columns(row)
        if len(matched) < 2:
            continue
        if not ({"amount", "rate", "quantity"} & matched.keys()):
            continue
        if best is None or len(matched) > len(best[1]):
            best = (index, matched)
    return best


def build_column_bands(matched: Dict[str, Word]) -> Dict[str, Tuple[float, float]]:
    """Turn header word positions into x-ranges covering the full page width.

    Boundaries sit midway between adjacent header words; the outermost bands run
    to infinity so nothing falls off the edge of the table.
    """
    ordered = sorted(matched.items(), key=lambda kv: kv[1].cx)
    bands: Dict[str, Tuple[float, float]] = {}
    for i, (column, word) in enumerate(ordered):
        lo = float("-inf") if i == 0 else (ordered[i - 1][1].x1 + word.x0) / 2
        hi = float("inf") if i == len(ordered) - 1 else (word.x1 + ordered[i + 1][1].x0) / 2
        bands[column] = (lo, hi)
    return bands


def assign_to_columns(row: Row, bands: Dict[str, Tuple[float, float]]) -> Dict[str, str]:
    """Bucket a row's words into columns by x-centre."""
    cells: Dict[str, List[str]] = {column: [] for column in bands}
    for word in row:
        for column, (lo, hi) in bands.items():
            if lo <= word.cx < hi:
                cells[column].append(word.text)
                break
    return {column: " ".join(parts).strip() for column, parts in cells.items()}


def is_terminator(row: Row, bands: Dict[str, Tuple[float, float]]) -> bool:
    """True when this row ends the line-item table."""
    text = row_text(row)
    if TERMINATOR_RE.search(text):
        return True
    # A bare "Total ..." row with nothing in the description column is a summary line.
    if BARE_TOTAL_RE.match(text):
        return True
    if "description" in bands:
        cells = assign_to_columns(row, bands)
        if not cells.get("description") and re.search(r"(?i)\btotal\b", text):
            return True
    return False


def _is_line_item(cells: Dict[str, str]) -> bool:
    """A real line needs a description and at least one number."""
    if not cells.get("description", "").strip():
        return False
    return any(
        parse_number(cells.get(column)) is not None
        for column in ("quantity", "rate", "amount")
    )


def _is_wrapped_description(cells: Dict[str, str]) -> bool:
    """A continuation of the previous item's name: text only, no numerics anywhere."""
    if not cells.get("description", "").strip():
        return False
    return all(
        parse_number(cells.get(column)) is None
        for column in ("quantity", "rate", "amount", "discount")
    )


def extract_line_items(rows: List[Row]) -> Tuple[List[Dict], bool]:
    """Extract line items from pre-grouped rows.

    Returns (lines, table_found). table_found is False when no header row was
    located — the caller should report that rather than returning an empty table
    as if the invoice had no items.
    """
    header = find_header_row(rows)
    if header is None:
        return [], False

    header_index, matched = header
    bands = build_column_bands(matched)
    lines: List[Dict] = []

    for row in rows[header_index + 1 :]:
        if is_terminator(row, bands):
            break

        cells = assign_to_columns(row, bands)

        if _is_line_item(cells):
            lines.append(
                {
                    "item_name": cells.get("description", "").strip() or None,
                    "hsn_sac": cells.get("hsn_sac", "").strip() or None,
                    "quantity": parse_number(cells.get("quantity")),
                    "rate": parse_number(cells.get("rate")),
                    "discount": parse_number(cells.get("discount")),
                    "tax_percent": parse_number(cells.get("tax_percent")),
                    "amount": parse_number(cells.get("amount")),
                }
            )
        elif lines and _is_wrapped_description(cells):
            # Item name wrapped onto a second visual line.
            extra = cells["description"].strip()
            previous = lines[-1]["item_name"]
            lines[-1]["item_name"] = f"{previous} {extra}".strip() if previous else extra

    return lines, True


# --------------------------------------------------------------------------
# Word sources. Everything below touches the filesystem / external binaries and
# is imported lazily so the pure core above stays testable without them.
# --------------------------------------------------------------------------

# Tesseract keeps low-confidence guesses that are usually noise.
MIN_OCR_CONFIDENCE = 30


def words_from_pdf_page(page) -> List[Word]:
    """Words from a pdfplumber page's text layer. Exact coordinates, no OCR error."""
    words = []
    for item in page.extract_words(use_text_flow=False, keep_blank_chars=False):
        words.append(
            Word(
                text=item["text"],
                x0=float(item["x0"]),
                y0=float(item["top"]),
                x1=float(item["x1"]),
                y1=float(item["bottom"]),
            )
        )
    return words


def words_from_image(image) -> List[Word]:
    """Words from a PIL image via Tesseract, with bounding boxes."""
    import pytesseract
    from pytesseract import Output

    data = pytesseract.image_to_data(image, output_type=Output.DICT)
    words = []
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError):
            confidence = -1.0
        if confidence >= 0 and confidence < MIN_OCR_CONFIDENCE:
            continue
        left, top = float(data["left"][i]), float(data["top"][i])
        words.append(
            Word(text, left, top, left + float(data["width"][i]), top + float(data["height"][i]))
        )
    return words


def extract_words(file_path: str, content_type: str) -> Tuple[List[List[Word]], str]:
    """Return (words per page, source label).

    For PDFs the text layer is tried first — it is exact and free. Any page that
    yields no words is a scan, so that page falls back to OCR. A document can mix
    both without the caller caring.
    """
    if content_type == "application/pdf":
        import pdfplumber

        pages: List[List[Word]] = []
        needed_ocr = False
        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                pages.append(words_from_pdf_page(page))

        if any(not page for page in pages):
            from pdf2image import convert_from_path

            needed_ocr = True
            images = convert_from_path(file_path, dpi=300)
            for index in range(min(page_count, len(images))):
                if not pages[index]:
                    pages[index] = words_from_image(images[index])

        source = "mixed" if (needed_ocr and any(pages)) else ("ocr" if needed_ocr else "pdf_text")
        return pages, source

    from PIL import Image

    with Image.open(file_path) as image:
        return [words_from_image(image)], "ocr"


def page_text(rows: List[Row]) -> str:
    """Reconstruct reading-order text from rows, for the regex-based field pass."""
    return "\n".join(row_text(row) for row in rows)


def parse_purchase_invoice(file_path: str, content_type: str) -> Dict:
    """Full extraction: header fields, line items, totals, payment.

    Never raises for extraction failure — returns the structure with nulls and a
    `meta.table_found` flag so the app can prefill what it has and let the user
    complete the rest.
    """
    from app.utils.invoice_fields import extract_header_fields

    pages, source = extract_words(file_path, content_type)

    all_rows: List[Row] = []
    text_parts: List[str] = []
    lines: List[Dict] = []
    table_found = False

    for words in pages:
        rows = group_rows(words)
        all_rows.extend(rows)
        text_parts.append(page_text(rows))

        page_lines, found = extract_line_items(rows)
        if found:
            table_found = True
            lines.extend(page_lines)

    full_text = "\n".join(text_parts)
    header = extract_header_fields(full_text)

    return {
        "supplier": header["supplier"],
        "buyer_gstin": header["buyer_gstin"],
        "invoice": header["invoice"],
        "lines": lines,
        "totals": header["totals"],
        "payment": header["payment"],
        "notes": None,
        "meta": {
            "source": source,
            "pages": len(pages),
            "table_found": table_found,
            "line_count": len(lines),
        },
    }
