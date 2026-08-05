import aiofiles
from pdf2image import convert_from_path
from fastapi import HTTPException, FastAPI, UploadFile, File
from typing import List, Dict
import os
import cv2
import pytesseract
import numpy as np
import re
import uuid
from ultralytics import YOLO
from app.utils.aadhaar_fields import extract_fields
from form16_parser import build_parser, Parser
import traceback
import torch
import json
import torch.serialization as torch_serialization
from PIL import Image

# Register Ultralytics classes for PyTorch 2.6+ safe deserialization
try:
    # Main class referenced by YOLO checkpoints
    from ultralytics.nn.tasks import DetectionModel as UltralyticsDetectionModel
    torch_serialization.add_safe_globals([UltralyticsDetectionModel])
except Exception as _e:
    print("Warning: could not register Ultralytics DetectionModel for torch safe load:", _e)

# Also allow legacy module paths used by older checkpoints (best-effort)
try:
    from ultralytics.yolo.engine.model import YOLO as LegacyYOLO  # type: ignore
    torch_serialization.add_safe_globals([LegacyYOLO])
except Exception:
    pass

# Add a few common torch.nn classes often referenced in YOLO checkpoints
try:
    from torch.nn.modules.container import Sequential, ModuleList
    from torch.nn import Conv2d, BatchNorm2d, SiLU, ReLU, LeakyReLU, Linear
    torch_serialization.add_safe_globals([
        Sequential, ModuleList, Conv2d, BatchNorm2d, SiLU, ReLU, LeakyReLU, Linear
    ])
except Exception:
    pass

# Fallback: for legacy checkpoints on PyTorch >=2.6, force weights_only=False
# SECURITY NOTE: Only enable this if you trust the .pt files in app/utils/models
try:
    _orig_torch_load = torch.load
    def _torch_load_legacy(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _torch_load_legacy  # type: ignore
except Exception as _e:
    print("Warning: could not patch torch.load to weights_only=False:", _e)

# FastAPI app initialization
app = FastAPI()
print(YOLO)
# Load the YOLO models. Only PAN has a purpose-trained detector (best.pt).
# Aadhaar has no trained model, so its fields are read from whole-image OCR text
# by app.utils.aadhaar_fields.extract_fields (the old stock-COCO yolov8n step
# localised nothing useful and only added noise).
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
best_model_path = os.path.join(MODEL_DIR, 'best.pt')
print(best_model_path)
# Verify paths
if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory does not exist: {MODEL_DIR}")
if not os.path.isfile(best_model_path):
    raise FileNotFoundError(f"PAN model not found: {best_model_path}")

# Configure device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)

# Load models
try:
    model_pan = YOLO(best_model_path).to(device)
    print("PAN model loaded successfully.",model_pan)
except Exception as e:
    print("Error loading models:", e)
    raise

def _safe_filename(raw: str) -> str:
    """Build a filesystem-safe name from a client-supplied filename.

    The uploaded name is attacker-controlled and `./uploads` is bind-mounted from
    the host, so using it directly allows path traversal via "../". Keep only the
    basename, strip anything unusual, and prefix a random token so concurrent
    uploads of the same name cannot clobber each other.
    """
    base = os.path.basename(raw or "").strip() or "upload"
    base = base.replace("\\", "/").split("/")[-1]
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    base = base.lstrip(".") or "upload"
    return f"{uuid.uuid4().hex}_{base[:80]}"


async def save_file(file, folder: str) -> str:
    """Save uploaded file to the specified folder under a sanitised name."""
    os.makedirs(folder, exist_ok=True)  # Ensure the folder exists
    file_location = os.path.join(folder, _safe_filename(file.filename))
    async with aiofiles.open(file_location, "wb") as out_file:
        content = await file.read()
        await out_file.write(content)
    return file_location

def convert_pdf_pages_to_images(pdf_path: str, output_folder: str, start_page: int = 0, end_page: int = None) -> list:
    """
    Convert a range of PDF pages to images and save them to the output folder.
    """
    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)

    # Default end_page to last page if not specified
    if end_page is None:
        end_page = len(convert_from_path(pdf_path))  # Get total number of pages
    
    # Convert specified pages to images
    image_paths = []
    for page_number in range(start_page, end_page):
        images = convert_from_path(pdf_path, first_page=page_number + 1, last_page=page_number + 1)
        if not images:
            raise ValueError(f"No images extracted from page {page_number + 1}")
        
        image_path = os.path.join(output_folder, f"page_{page_number + 1}.jpg")
        images[0].save(image_path, "JPEG")
        image_paths.append(image_path)

    return image_paths
def convert_pdf_to_images(pdf_path: str, output_folder: str) -> List[str]:
    """Convert PDF to images (all pages) and save them."""
    os.makedirs(output_folder, exist_ok=True)
    images = convert_from_path(pdf_path)
    if not images:
        raise ValueError("No images extracted from the PDF.")
    
    image_paths = []
    for idx, image in enumerate(images):
        image_path = os.path.join(output_folder, f"page_{idx + 1}.jpg")
        image.save(image_path, "JPEG")
        image_paths.append(image_path)
    return image_paths

async def process_pan_image(file_path: str) -> Dict:
    """
    Process a PAN card image: perform YOLO detection, OCR extraction, and return the results.
    This function handles:
    1. Image preprocessing
    2. YOLO inference for detecting regions
    3. Tesseract OCR for text extraction
    """
    try:
        # Step 1: Read the image from the file path
        image = cv2.imread(file_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Unable to read the image from the provided path.")
        
        # Step 2: Perform YOLO inference (assuming you have a loaded YOLO model)
        results = model_pan.predict(file_path)
        # Check if any regions were detected
        if not results[0].boxes:
            raise HTTPException(status_code=404, detail="No regions detected in the PAN image.")
        
        # Extract the boxes and other relevant data
        boxes = results[0].boxes
        
        # Step 3: Extract text from detected bounding boxes using Tesseract
        extracted_texts = []
        
        for box in boxes:
            # Get the bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Convert to integers
            cropped_region = image[y1:y2, x1:x2]  # Crop the region using bounding box coordinates
            
            # Step 4: Preprocess the cropped region (convert to grayscale)
            gray_cropped = cv2.cvtColor(cropped_region, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
            
            # Step 5: Extract text using Tesseract OCR
            text = pytesseract.image_to_string(gray_cropped, config='--psm 6')  # psm 6 assumes a block of text
            
            # Append the result to the list
            extracted_texts.append({
                "label": model_pan.names[int(box.cls)],  # Get label from model using class index
                "text": text.strip()                    # Extracted text
            })
            print(extracted_texts)
        return extracted_texts

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PAN image: {str(e)}")

def rotate_image(image, angle: int) -> np.ndarray:
    """Rotate the image by a specific angle."""
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, rotation_matrix, (w, h), flags=cv2.INTER_LINEAR)
    return rotated_image

# Function to find the angle where the OCR text is most readable
def deskew_by_readability(image, max_angle: int = 10, step: int = 1) -> np.ndarray:
    best_angle = 0
    best_text = ""
    max_text_length = 0

    for angle in range(-max_angle, max_angle + 1, step):
        rotated_image = rotate_image(image, angle)
        text = pytesseract.image_to_string(rotated_image)

        if len(text) > max_text_length:
            best_text = text
            best_angle = angle
            max_text_length = len(text)

    return rotate_image(image, best_angle)

# Function to process uploaded image and extract Aadhar fields
def process_image(image_path: str) -> Dict[str, List[str]]:
    """Deskew, OCR the whole Aadhaar image, and extract the fields.

    Field parsing lives in app.utils.aadhaar_fields.extract_fields (pure +
    unit-tested). Returns the ``extracted_fields`` dict the mobile app consumes.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise HTTPException(status_code=400, detail="Unable to read the image from the provided path.")

    # Deskew for better OCR accuracy, then read the whole card.
    image = deskew_by_readability(image)
    ocr_text = pytesseract.image_to_string(image)

    return extract_fields(ocr_text)

# Form 16 parsing function (already defined)
parser = build_parser()


# ── Robustness patch for form16-parser ────────────────────────────────────────
# The library validates a Part-B row by calling len() on column 1 directly, so a
# Form 16 that contains an empty (None) cell crashes with
# "object of type 'NoneType' has no len()". Reapply the library's own logic with
# a None guard so such rows are simply treated as invalid instead of crashing.
def _safe_is_valid_part_b_row(row):
    query = row[1] if len(row) > 1 and row[1] is not None else ""
    if len(query) > 100:
        query = query[:3]
    if query == "":
        query = "__".join(
            str(c).lower().replace("\n", "").replace(" ", "")
            for c in row[1:]
            if c is not None
        )
    return query in Parser.VALID_ROW_QUERIES_PARTB


Parser.is_valid_part_b_row = staticmethod(_safe_is_valid_part_b_row)


# ── Sanitize table cells at the source ────────────────────────────────────────
# PyMuPDF can emit empty cells as None, and the parser calls len()/string ops on
# cells directly (row[1], cell.replace(...), etc.). Coerce None/NaN cells to ""
# when a Table's dataframe is set, so anomalous empty cells behave like the
# ordinary empty ("") cells the parser already handles — this removes the whole
# "object of type 'NoneType' has no len()" class of crashes at one chokepoint.
import pandas as _pd
from form16_parser.table import Table as _Table

_dataframe_prop = _Table.dataframe


def _safe_dataframe_setter(self, new_dataframe):
    if isinstance(new_dataframe, _pd.DataFrame):
        self._dataframe = new_dataframe.where(_pd.notna(new_dataframe), "")
    else:
        raise ValueError("Data must be a pandas DataFrame")


_Table.dataframe = property(_dataframe_prop.fget, _safe_dataframe_setter)


# ── OCR-based Form 16 extractor (robust fallback) ─────────────────────────────
# form16_parser reads the PDF's embedded table structure by fixed positions, so
# it breaks on merged / re-saved / scanned Form 16s. This extractor instead
# renders each page and runs Tesseract (the same OCR path used for PAN, GST and
# bank statements), then pulls the standard TRACES Form 16 fields out of the
# text. It is unaffected by how the PDF was saved. Returns flat snake_case keys
# that the API normalizer already understands.

# Matches a rupee amount incl. common OCR quirks: "836797 .00", "1,195,534.00".
# The trailing (?!\d) stops a row number running into its own amount: in a text
# layer "3. 836797.00" would otherwise match as "3. 83" (→ 3.83) and swallow the
# real figure. Requiring the paise to end the number forces the match onto
# "836797.00" instead.
_F16_AMT = r'([0-9][0-9,]*\s*\.\s*[0-9]{2})(?!\d)'


def _f16_to_amount(raw):
    if raw is None:
        return None
    try:
        return float(str(raw).replace(" ", "").replace(",", ""))
    except ValueError:
        return None


def _f16_amounts_after(text, label, count=1):
    """Up to `count` amounts appearing after `label` on the SAME line.

    Amounts require a decimal ("\\.dd"), so digits inside the label text itself
    (e.g. "17(1)", "(13+15+16-14)") are skipped rather than mis-captured.
    """
    pattern = label + r'[^\n]*?' + (r'[^\n]*?'.join([_F16_AMT] * count))
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return [None] * count
    return [_f16_to_amount(g) for g in m.groups()]


def _f16_amount_after(text, label):
    return _f16_amounts_after(text, label, 1)[0]


def _f16_amounts_near(text, label, count=1, window=120):
    """Up to `count` amounts shortly after `label`, allowing line breaks between.

    OCR flattens a table row onto one line, so the same-line search above finds
    its figures. A PDF text layer keeps each cell separate, so a wrapped label
    and its amounts land on different reconstructed lines — e.g. the 80CCD(2)
    figures sit on the "(f)" row between the two halves of its label. The window
    is deliberately tight so a miss cannot silently borrow the next row's number.
    """
    pattern = label + r'.{0,' + str(window) + r'}?' + (r'.{0,30}?'.join([_F16_AMT] * count))
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if not m:
        return [None] * count
    return [_f16_to_amount(g) for g in m.groups()]


def _f16_line_text(words):
    # words are (text, left, top, right) tuples; join the TEXT, ordered left→right.
    return " ".join(w[0] for w in sorted(words, key=lambda w: w[1])).strip()


def _f16_phone(text):
    """Best-effort contact number: an Indian +(91) landline or a 10-digit mobile."""
    m = re.search(r'(\+?\(?\s*91\s*\)?[\s-]?\d{2,4}[\s-]?\d{6,8})', text)
    if m:
        return re.sub(r'\s+', '', m.group(1))
    m = re.search(r'(?<!\d)([6-9]\d{9})(?!\d)', text)
    return m.group(1) if m else None


def _f16_extract_parties(img):
    """Return (employer_name, employer_address, employee_name, employee_address)
    from the two-column identity block on page 1. Best-effort — returns all-None if
    anything goes wrong (name extraction must never break the whole parse).
    """
    try:
        return _f16_extract_parties_impl(img)
    except Exception:
        return None, None, None, None


def _f16_extract_parties_impl(img):
    from pytesseract import Output
    d = pytesseract.image_to_data(img, output_type=Output.DICT)
    words = [
        (d["text"][i].strip(), d["left"][i], d["top"][i], d["left"][i] + d["width"][i])
        for i in range(len(d["text"])) if d["text"][i].strip()
    ]

    # The two "Name and address of the …" headers anchor the column x-range.
    name_words = [(x, y) for (t, x, y, r) in words if t.lower() == "name"]
    if len(name_words) < 2:
        return None, None, None, None
    lo = min(x for x, y in name_words)
    hi = max(x for x, y in name_words)
    header_top = min(y for x, y in name_words if x == hi)
    # Block ends at the "…PAN of the Deductor" row.
    deductor_tops = [y for (t, x, y, r) in words if t.lower().startswith("deductor") and y > header_top]
    end_top = min(deductor_tops, default=header_top + 500)

    band = [w for w in words if header_top < w[2] < end_top]
    if not band:
        return None, None, None, None

    # Column boundary = middle of the WIDEST horizontal gutter between the columns.
    # This is robust to wide address lines, unlike a fixed offset from the header.
    spans = sorted((w[1], w[3]) for w in band)
    boundary = (lo + hi) / 2
    best_gap = 0
    cover = spans[0][1]
    for l, r in spans[1:]:
        mid = (cover + l) / 2
        if l - cover > best_gap and lo < mid < hi:
            best_gap = l - cover
            boundary = mid
        cover = max(cover, r)

    # Cluster band words into visual rows, split each row at the boundary.
    band.sort(key=lambda w: w[2])
    rows = []
    for w in band:
        if rows and abs(w[2] - rows[-1][0]) <= 14:
            rows[-1][1].append(w)
        else:
            rows.append([w[2], [w]])

    employer_lines, employee_lines = [], []
    for _, row_words in rows:
        left = [w for w in row_words if w[1] < boundary]
        right = [w for w in row_words if w[1] >= boundary]
        if left:
            employer_lines.append(_f16_line_text(left))
        if right:
            employee_lines.append(_f16_line_text(right))

    def norm(s):
        return re.sub(r'[^a-z0-9]', '', s.lower())

    def name_and_address(lines):
        lines = [ln for ln in lines if len(ln) >= 3]
        if not lines:
            return None, None
        name = lines[0]
        name_key = norm(name)
        addr = []
        for ln in lines[1:]:
            low = ln.lower()
            # Drop contact/label rows and the repeated name line.
            if any(b in low for b in ("pan of", "reference no", "payment order", "tan of", "@")):
                continue
            ln = re.sub(r'\+?\(?\s*91\s*\)?[\s-]?\d{2,4}[\s-]?\d{6,8}', '', ln)  # strip phone
            ln = ln.strip(" ,-")
            if not ln or (name_key and name_key in norm(ln)):
                continue
            addr.append(ln)
        return name, (", ".join(addr) or None)

    emp_name, emp_addr = name_and_address(employer_lines)
    eme_name, eme_addr = name_and_address(employee_lines)
    return emp_name, emp_addr, eme_name, eme_addr


def _f16_pdf_text_layer(file_path: str):
    """The PDF's embedded text, when it has any.

    A TRACES Form 16 is a text PDF — the exact characters are already in the
    file. Rendering it to an image and running Tesseract re-derives those
    characters from pixels, which can silently misread one: in production a "2"
    came back as a "9" and inflated a Chapter VI-A total from ₹2,05,754 to
    ₹9,05,754, because the Tesseract build in the container differs from the one
    used in development. Reading the text layer removes that entire class of
    error and makes the result independent of the OCR engine's version.

    Genuinely scanned Form 16s carry no text layer and still fall through to OCR.
    """
    try:
        import pymupdf  # ships with form16_parser
    except ImportError:
        return None

    # Rebuild visual lines from word coordinates rather than using the default
    # reading-order text. Every amount regex here expects "<label> … <amount>"
    # on ONE line, which is how the OCR output reads; plain get_text() breaks a
    # table row across several lines and every lookup then misses.
    try:
        with pymupdf.open(file_path) as doc:
            lines = []
            for page in doc:
                rows = {}
                for x0, y0, _x1, _y1, word, *_rest in page.get_text("words"):
                    # Group by baseline, tolerating sub-pixel drift within a row.
                    rows.setdefault(round(y0 / 3), []).append((x0, word))
                for key in sorted(rows):
                    lines.append(" ".join(w for _x, w in sorted(rows[key])))
            text = "\n".join(lines)
    except Exception:
        return None

    # A scanned page yields a few stray characters at most; a real Form 16 body
    # carries hundreds of digits. Require enough signal before trusting it.
    if len(re.findall(r"\d", text)) < 100:
        return None
    return text


def parse_form16_ocr(file_path: str) -> dict:
    """Text-layer (preferred) or OCR + regex extraction of a Form 16.

    Robust to merged / re-saved / scanned PDFs, which is where the structured
    `form16_parser` gives up.
    """
    text = _f16_pdf_text_layer(file_path)
    extraction_method = "text"
    pages = None
    if text is None:
        pages = convert_from_path(file_path, 300)  # 300 DPI for reliable OCR
        text = "\n".join(pytesseract.image_to_string(pg) for pg in pages)
        extraction_method = "ocr"

    def find(*patterns):
        for p in patterns:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                return m.group(1).strip()
        return None

    # Identity
    # The label and the year can be separated by a row marker or a wrapped cell,
    # so tolerate a little text between them instead of returning nothing.
    assessment_year = find(r'Assessment\s+Year[^0-9]{0,25}(\d{4}\s*[-–—]\s*\d{2,4})')
    if assessment_year:
        assessment_year = re.sub(r'\s+', '', assessment_year)
    employee_pan = find(
        r'PAN of (?:the )?Employee[^A-Z0-9\n]*([A-Z]{5}[0-9]{4}[A-Z])',
        r'\b([A-Z]{5}[0-9]{4}[A-Z])\b',  # fallback: any valid PAN in the text
    )
    tan = find(
        r'TAN of (?:Employer|the Deductor)[^A-Z0-9\n]*([A-Z]{4}[0-9]{5}[A-Z])',
        r'\b([A-Z]{4}[0-9]{5}[A-Z])\b',
    )

    # Employer PAN via the deductor/TAN/employee-PAN triplet line
    # ("PANNOTREQD  DELO03601D  BPGPK0031K"). The deductor PAN may be a real PAN or
    # a placeholder like PANNOTREQD / PANNOTAVBL for government deductors.
    employer_pan = None
    triplet = re.search(
        r'\b(PANNOT[A-Z]+|[A-Z]{5}[0-9]{4}[A-Z])\s+([A-Z]{4}[0-9]{5}[A-Z])\s+([A-Z]{5}[0-9]{4}[A-Z])\b',
        text,
    )
    if triplet:
        employer_pan = triplet.group(1)
        tan = tan or triplet.group(2)
        employee_pan = employee_pan or triplet.group(3)
    if not employer_pan:
        employer_pan = find(r'PAN of the Deductor[^A-Z0-9\n]*([A-Z]{5}[0-9]{4}[A-Z]|PANNOT[A-Z]+)')

    # Employer / employee name + address (two-column block on page 1, split by word
    # position), and a contact number.
    if pages is None:
        # The identity block is read positionally off the rendered page, so
        # page 1 is still needed even when the body text came from the text
        # layer. Only the first page is rendered — the rest are not used here.
        pages = convert_from_path(file_path, 300, first_page=1, last_page=1)
    employer_name, employer_address, employee_name, employee_address = _f16_extract_parties(pages[0])
    phone = _f16_phone(text)

    # Salary. Combine current-employer 17(1) with any other-employer salary so
    # gross stays consistent with "income chargeable" (gross − standard ded.).
    gross_17_1 = _f16_amount_after(text, r'Salary as per provisions contained in section')
    salary_other = _f16_amount_after(text, r'salary received from other employer')
    gross_salary = (gross_17_1 + (salary_other or 0)) if gross_17_1 is not None else None
    standard_deduction = _f16_amount_after(text, r'Standard deduction under section')
    income_chargeable = _f16_amount_after(text, r'Income chargeable under the head')
    gross_total_income = _f16_amount_after(text, r'Gross total income')

    # Chapter VI-A deductions — the "deductible amount" is the last number on the line.
    section_80c = _f16_amounts_after(text, r'Total deduction under section 80C', 2)[-1]
    section_80d = _f16_amounts_after(text, r'health insurance premia under section', 2)[-1]
    if section_80d is None:  # label and figures on separate lines in a text layer
        section_80d = _f16_amounts_near(text, r'health insurance premia under section', 2)[-1]
    section_80ccd1b = _f16_amounts_after(text, r'paid\s*/?\s*deposited to notified', 2)[-1]
    chapter_via_total = _f16_amount_after(text, r'Aggregate of deductible amount under Chapter')

    # Tax computation
    taxable_income = _f16_amount_after(text, r'Total taxable income')
    tax_on_total_income = _f16_amount_after(text, r'Tax on total income')
    rebate = _f16_amount_after(text, r'Rebate under section 87A')
    surcharge = _f16_amount_after(text, r'Surcharge, wherever applicable')
    cess = _f16_amount_after(text, r'Health and education cess')
    tax_payable = _f16_amount_after(text, r'Tax payable\s*\(13')
    net_tax_payable = _f16_amount_after(text, r'Net tax payable')

    # TDS — Part A summary "Total (Rs.) <paid> <deducted> <deposited>".
    tds = _f16_amounts_after(text, r'Total \(Rs\.?\)', 3)
    total_tax_deducted = tds[1] if tds[1] is not None else _f16_amount_after(text, r'sum of Rs\.')
    total_tax_deposited = tds[2]

    # ── Comprehensive, structured extraction (every line item on the form) ──
    def amt(lbl):
        # Same line first (how OCR renders a row), then the same row spread over
        # several lines (how a PDF text layer renders it).
        v = _f16_amount_after(text, lbl)
        return v if v is not None else _f16_amounts_near(text, lbl, 1)[0]

    def amt_near(lbl, window=140):
        # Amount that may sit a line or two below the label (OCR wraps some rows).
        m = re.search(lbl + r'.{0,' + str(window) + r'}?' + _F16_AMT, text, re.IGNORECASE | re.DOTALL)
        return _f16_to_amount(m.group(1)) if m else None

    def ded(lbl):  # Chapter VI-A "deductible amount" = 2nd number on the line
        v = _f16_amounts_after(text, lbl, 2)[-1]
        return v if v is not None else _f16_amounts_near(text, lbl, 2)[-1]

    def ded3(lbl):  # rows with gross/qualifying/deductible = 3rd number
        v = _f16_amounts_after(text, lbl, 3)[-1]
        return v if v is not None else _f16_amounts_near(text, lbl, 3)[-1]

    period = re.search(r'(\d{2}-[A-Za-z]{3}-\d{4})\s+(\d{2}-[A-Za-z]{3}-\d{4})', text)
    quarterly = []
    for q in re.finditer(
        r'\b(Q[1-4])\s+([A-Z]{5,})\s+' + _F16_AMT + r'\s+' + _F16_AMT + r'\s+' + _F16_AMT, text
    ):
        quarterly.append({
            "quarter": q.group(1),
            "receipt_number": q.group(2),
            "amount_paid_credited": _f16_to_amount(q.group(3)),
            "tax_deducted": _f16_to_amount(q.group(4)),
            "tax_deposited": _f16_to_amount(q.group(5)),
        })
    verifier = re.search(
        r'\bI,\s*([A-Z][A-Z .]+?)\s*,\s*son\s*/?\s*daughter of\s*([A-Z][A-Z .]+?)\s*[.,]?\s*[Ww]orking',
        text,
    )

    # Employer email.
    em = re.search(r'([A-Za-z0-9._%+-]+@\s*[A-Za-z0-9.-]+\.[A-Za-z]{2,})', text)
    email = re.sub(r'\s+', '', em.group(1)) if em else None

    # Part-A "Tax deducted and deposited through BOOK ADJUSTMENT" rows.
    book_adjustment = []
    for bm in re.finditer(
        r'(?m)^\s*(\d{1,2})\s+' + _F16_AMT + r'\s+(\d+)\s+(\d+)\s+(\d{2}-\d{2}-\d{4})\s+([FUPO])\b',
        text,
    ):
        book_adjustment.append({
            "sl_no": int(bm.group(1)),
            "tax_deposited": _f16_to_amount(bm.group(2)),
            "receipt_number_form_24g": bm.group(3),
            "ddo_serial_number_form_24g": bm.group(4),
            "date": bm.group(5),
            "status_of_matching": bm.group(6),
        })

    # Commissioner of Income Tax (TDS) office.
    cit_m = re.search(
        r'(The Commissioner of Income Tax[^\n]*(?:\n[^\n]*){0,2}?Delhi\s*-\s*\d{6})', text
    )
    cit_tds = re.sub(r'\s*\n\s*', ' ', cit_m.group(1)).strip() if cit_m else None

    part_a = {
        "certificate_number": find(r'Certificate N(?:o\.?|umber\s*:?)\s*([A-Z0-9]{5,})'),
        "last_updated_on": find(r'Last updated on\s*([0-9]{1,2}-[A-Za-z]{3}-[0-9]{4})'),
        "employer": {
            "name": employer_name,
            "address": employer_address,
            "email": email,
            "phone": phone,
            "pan": employer_pan,
            "tan": tan,
        },
        "employee": {"name": employee_name, "address": employee_address, "pan": employee_pan},
        "commissioner_of_income_tax_tds": cit_tds,
        "assessment_year": assessment_year,
        "period_from": period.group(1) if period else None,
        "period_to": period.group(2) if period else None,
        "quarterly_tds": quarterly,
        "tax_deposited_through_book_adjustment": book_adjustment,
        "total_amount_paid_credited": tds[0],
        "total_tax_deducted": total_tax_deducted,
        "total_tax_deposited": total_tax_deposited,
        "verification": {
            "full_name": (verifier.group(1).strip() if verifier else find(r'Full Name:\s*([A-Z][A-Z .]+)')),
            "father_name": verifier.group(2).strip() if verifier else None,
            "designation": find(r'Designation:\s*([A-Za-z]+)', r'capacity of\s*([A-Za-z]+)'),
            "place": find(r'Place\s+([A-Z][A-Za-z ]+?)(?:\s*\(|\s*Full|\s*Date|\n)'),
            "date": find(r'Date\s+(\d{2}-[A-Za-z]{3}-\d{4})'),
        },
    }

    part_b = {
        # The regime answer sits to the RIGHT of its question in the form, which
        # OCR flattens onto one line but a text layer can place on the line
        # *before* the label ("A No" / "Whether opting out of taxation ..."), so
        # look both ways. This flag decides the whole return: it selects the tax
        # regime, and under 115BAC most of Chapter VI-A must be nil.
        "opting_out_of_115bac": find(
            r'opting out of taxation u/?s\s*11.?BAC[^\n]*?\b(Yes|No)\b',
            r'\b(Yes|No)\b[^\n]{0,10}\n[^\n]{0,20}Whether opting out of taxation',
        ),
        "gross_salary": {
            "salary_u_s_17_1": amt(r'Salary as per provisions contained in section'),
            "perquisites_u_s_17_2": amt_near(r'Value of perquisites under section 17'),
            "profits_in_lieu_u_s_17_3": amt_near(r'Profits in lieu of salary under section 17'),
            "salary_from_other_employers": salary_other,
        },
        "exemptions_u_s_10": {
            "travel_concession_10_5": amt(r'Travel concession or assistance under section 10'),
            "gratuity_10_10": amt(r'gratuity under section 10'),
            "commuted_pension_10_10A": amt(r'Commuted value of pension under section 10'),
            "leave_encashment_10_10AA": amt(r'leave salary encashment under section 10'),
            "hra_10_13A": amt(r'House rent allowance under section 10'),
            "other_allowances_10_14": amt(r'Other special allowances under section 10'),
            "total_exemption_claimed_10": amt(r'Total amount of exemption claimed under section 10'),
        },
        "salary_from_current_employer": amt(r'Total amount of salary received from current employer'),
        "deductions_u_s_16": {
            "standard_deduction_16_ia": standard_deduction,
            "entertainment_allowance_16_ii": amt(r'Entertainment allowance under section 16'),
            "tax_on_employment_16_iii": amt(r'Tax on employment under section 16'),
            "total_16": amt(r'Total amount of deductions under section 16'),
        },
        "income_chargeable_under_salaries": income_chargeable,
        "other_income": {
            "house_property": amt(r'from house property reported'),
            "other_sources": amt(r'Income under the head Other Sources'),
            "total": amt(r'Total amount of other income reported'),
        },
        "gross_total_income": gross_total_income,
        "chapter_vi_a_deductions": {
            "deduction_80C": ded(r'provident fund etc\.? under section 80C'),
            "deduction_80CCC": ded(r'under section 80CCC'),
            "deduction_80CCD_1": ded(r'section 80CCD\s*\(1\)'),
            "total_80C_80CCC_80CCD1": ded(r'Total deduction under section 80C'),
            "deduction_80CCD_1B": ded(r'paid\s*/?\s*deposited to notified'),
            # Anchored on the first half of the label only: "by Employer to
            # pension" is unique to row (f) — 80CCD(1) and (1B) word it
            # differently — and the row's own figures can sit between the two
            # halves of the wrapped label, so requiring both halves adjacent
            # misses the row entirely.
            "deduction_80CCD_2_employer": ded(r'by Employer to pension'),
            "deduction_80D": section_80d,
            "deduction_80E": ded(r'interest on loan taken for higher'),
            "deduction_80CCH_employee": ded(r'contribution by the employee to Agnipath'),
            "deduction_80CCH_govt": ded(r'contribution by the Central Government'),
            "deduction_80G": ded3(r'donations to certain funds'),
            # Anchor on the opening words of each row: the section number is the
            # tail of a wrapped label, so it can sit *after* the row's own
            # figures and a forward search from it then finds the wrong row.
            "deduction_80TTA": ded3(r'interest on deposits in savings account'),
            "other_chapter_vi_a": ded3(r'amount deductible under any other provision'),
            "aggregate_deductible_amount": chapter_via_total,
        },
        "total_taxable_income": taxable_income,
        "tax_on_total_income": tax_on_total_income,
        "rebate_u_s_87A": rebate,
        "surcharge": surcharge,
        "health_and_education_cess": cess,
        "tax_payable": tax_payable,
        "relief_u_s_89": amt(r'Relief under section 89'),
        "tds_per_form_12BAA": amt_near(r'Tax deducted at source as per Form No\.?\s*12BAA'),
        "net_tax_payable": net_tax_payable,
    }
    gs = part_b["gross_salary"]
    gs["total"] = (gs["salary_u_s_17_1"] or 0) + (gs["perquisites_u_s_17_2"] or 0) + (gs["profits_in_lieu_u_s_17_3"] or 0)

    # ── Reconcile the Chapter VI-A aggregate ──────────────────────────────────
    # The form states this total three independent ways: the printed "Aggregate
    # of deductible amount" line, the sum of the individual rows, and
    # (gross total income − total taxable income). All three must agree, so a
    # single misread character in the printed line is provable rather than
    # invisible — and it is the one number a taxpayer notices, because it drives
    # the deduction shown in the app. Prefer the arithmetic when they disagree.
    via = part_b["chapter_vi_a_deductions"]
    # (d) is the 80C+80CCC+80CCD(1) subtotal, so its three components are
    # deliberately excluded here — counting both would double up.
    row_keys = (
        "total_80C_80CCC_80CCD1", "deduction_80CCD_1B", "deduction_80CCD_2_employer",
        "deduction_80D", "deduction_80E", "deduction_80CCH_employee",
        "deduction_80CCH_govt", "deduction_80G", "deduction_80TTA", "other_chapter_vi_a",
    )
    rows_sum = sum(via.get(k) or 0 for k in row_keys)
    derived = None
    if gross_total_income is not None and taxable_income is not None:
        derived = round(gross_total_income - taxable_income)

    # Trust the income arithmetic first — both of its inputs are printed totals
    # in their own right — then the row sum, and the scanned line only if
    # neither is available.
    trusted = derived if derived is not None else (rows_sum or None)
    if trusted is not None and (chapter_via_total is None or abs(chapter_via_total - trusted) > 1):
        via["aggregate_deductible_amount_reported"] = chapter_via_total
        via["aggregate_deductible_amount"] = trusted
        chapter_via_total = trusted

    data = {
        "assessment_year": assessment_year,
        "employee_pan": employee_pan,
        "employer_pan": employer_pan,
        "tan": tan,
        "employer_name": employer_name,
        "employer_address": employer_address,
        "employee_name": employee_name,
        "employee_address": employee_address,
        "phone": phone,
        "email": email,
        "gross_salary": gross_salary,
        "salary_chargeable": income_chargeable,
        "gross_total_income": gross_total_income,
        "standard_deduction": standard_deduction,
        "section_80c": section_80c,
        "section_80d": section_80d,
        "section_80ccd1b": section_80ccd1b,
        "chapter_vi_a_total": chapter_via_total,
        "taxable_income": taxable_income,
        "tax_on_total_income": tax_on_total_income,
        "rebate_under_section_87a": rebate,
        "surcharge": surcharge,
        "health_and_education_cess": cess,
        "tax_payable": tax_payable,
        "net_tax_payable": net_tax_payable,
        "total_tax_deducted": total_tax_deducted,
        "total_tax_deposited": total_tax_deposited,
        "part_a": part_a,
        "part_b": part_b,
        "raw_text": text,
        "extraction_method": extraction_method,
    }
    # Drop not-found top-level scalar keys so the normalizer's defaults apply
    # cleanly. Keep the nested part_a / part_b blocks intact.
    return {
        k: v for k, v in data.items()
        if v is not None or k in ("part_a", "part_b")
    }


def parse_form16(file_path: str) -> dict:
    """Parse a Form 16 PDF into structured data.

    Strategy:
      1. Try `form16-parser` (precise, structured) — best for clean single-TRACES PDFs.
      2. On ANY failure, fall back to the OCR-text extractor, which renders the
         page and reads it with Tesseract — robust to merged / re-saved / scanned
         Form 16s that break the table parser.
    Raise a clear error only if BOTH paths fail (or OCR finds nothing usable).
    """
    try:
        return parser.parse(file_path, return_output=True)
    except Exception:
        tb = traceback.format_exc()
        traceback.print_exc()
        try:
            log_path = os.path.join(os.path.dirname(__file__), "..", "..", "form16_errors.log")
            with open(log_path, "a") as fh:
                fh.write(f"\n===== form16_parser failed for {os.path.basename(file_path)}; trying OCR =====\n")
                fh.write(tb)
        except Exception:
            pass

        try:
            result = parse_form16_ocr(file_path)
        except Exception as ocr_exc:
            traceback.print_exc()
            raise ValueError(
                "Could not read this Form 16 automatically. Please upload the "
                "original Form 16 PDF, or enter the details manually."
            ) from ocr_exc

        # Reject an OCR pass that found no recognisable Form 16 fields.
        detected = [
            v for k, v in result.items()
            if k not in ("raw_text", "extraction_method") and v
        ]
        if not detected:
            raise ValueError(
                "Could not read this Form 16 automatically. The document did not "
                "contain recognisable Form 16 text. Please upload the original PDF "
                "or enter the details manually."
            )
        return result

def split_image_into_sections(image, rows=3, columns=1):
    width, height = image.size
    
    # Calculate the width and height of each section
    section_width = width // columns
    section_height = height // rows
    
    ocr_results = []
    
    # Loop through each row and column to crop the image and apply OCR
    for row in range(rows):
        for col in range(columns):
            # Define the bounding box for cropping (left, top, right, bottom)
            left = col * section_width
            top = row * section_height
            right = (col + 1) * section_width
            bottom = (row + 1) * section_height

            # Crop the image
            cropped_image = image.crop((left, top, right, bottom))

            # Apply OCR to the cropped image
            text = pytesseract.image_to_string(cropped_image)

            # Store the OCR result
            ocr_results.append({'section': f'Row {row + 1}, Col {col + 1}', 'text': text.strip()})
    
    return ocr_results

def process_invoice_file(file_path, file_type):
    try:
        extracted_data = []  # To store final extracted data

        if file_type == "application/pdf":
            # Convert PDF to images (one image per page)
            pages = convert_from_path(file_path, 300)  # 300 DPI for better OCR quality
            
            # Process each page separately
            for page_num, page in enumerate(pages):
                print(f"Processing page {page_num + 1}...")
                
                # Split the page into sections (if applicable, use your split logic)
                page_ocr_results = split_image_into_sections(page, rows=3, columns=1)
                
                # Extract relevant text and filter by regex
                page_extracted_data = {}
                for section in page_ocr_results:
                    # Extract fields based on regex patterns
                    for key, pattern in patterns.items():
                        match = re.search(pattern, section['text'])
                        if match:
                            page_extracted_data[key] = match.group(1).strip()
                
                if page_extracted_data:  # If any relevant data is extracted, add to the final output
                    extracted_data.append({"page": page_num + 1, "extracted_data": page_extracted_data})
        
        elif file_type in ["image/jpeg", "image/png"]:
            # If the file is an image, use OCR directly
            img = Image.open(file_path)
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            extracted_text = pytesseract.image_to_string(img_cv)
            
            # Process the OCR output for regex matching
            page_extracted_data = {}
            for key, pattern in patterns.items():
                match = re.search(pattern, extracted_text)
                if match:
                    page_extracted_data[key] = match.group(1).strip()
            
            # Store the extracted data from the image
            if page_extracted_data:
                extracted_data.append({"page": 1, "extracted_data": page_extracted_data})

        else:
            raise HTTPException(status_code=400, detail="Unsupported file type for processing.")
        
        # If no extracted data, return a message stating no relevant data found
        if not extracted_data:
            return {"message": "No relevant data found in the file."}

        # Return the extracted data
        return {"message": "Invoice processed successfully", "data": extracted_data}

    except Exception as e:
        return {"message": "Failed to process invoice", "error": str(e)}

# Define regex patterns to extract specific information (for demonstration)
patterns = {
        'IRN': r'IRN\s*:\s*([\w-]+)',
        'Ack No': r'Ack No\.\s*:\s*(\d+)',
        'Ack Date': r'Ack Date\s*:\s*([\w-]+)',
        'Invoice No': r'Invoice No\.\s*([\w/-]+)',
        'e-Way Bill No': r'e-Way Bill No\.\s*([\w/-]+)',
        'Seller Name': r'^[A-Z\s]+(?=\sInvoice No)',
        'Seller Address': r'^[A-Z\s,]+(?=\sMOBILE NO)',
        'Seller Mobile': r'MOBILE NO\.\s*(\d+)',
        "Seller gstin": r"GSTIN/UIN\s*[:\-]?\s*([A-Z0-9]{15})",
        'Seller State': r'State Name\s*:\s*([\w\s]+), Code\s*:\s*(\d+)',
        'Seller Email': r'E-Mail\s*:\s*([\w@.]+)',
        'Consignee Name': r'Consignee.*?\s*([A-Z\s]+)\s(?:COLONY)',
        'Consignee Address': r'COLONY.*?([\w\s]+)',
        'Consignee GSTIN': r"GSTIN/UIN\s*[:\-]?\s*([A-Z0-9]{15})",
}
    
async def delete_file(file_path: str):
    """Helper function to delete a file after processing."""
    try:
        # Check if the file exists before attempting to delete it
        if os.path.exists(file_path):
            os.remove(file_path)
        else:
            print(f"File not found: {file_path}")
    except Exception as e:
        print(f"Error deleting file {file_path}: {e}")

def process_dl_image(file_path):
    """
    Process a driving license image file, perform OCR, and extract data from detected regions.
    """
    try:
        # Load the image
        image = cv2.imread(file_path)

        if image is None:
            raise ValueError("Failed to load the image. Please check the file path.")

        # Deskew the image based on readability (deskew_by_readability function assumed to exist)
        image = deskew_by_readability(image)

        # Perform OCR on the full image
        custom_config = r'--psm 6'
        ocr_text = pytesseract.image_to_string(image, config=custom_config)

        # Extract fields from the full image OCR text
        extracted_fields = extract_fields_with_labels(ocr_text)

        # Load YOLO model
        model = YOLO('yolov8n.pt')  # Load your specific YOLO model here

        # Perform YOLO detection
        results = model.predict(image, conf=0.25)  # Set confidence threshold

        # Process YOLO results and extract OCR text from detected regions
        detected_boxes_data = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])  # Extract bounding box coordinates

                # Crop the detected region
                roi = image[y1:y2, x1:x2]

                # Perform OCR on the cropped region
                ocr_text_box = pytesseract.image_to_string(roi, config=custom_config)

                # Extract fields from the detected region
                extracted_box_fields = extract_fields_with_labels(ocr_text_box)
                detected_boxes_data.append({
                    "Box Coordinates": [x1, y1, x2, y2],
                    "Extracted Fields": extracted_box_fields
                })

        # Format the response
        response = {
            "Full Image Fields": extracted_fields,
            "Detected Boxes": detected_boxes_data
        }

        # Convert to JSON string for better readability
        response_json = json.dumps(response, indent=4)
        print(response_json)
        return response_json

    except Exception as e:
        # Handle errors gracefully
        error_response = {"error": str(e)}
        print(json.dumps(error_response, indent=4))
        return json.dumps(error_response)

def extract_fields_with_labels(ocr_text):
    """
    Extract fields from OCR text using predefined regex patterns.
    """
    regex_patterns = {
        "License Number": r'REGN\s*\.?\s*NO\s*[:\-]?\s*([A-Z0-9]{2,15})',
        "Name": r'NAME\s*[:\-]?\s*([A-Za-z\s]+)',
        "Address": r'ADDRESS\s*[:\-]?\s*([A-Za-z0-9\s,.-]+)',
        "Model": r'MODEL\s*[:\-]?\s*([A-Za-z0-9\s]+)',
        "Fuel Type": r'FUEL\s*[:\-]?\s*([A-Za-z]+)',
        "Registration Validity": r'REG\s*UPTO\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})',
        "Tax Validity": r'TAX\s*UPTO\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})',
        "Chassis Number": r'CH\s*NO\s*[:\-]?\s*([A-Z0-9]+)',
        "Engine Number": r'ENO\s*[:\-]?\s*([A-Z0-9]+)',
        "Registration Date": r'REGN\s*DT\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})',
        "Vehicle Color": r'COLOUR\s*[:\-]?\s*([A-Za-z\s]+)',
        "Manufacturer": r'MFR\s*[:\-]?\s*([A-Za-z0-9\s]+)',
        "Seating Capacity": r'SEATING\s*C\s*[:\-]?\s*(\d+)',
    }
    extracted_info = {label: re.findall(pattern, ocr_text) for label, pattern in regex_patterns.items()}
    return {key: values[0] if values else "Not Found" for key, values in extracted_info.items()}

def extract_details_from_text(text):
    # Remove unnecessary newlines and extra spaces
    cleaned_text = re.sub(r'\s+', ' ', text.strip())

    # Define flexible regex patterns for GST Registration Certificate
    patterns = {
        "GSTIN": r"Registration Number\s*[:\-]?\s*([A-Z0-9]+)",  # Matches GSTIN
        "Legal Name": r"Legal Name\s*[:\-]?\s*([A-Za-z\s]+)",  # Matches legal name
        "Trade Name": r"Trade Name, if any\s*[:\-]?\s*([A-Z\s.]+)",  # Matches trade name
        "Constitution of Business": r"Constitution of Business\s*[:\-]?\s*([A-Za-z\s]+)",  # Matches business type
        "Principal Place of Business": r"Address of Principal Place of Business\s*[:\-]?\s*(.*?),\s*(\w+),\s*(\w+),\s*(\d+)",  # Matches address details
        "Date of Liability": r"Date of Liability\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})",  # Matches liability start date
        "Period of Validity": r"Period of Validity\s*From\s(\d{2}/\d{2}/\d{4})\sTo\s([A-Za-z\s]+)",  # Matches validity period
        "Type of Registration": r"Type of Registration\s*[:\-]?\s*([A-Za-z]+)",  # Matches type of registration
        "Approving Authority": r"Particulars of Approving Authority\s*[:\-]?\s*(.*?)(?=Signature)",  # Matches approving authority details
        "Jurisdictional Office": r"Jurisdictional Office\s*[:\-]?\s*([A-Za-z\s\d\-]+)",  # Matches jurisdictional office
        "Date of Issue": r"Date of issue of Certificate\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})",  # Matches issue date
    }
    # Extract and organize details
    extracted_details = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, cleaned_text)
        if match:
            extracted_details[key] = match.group(1) if len(match.groups()) == 1 else match.groups()

    return extracted_details

# Function to apply OCR and extract details from a single PDF
def pdf_gst_extraction(pdf_path):
    # Convert PDF to images
    images = convert_from_path(pdf_path)

    # Apply OCR to each page and extract details
    ocr_results = []
    for page_num, image in enumerate(images):
        print(f"Processing page {page_num + 1}...")
        text = pytesseract.image_to_string(image)

        # Clean and extract details using regex
        extracted_details = extract_details_from_text(text)

        # Store results
        ocr_results.append({
            'page': page_num + 1,
            'extracted_details': extracted_details,
        })

    return ocr_results

def split_image_into_rows(image, num_rows=3):
    """Split an image into horizontal rows."""
    height, width = image.shape[:2]
    row_height = height // num_rows  # Calculate height of each row

    rows = []
    for i in range(num_rows):
        y1 = i * row_height
        y2 = (i + 1) * row_height if i != num_rows - 1 else height  # Ensure last row captures the remainder
        cropped_row = image[y1:y2, 0:width]
        rows.append(cropped_row)

    return rows

def process_bank_stat(pdf_path, num_rows=3):
    try:
        # Convert PDF to images (one image per page)
        pages = convert_from_path(pdf_path, 300)  # 300 DPI for better OCR quality

        # Initialize a dictionary to store data for all pages
        all_extracted_data = {}

        # Process each page
        for page_num, page in enumerate(pages):
            # Convert the page to OpenCV format (NumPy array)
            page_cv = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)

            # Step 1: Split the page image into rows
            rows = split_image_into_rows(page_cv, num_rows)

            # Initialize a dictionary to store the extracted data for this page
            extracted_data_for_page = {}

            # Step 2: Apply OCR to each row
            for idx, row in enumerate(rows):
                # Step 3: Perform OCR using pytesseract on each row
                row_text = pytesseract.image_to_string(row)

                # Use regex patterns to extract specific information from each row
                patterns = {
                    "transaction_date": r"(\d{2}-\w{3}-\d{4})",  # e.g., "21-May-2024"
                    "transaction_reference": r"(INF/INFT/[\w/]+)",  # e.g., "INF/INFT/0363684"
                    "withdrawal_amount": r"(\d+\.\d{2})\s*NA\s*-\s*([\d\.,]+)",  # Matches withdrawal amounts
                    "deposit_amount": r"NA\s*(\d+\.\d{2})\s*-",  # Matches deposit amounts
                    "balance": r"(\d+\.\d{2})\s*(?=Balance)",  # Matches balance after the word 'Balance'
                    "UPI": r"UPI\s*:\s*([\w@.]+)",  # Matches UPI details
                }

                # Step 4: Extract matching information using regex from OCR text
                row_extracted_data = {}
                for key, pattern in patterns.items():
                    match = re.search(pattern, row_text)
                    if match:
                        # Group selection: Use `match.group(1)` or adjust to the specific group number
                        row_extracted_data[key] = match.group(1).strip()

                # Add the row's extracted data to the page's data
                extracted_data_for_page[f"row_{idx + 1}"] = row_extracted_data

            # Add this page's extracted data to the overall data
            all_extracted_data[f"page_{page_num + 1}"] = extracted_data_for_page

        # Step 5: Return the extracted data for all pages, excluding raw_text
        return {"message": "Bank statement processed successfully", "data": all_extracted_data}

    except Exception as e:
        return {"message": "Failed to process bank statement", "error": str(e)}


