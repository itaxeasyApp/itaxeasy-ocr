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

async def delete_file(file_path: str):
    """Helper function to delete a file after processing."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        print(f"Failed to delete file {file_path}: {e}")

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

# Root for every uploaded file, resolved once so it never depends on the process
# cwd. In Docker this is /app/uploads, bind-mounted from the host (see
# docker-compose.yml), so uploads land on the server's disk and never in the
# container's writable layer. Locally (dev_start.sh, cwd api/) it is api/uploads.
UPLOAD_DIR = os.path.abspath(os.getenv("UPLOAD_DIR", "uploads"))


def upload_path(*parts: str) -> str:
    """Absolute path of a folder under UPLOAD_DIR, e.g. upload_path("pan")."""
    return os.path.join(UPLOAD_DIR, *parts)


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
                # Cluster words into visual rows by baseline proximity. Fixed
                # buckets (round(y0 / 3)) split a row whenever its words happen
                # to straddle a bucket edge, and the two halves then land on
                # separate lines — that is what stranded the "0" underneath a
                # bare "Tax Payable" on a computation sheet, so the amount
                # lookup found a label with no figure on it. Growing each row
                # from its first word's baseline has no edges to straddle.
                rows = []
                for x0, y0, _x1, _y1, word, *_rest in sorted(
                    page.get_text("words"), key=lambda w: (w[1], w[0])
                ):
                    if rows and y0 - rows[-1][0] <= 3:
                        rows[-1][1].append((x0, word))
                    else:
                        rows.append((y0, [(x0, word)]))
                for _y, row in rows:
                    lines.append(" ".join(w for _x, w in sorted(row)))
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
    # Row 1(d) Total = 1(a) + 1(b) + 1(c). Reporting only 1(a) understates gross
    # salary for anyone with a company car, rent-free accommodation or ESOPs —
    # and this figure feeds the Rs 50 lakh ITR-1 eligibility test, so an
    # understatement can route a taxpayer into the wrong return.
    perquisites_17_2 = _f16_amount_after(text, r'Value of perquisites under section 17')
    profits_17_3 = _f16_amount_after(text, r'Profits in lieu of salary under section 17')
    gross_salary = (
        gross_17_1 + (perquisites_17_2 or 0) + (profits_17_3 or 0) + (salary_other or 0)
    ) if gross_17_1 is not None else None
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


"""
Computation-of-income sheets
============================

A "computation of total income" is what a practitioner's software (CompuTax,
Genius, Winman) prints for a client before filing. It is NOT an issued document
— unlike a Form 16 there is no certificate number and no TRACES signature — so
it must never be the sole source for a filed return. What it is good for is
prefill and cross-checking, because it carries several things a Form 16 cannot:
date of birth, father's name, bank account with IFSC, AO code, the per-employer
salary split, and an itemised interest/dividend breakdown.

These are text PDFs, so the text layer is read directly and the label set is
completely different from a Form 16 — hence a separate parser rather than more
fallbacks bolted onto the Form 16 one.
"""

# Distinctive of a computation sheet and absent from a Form 16.
_COMP_MARKERS = (
    r"Computation of Total Income",
    r"Income from Salary \(Chapter IV ?A\)",
    r"Gross Total Income",
)


def is_computation_sheet(text: str) -> bool:
    """True when the text reads like a computation sheet rather than a Form 16."""
    hits = sum(1 for m in _COMP_MARKERS if re.search(m, text, re.IGNORECASE))
    return hits >= 2 and not re.search(r"FORM NO\.?\s*16|TRACES", text, re.IGNORECASE)


# Every package prints its own name on the sheet, so the software that produced
# it can simply be read off rather than guessed.
_COMP_VENDORS = (
    ("computax", r"CompuTax"),
    ("winman", r"Winman"),
    ("genius", r"Genius\s*(?:Software|Tax)|SAG\s*Infotech"),
    ("cleartax", r"ClearTax|Clear\s*Tax"),
    ("taxcloud", r"TaxCloud"),
    ("saral", r"Saral\s*(?:Tax|Income)"),
    ("taxmann", r"Taxmann"),
    ("spectrum", r"\bSpectrum\b|KDK\s*Software"),
    ("tally", r"Tally\s*Solutions"),
)

# Sheets from software we have actually held a sample of and checked field by
# field. Anything else is parsed on a best-effort basis and said to be so.
_COMP_VENDORS_VERIFIED = frozenset({"computax"})


def detect_computation_vendor(text: str):
    """Which software produced this sheet, or None if the name is not on it."""
    for slug, pattern in _COMP_VENDORS:
        if re.search(pattern, text, re.IGNORECASE):
            return slug
    return None


def _comp_amount(text, label, occurrence=0):
    """The amount a labelled row reports, taken from the END of that line.

    A computation sheet lays out "<label> ... <amount>" per line, and the label
    itself often contains digits that are not the figure — "Tax Due (Exemption
    Limit Rs. 400000)", "Cess (HEC) @ 4.00%", "Total Income [As per Section
    115BAC]". Anchoring on the last number of the line skips all of those.
    "Nil" is a real zero, not a missing value.
    """
    pattern = label + r"[^\n]*?(?:(-?[0-9][0-9,]*)|(Nil))\s*$"
    matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
    if len(matches) <= occurrence:
        return None
    number, nil = matches[occurrence]
    if nil:
        return 0.0
    try:
        return float(number.replace(",", ""))
    except ValueError:
        return None


def _comp_field(text, *patterns):
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).strip()
    return None


# The header is laid out in two columns, so a value on the left shares its line
# with a labelled field on the right. Cut the right-hand column away.
_COMP_RIGHT_COL = re.compile(
    r"\s+(?:Year Ended|Assessment Year|Previous Year|Status|Residential Status|"
    r"Date of Birth|Gender|Filing Status|A\.O\. Code|Last Year|PAN|Father'?s Name)\b.*$",
    re.IGNORECASE,
)

# A continuation line carries the rest of a wrapped value; a line that opens
# with one of these is the next field instead, not more of the current one.
_COMP_NEXT_FIELD = re.compile(
    r"\s*(?:PAN|Status|Gender|Address|A\.O\.|Mob|Tele|Bank|Date of|Residential|"
    r"Filing|Father|Name of|E-?Mail|Aadhaar|Assessment|Year|Nature|Return)\b",
    re.IGNORECASE,
)


def _comp_wrapped_field(text, label, stop=None):
    """A header value that may wrap onto the following line.

    A long jurisdiction runs over two lines ("INCOME TAX OFFICER 2(1)," then
    "GWALIOR 2 (1)"), and the bank block always does — it breaks mid-clause,
    leaving "…, Type:" dangling with the account type on the next line. Both
    were read as missing because the pattern only ever saw one line. A value
    left hanging on a comma or colon is unfinished, so pull the next line in.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(rf"\s*{label}\s+(.+)$", line, re.IGNORECASE)
        if not m:
            continue
        value = _COMP_RIGHT_COL.sub("", m.group(1)).strip()
        if value.endswith((",", ":")) and i + 1 < len(lines):
            nxt = _COMP_RIGHT_COL.sub("", lines[i + 1]).strip()
            if nxt and not _COMP_NEXT_FIELD.match(nxt):
                value = f"{value} {nxt}".strip()
        if stop:
            value = re.sub(stop, "", value).strip()
        return value.rstrip(",:") or None
    return None


def _comp_tax_regime(text):
    """Which regime the sheet was computed under, taken from its own heading.

    Every figure below the heading depends on this: the slabs, the ₹75,000
    standard deduction, and a Chapter VI-A total of nil that is a *consequence*
    of the new regime rather than an absence of investments. A consumer that
    assumed the wrong regime would recompute a materially different liability
    from the very same numbers, so leave it null rather than guess when the
    sheet does not say.
    """
    heading = re.search(
        r"Computation of Total Income\s*\[([^\]]*)\]", text, re.IGNORECASE
    )
    scope = heading.group(1) if heading else text
    if re.search(r"New\s*Tax\s*Regime|115BAC", scope, re.IGNORECASE):
        return "new"
    if re.search(r"Old\s*Tax\s*Regime|Normal\s*Provision", scope, re.IGNORECASE):
        return "old"
    return None


def _comp_loss_head(heading):
    h = heading.lower()
    if "house" in h:
        return "house_property"
    if "short term" in h:
        return "short_term_capital_gain"
    if "long term" in h:
        return "long_term_capital_gain"
    if "business" in h or "profession" in h:
        return "business_profession"
    return re.sub(r"[^a-z0-9]+", "_", h).strip("_")


def _comp_loss_statements(text):
    """Every brought-forward / set-off / carried-forward loss the sheet reports.

    These decide the form. A carried-forward loss bars ITR-1 outright, whatever
    the income looks like, and a Form 16 can never show one — so this is exactly
    the information the computation sheet exists to add. Both sample sheets are
    ITR-2 for a reason found only here, and for a *different* reason each:
    ₹4,45,142 of short-term capital loss on one, ₹37,740 of house-property loss
    carried since AY 2018-19 on the other.

    Which head the loss belongs to therefore has to come from the heading rather
    than be assumed, because the two sheets sit under different ones and the
    figures are not interchangeable — a capital loss cannot be set off against
    house-property income.

    Rows read either as "<AY>(<date>) <bf> <setoff> <cf>" or as a single
    "Current Year Loss <amount>". The "Total" row is authoritative when present;
    summing the rows is the fallback.
    """
    lines = text.splitlines()
    statements = []
    for i, line in enumerate(lines):
        m = re.match(
            r"\s*Statement of\s+(.+?)\s+losses\s+Brought\s*/\s*Carried Forward", line, re.I
        )
        if not m:
            continue
        heading = m.group(1).strip()
        stmt = {
            "head": _comp_loss_head(heading),
            "heading": heading,
            "brought_forward": None,
            "set_off": None,
            "carried_forward": None,
            "rows": [],
        }
        for following in lines[i + 1 : i + 12]:
            if re.match(r"\s*Assessment Year\b", following, re.I):
                continue  # column header
            total = re.match(
                r"\s*Total\s+(-?[\d,]+)\s+(-?[\d,]+)\s+(-?[\d,]+)\s*$", following, re.I
            )
            if total:
                stmt["brought_forward"] = _to_amount(total.group(1))
                stmt["set_off"] = _to_amount(total.group(2))
                stmt["carried_forward"] = _to_amount(total.group(3))
                break
            row = re.match(
                r"\s*(\d{4}-\d{4}\s*\([^)]*\)|Current Year Loss)\s+"
                r"(-?[\d,]+)(?:\s+(-?[\d,]+)\s+(-?[\d,]+))?\s*$",
                following,
                re.I,
            )
            if row:
                period, first, second, third = row.groups()
                if third is None:
                    # "Current Year Loss 445142" — one figure, and it is the
                    # amount carried forward, not an opening balance.
                    stmt["rows"].append(
                        {
                            "period": period.strip(),
                            "brought_forward": 0.0,
                            "set_off": 0.0,
                            "carried_forward": _to_amount(first),
                        }
                    )
                else:
                    stmt["rows"].append(
                        {
                            "period": period.strip(),
                            "brought_forward": _to_amount(first),
                            "set_off": _to_amount(second),
                            "carried_forward": _to_amount(third),
                        }
                    )
                continue
            if following.strip() and not re.match(r"\s*[\d,]", following):
                break  # next section
        if stmt["carried_forward"] is None:
            for key in ("brought_forward", "set_off", "carried_forward"):
                stmt[key] = sum(r[key] for r in stmt["rows"])
        statements.append(stmt)
    return statements


def _to_amount(raw):
    try:
        return float(str(raw).replace(",", ""))
    except (TypeError, ValueError):
        return 0.0


def _comp_warnings(vendor, income, breakup):
    """Everything about this extraction the caller should not take on trust.

    A computation sheet has no prescribed format — it is whatever the CA's
    software prints — so a parser written against one package cannot be assumed
    to read another's. The failure mode that matters is not an error, it is a
    half-filled return that looks complete, because these figures go on to be
    filed. Say plainly when the layout is unverified.

    The arithmetic checks hold whoever printed the sheet: the sheet totals its
    own figures, so re-adding them catches a misread that no amount of
    layout-specific pattern matching would notice. A row silently missed shows
    up here as a total that no longer adds up — which is how the ₹1,02,780
    "Interest From Other" row was caught.
    """
    warnings = []
    if vendor is None:
        warnings.append(
            "Could not identify the software that produced this sheet. The layout "
            "is unverified — check every figure before filing."
        )
    elif vendor not in _COMP_VENDORS_VERIFIED:
        warnings.append(
            f"This sheet was produced by {vendor}, which has not been checked "
            "against a sample. Figures may be missing or misread — verify before filing."
        )

    def adds_up(parts, total, label):
        if total is None or any(p is None for p in parts):
            return
        if abs(sum(parts) - total) > 1:  # the sheet rounds its own subtotals
            warnings.append(
                f"{label} does not reconcile: {sum(parts):,.0f} against a stated "
                f"{total:,.0f}. A figure was probably misread or a row missed."
            )

    present = [v for v in breakup.values() if v is not None]
    if present:
        adds_up(present, income.get("other_sources"), "Other-sources breakup")
    adds_up(
        [
            income.get("salary") or 0,
            income.get("capital_gain") or 0,
            income.get("other_sources") or 0,
        ],
        income.get("gross_total_income"),
        "Gross total income",
    )
    if income.get("gross_salary") is not None and income.get("standard_deduction") is not None:
        adds_up(
            [income["gross_salary"], -income["standard_deduction"]],
            income.get("salary"),
            "Salary after standard deduction",
        )
    return warnings


def parse_computation_sheet(file_path: str) -> dict:
    """Extract a practitioner's computation-of-income sheet into structured data."""
    text = _f16_pdf_text_layer(file_path)
    extraction_method = "text"
    if text is None:
        pages = convert_from_path(file_path, 300)
        text = "\n".join(pytesseract.image_to_string(pg) for pg in pages)
        extraction_method = "ocr"

    if not is_computation_sheet(text):
        raise ValueError(
            "This does not look like a computation of income. Upload the "
            "computation sheet produced by your tax software."
        )

    # ── Identity. Everything here is why the document is worth parsing: a
    #    Form 16 carries none of DOB, father's name or bank particulars. ──
    assessee_name = _comp_field(text, r"Name of Assessee\s+(.+?)\s*$")
    father_name = _comp_field(text, r"Father'?s Name\s+(.+?)\s*$")
    pan = _comp_field(text, r"PAN\s+([A-Z]{5}[0-9]{4}[A-Z])")
    dob = _comp_field(text, r"Date of Birth\s+(\d{2}/\d{2}/\d{4})")
    gender = _comp_field(text, r"Gender\s+(Male|Female|Other)")
    status = _comp_field(text, r"Status\s+(Individual|HUF)")
    residential_status = _comp_field(text, r"Residential Status\s+(Resident|Non Resident|Not Ordinarily Resident)")
    ward = _comp_wrapped_field(text, "Ward")
    ao_code = _comp_field(text, r"A\.O\. Code\s+([A-Z0-9\-]+)")
    filing_status = _comp_field(text, r"Filing Status\s+(\w+)")
    mobile = _comp_field(text, r"Mob[:.]?\s*([6-9]\d{9})")
    assessment_year = _comp_field(text, r"Assessment Year\s+(\d{4}-\d{2,4})")

    bank_block = _comp_wrapped_field(text, "Bank Name", stop=r"\s*(?:Tele|Phone)\b.*$")
    bank = {
        "raw": bank_block,
        "account_no": _comp_field(text, r"A/C NO[:.]?\s*(\d+)"),
        "ifsc": _comp_field(text, r"IFSC[:.]?\s*([A-Z]{4}0[A-Z0-9]{6})"),
        "account_type": _comp_field(text, r"Type[:.]?\s*(\w+)"),
    }

    # ── Income heads ──
    salary_income = _comp_amount(text, r"Income from Salary \(Chapter IV ?A\)")
    gross_salary = _comp_amount(text, r"Gross Salary")
    standard_deduction = _comp_amount(text, r"Less: Standard Deduction u/?s 16\(ia\)")
    capital_gain = _comp_amount(text, r"Income from Capital Gain \(Chapter IV ?E\)")
    stcg = _comp_amount(text, r"Capital Gain as per Details Attached")
    other_sources = _comp_amount(text, r"Income from Other Sources \(Chapter IV ?F\)")
    gross_total_income = _comp_amount(text, r"Gross Total Income")
    total_income = _comp_amount(text, r"^\s*Total Income")
    round_off = _comp_amount(text, r"Round off u/?s 288 ?A")

    other_sources_breakup = {
        "savings_bank_interest": _comp_amount(text, r"Interest From Saving Bank A/?c"),
        "fd_interest": _comp_amount(text, r"Interest on F\.?D\.?R\.?"),
        # The same row is headed "Parties" on one sheet and "Other" on another.
        # Missing the variant left the breakup ₹1,02,780 short of its own total.
        "interest_from_parties": _comp_amount(text, r"Interest From Parties"),
        "interest_from_other": _comp_amount(text, r"Interest From Other\b"),
        "dividend": _comp_amount(text, r"Dividend From Shares"),
    }

    # ── Tax ──
    tax_due = _comp_amount(text, r"Tax Due")
    cess = _comp_amount(text, r"Health & Education Cess")
    tds_tcs_total = _comp_amount(text, r"T\.D\.S\./T\.C\.S")
    tds_salary = _comp_amount(text, r"(?<!Non-)Salary\(as per Annexure\)")
    tds_non_salary = _comp_amount(text, r"Non-Salary\(as per Annexure\)")
    self_assessment_tax = _comp_amount(text, r"Deposit u/?s 140A")
    tax_payable = _comp_amount(text, r"Tax Payable")
    # Total only. The 234B/234C breakup shares its lines with the TDS column on
    # the right, so an end-of-line amount there reads the wrong figure entirely.
    interest_234 = _comp_amount(text, r"Interest u/?s 234 ?A/B/C")
    due_date = _comp_field(text, r"Due Date for filing of Return\s+(.+?)\s*$")

    # The losses that make a return ITR-2 and that a Form 16 can never show.
    loss_statements = _comp_loss_statements(text)
    carried_forward_loss = (
        sum(s["carried_forward"] for s in loss_statements) if loss_statements else None
    )
    # Two different questions, deliberately kept apart. "Is ITR-1 barred?" is
    # answered by a loss brought forward just as much as by one carried forward.
    # "Should Schedule CFL carry anything into next year?" is answered only by
    # the carried-forward column. One sample sheet separates them: its
    # house-property loss dates from AY 2018-19, so the eight-year limit expires
    # it this year — it is brought forward but carries NIL onward. A single flag
    # spanning both would either bar the wrong return or assert a carry-forward
    # the sheet explicitly denies.
    has_brought_forward_loss = any(s["brought_forward"] for s in loss_statements)
    has_loss_to_carry_forward = any(s["carried_forward"] for s in loss_statements)

    income = {
        "salary": salary_income,
        "gross_salary": gross_salary,
        "standard_deduction": standard_deduction,
        "capital_gain": capital_gain,
        "short_term_capital_gain": stcg,
        "other_sources": other_sources,
        "other_sources_breakup": other_sources_breakup,
        "gross_total_income": gross_total_income,
        "total_income": total_income,
        "total_income_rounded": round_off,
    }
    vendor = detect_computation_vendor(text)

    return {
        "document_type": "computation_of_income",
        "extraction_method": extraction_method,
        "vendor": vendor,
        "vendor_verified": vendor in _COMP_VENDORS_VERIFIED,
        # Every figure below the heading is regime-dependent — the slabs, the
        # ₹75,000 standard deduction, and a nil Chapter VI-A that is a
        # consequence of the new regime rather than an absence of investments.
        "tax_regime": _comp_tax_regime(text),
        "warnings": _comp_warnings(vendor, income, other_sources_breakup),
        "assessment_year": assessment_year,
        "assessee_name": assessee_name,
        "father_name": father_name,
        "pan": pan,
        "date_of_birth": dob,
        "gender": gender,
        "status": status,
        "residential_status": residential_status,
        "ward": ward,
        "ao_code": ao_code,
        "filing_status": filing_status,
        "mobile": mobile,
        "bank": bank,
        "income": income,
        "tax": {
            "tax_due": tax_due,
            "health_education_cess": cess,
            "tds_tcs_total": tds_tcs_total,
            "tds_salary": tds_salary,
            "tds_non_salary": tds_non_salary,
            "self_assessment_tax": self_assessment_tax,
            "interest_234abc": interest_234,
            "tax_payable": tax_payable,
            "due_date": due_date,
        },
        "loss_statements": loss_statements,
        "carried_forward_loss": carried_forward_loss,
        "has_brought_forward_loss": has_brought_forward_loss,
        "has_loss_to_carry_forward": has_loss_to_carry_forward,
        # Either one bars ITR-1, which is the question the filing flow asks.
        "bars_itr1": has_brought_forward_loss or has_loss_to_carry_forward,
        "raw_text": text,
    }


def _has_any_value(obj, skip=("raw_text", "extraction_method", "document_type")):
    """True when a parse result carries at least one real value.

    Checking the top-level keys is not enough. A parser that recognises the
    *shape* of a Form 16 but reads nothing out of it still returns
    {"part_a": {...}, "part_b": {...}} — containers that are truthy while every
    leaf inside them is None. That skeleton used to leave here as HTTP 200,
    telling the app a document it could not read had been read perfectly, which
    is worse than an error: an error sends someone to re-upload, a silent empty
    success sends them to file. So look at the leaves, not the containers.
    """
    if isinstance(obj, dict):
        return any(_has_any_value(v, skip) for k, v in obj.items() if k not in skip)
    if isinstance(obj, (list, tuple)):
        return any(_has_any_value(v, skip) for v in obj)
    if isinstance(obj, str):
        return bool(obj.strip())
    if isinstance(obj, bool):
        return False  # a default flag is not evidence the document was read
    if isinstance(obj, (int, float)):
        return obj != 0
    return obj is not None


def parse_form16(file_path: str) -> dict:
    """Parse a Form 16 PDF into structured data.

    Strategy:
      1. Try `form16-parser` (precise, structured) — best for clean single-TRACES PDFs.
      2. On ANY failure, fall back to the OCR-text extractor, which renders the
         page and reads it with Tesseract — robust to merged / re-saved / scanned
         Form 16s that break the table parser.
    Raise a clear error only if BOTH paths fail (or OCR finds nothing usable).
    """
    # Say so plainly when the document is something else. Uploading a
    # computation sheet here used to return HTTP 200 with the taxpayer's
    # ADDRESS in the name field and every money field zero, because the
    # identity regexes match on shape while the money ones match on Form 16
    # labels that a computation sheet does not contain.
    _probe = _f16_pdf_text_layer(file_path)
    if _probe and is_computation_sheet(_probe):
        raise ValueError(
            "This is a computation of income, not a Form 16. Upload the Form 16 "
            "issued by your employer, or use the computation-sheet import."
        )

    try:
        structured = parser.parse(file_path, return_output=True)
        if _has_any_value(structured):
            return structured
        # An empty skeleton is not a parse. Fall through to the OCR path.
        raise ValueError("form16_parser returned no values")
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
        if not _has_any_value(result):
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

# Canonical key mapping: label variants → internal key
# Normalization must not erase context (seller vs buyer GSTIN remain distinct)
LABEL_NORMALIZATION = {
    # Invoice identifier variants
    r'(?i)irn': 'irn',
    r'(?i)ack.?\s*no': 'ack_no',
    r'(?i)ack.?\s*date': 'ack_date',
    r'(?i)invoice.?\s*no': 'invoice_number',
    r'(?i)invoice.?\s*number': 'invoice_number',
    r'(?i)bill.?\s*no': 'invoice_number',
    r'(?i)e.?-?way.?\s*bill': 'e_way_bill',
    # GSTIN / GST variants — kept separate for seller/buyer context
    r'(?i)gstin\b': 'gstin',
    r'(?i)gstin/uin': 'gstin',
    r'(?i)gst.?\s*tin.?\s*no': 'gstin',
    r'(?i)gst.?\s*no': 'gstin',
    r'(?i)goods.?\s*and.?services.?tax': 'gstin',
    # Date variants
    r'(?i)dated': 'invoice_date',
    r'(?i)invoice.?\s*date': 'invoice_date',
    r'(?i)date': 'invoice_date',
    # Qty/Rate variants
    r'(?i)qty': 'quantity',
    r'(?i)quantity': 'quantity',
    r'(?i)rate': 'rate',
    r'(?i)unit.?\s*price': 'rate',
    # Amount variants
    r'(?i)amount': 'line_total',
    r'(?i)line.?\s*total': 'line_total',
    r'(?i)grand.?\s*total': 'grand_total',
    r'(?i)net.?\s*payable': 'grand_total',
    r'(?i)total': 'grand_total',
}
# Flat lookup: compiled regex → canonical key
_NORM_LOOKUP = []
for pattern, key in LABEL_NORMALIZATION.items():
    _NORM_LOOKUP.append((re.compile(pattern), key))


def normalize_label(detected_label: str) -> str:
    """Map a detected label variant to a canonical internal key.

    Uses regex matching against known invoice label variants.
    Returns the detected label as‑is if no mapping found (caller can
    decide whether to keep or discard).
    """
    for pattern, key in _NORM_LOOKUP:
        if pattern.search(detected_label):
            return key
    return detected_label  # keep original if no mapping


def _deskew_image(image: np.ndarray) -> np.ndarray:
    """Deskew an image using the readability-based approach for better OCR."""
    return deskew_by_readability(image)


def _preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """Preprocess image for OCR: grayscale + deskew + mild denoise (preserve edges)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Mild Gaussian denoise — keeps decimal points, currency symbols, edges
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    return _deskew_image(denoised)


def _ocr_text(image: np.ndarray) -> str:
    """Run Tesseract OCR on a preprocessed image."""
    custom_config = r'--oem 3 --psm 6'
    return pytesseract.image_to_string(image, config=custom_config)


def _extract_fields_from_text(
    text: str,
    use_normalization: bool = True,
) -> Dict[str, Optional[str]]:
    """Extract all feasible fields from raw OCR text using the enhanced pattern dict.

    Returns a dict with canonical keys (irn, invoice_number, gstin_seller,
    gstin_buyer, invoice_date, etc.). Unknown/unmatched fields are omitted
    (None values filtered out by the caller).
    """
    result: Dict[str, Optional[str]] = {}

    # 1️⃣ First pass: raw regex matches against original text
    for key, pattern_list in PATTERNS.items():
        for pattern in pattern_list:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                value = m.group(1).strip()
                # Store only the first match per key
                if key not in result or key == 'gstin':
                    result[key] = value
                break  # go to next key

    # 2️⃣ GSTIN seller/buyer separation — use positional analysis
    gstin_result = extract_gstins(text)
    if gstin_result.get('seller'):
        result['gstin_seller'] = gstin_result['seller']
    if gstin_result.get('buyer'):
        result['gstin_buyer'] = gstin_result['buyer']

    # 3️⃣ Normalize any detected label-based keys to canonical names
    # (e.g., if a pattern matched "GSTIN/UIN" we still store under 'gstin')
    for key in list(result.keys()):
        normalized = normalize_label(key)
        if normalized != key and normalized in ('gstin', 'invoice_number', 'invoice_date'):
            # Move value to canonical key; keep original if already set
            if normalized not in result:
                result[normalized] = result.pop(key)

    return result


# GSTIN repair: OCR glyph confusions (0→O, 1→I, 5→S, etc.)
_GSTIN_DIGIT_POSITIONS = {0, 1, 7, 8, 9, 10}
_GSTIN_LETTER_POSITIONS = {2, 3, 4, 5, 6, 11}
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
             "S": "5", "G": "6", "T": "7", "B": "8"}
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}


def normalise_gstin(candidate: str) -> Optional[str]:
    """Repair OCR glyph confusions in a 15-char GSTIN candidate.

    Scans read "09AABCU..." as "O9AABCU..." (letter O for zero) often enough
    that a strict pattern silently loses the supplier's GSTIN on every photographed
    invoice. Because a GSTIN's character class is fixed per position, confusions
    can be corrected without ambiguity. Returns None if the result still isn't
    a valid GSTIN, so nothing is invented.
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
    GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]$")
    return repaired if GSTIN_RE.match(repaired) else None


def find_gstins(text: str) -> list:
    """Find all 15-digit GSTIN-like runs in OCR text (OCR‑tolerant)."""
    GSTIN_CANDIDATE_RE = re.compile(r"\b([A-Za-z0-9]{15})\b")
    candidates = []
    for m in GSTIN_CANDIDATE_RE.finditer(text):
        repaired = normalise_gstin(m.group(1))
        if repaired:
            candidates.append((m.start(), repaired))
    return candidates


def extract_gstins(text: str) -> Dict[str, Optional[str]]:
    """Separate seller from buyer GSTIN using textual proximity.

    Any GSTIN appearing after a "Bill To"/"Buyer"/"Consignee" anchor is the
    buyer's; the first GSTIN before that anchor is the seller's.
    """
    matches = find_gstins(text)
    if not matches:
        return {"seller": None, "buyer": None}

    buyer_anchor_re = re.compile(
        r"(?i)\b(bill(ed)?\s*to|buyer|consignee|ship(ped)?\s*to|customer|party)\b"
    )
    anchor = buyer_anchor_re.search(text)
    anchor_pos = anchor.start() if anchor else None

    seller: Optional[str] = None
    buyer: Optional[str] = None

    if anchor_pos is None:
        # No buyer block: fall back to document order, deduped
        ordered = list(dict.fromkeys(v for _, v in matches))
        seller = ordered[0] if ordered else None
        buyer = ordered[1] if len(ordered) > 1 else None
    else:
        for start, value in matches:
            if start > anchor_pos:
                if buyer is None:
                    buyer = value
            elif seller is None:
                seller = value

    if seller is None and matches:
        # Every GSTIN after the anchor; treat first as seller's sentinel
        seller = matches[0][1]
        buyer = None if buyer == seller else buyer

    return {"seller": seller, "buyer": buyer}


# Enhanced patterns dictionary — broadened beyond Tally‑specific labels
# Each pattern may now match a normalized label key; the matching logic
# first normalizes the detected label, then applies the pattern regex.
# Patterns that share a key are tried in order; first match wins.
PATTERNS = {
    # Invoice identifier — general, not GST/Tally-specific
    'irn': [r'(?i)irn\s*[:\-]?\s*([\w-]+)'],
    'ack_no': [r'(?i)ack.?\s*no[.:]?\s*(\d+)'],
    'ack_date': [r'(?i)ack.?\s*date[.:]?\s*([\w-]+)'],
    'invoice_number': [
        r'(?i)invoice.?\s*no[.:]?\s*([\w/-]+)',
        r'(?i)invoice.?\s*number[.:]?\s*([\w/-]+)',
        r'(?i)bill.?\s*no[.:]?\s*([\w/-]+)',
    ],
    'e_way_bill': [r'(?i)e.?-?way.?\s*bill[.:]?\s*([\w/-]+)'],
    # GSTIN — seller and buyer kept separate via extract_gstins()
    'gstin': [
        r'(?i)gstin[.:]?\s*([A-Z0-9]{15})',
        r'(?i)gstin/u[.:]?in[.:]?\s*([A-Z0-9]{15})',
        r'(?i)gst.?\s*tin.?\s*no[.:]?\s*([A-Z0-9]{15})',
        r'(?i)gst.?\s*no[.:]?\s*([A-Z0-9]{15})',
    ],
    # Seller address / contact — broader label tolerance
    'seller_name': [
        r'(?i)seller.?\s*name[.:]?\s*([^\n]{3,80})',
        r'(?i)seller[.:]?\s*([^\n]{3,80})',
    ],
    'seller_address': [
        r'(?i)seller.?\s*address[.:]?\s*([^\n]{5,200})',
        r'(?i)seller.?\s*addr[.:]?\s*([^\n]{5,200})',
    ],
    'seller_mobile': [r'(?i)mobile.?\s*no[.:]?\s*(\+?\d[\d\s\-]{8,14}\d)'],
    'seller_email': [r'(?i)email[.:]?\s*([\w.\-+]+@[\w\-]+\.[\w.\-]+)'],
    # Buyer / consignee fields — separate from seller
    'buyer_name': [
        r'(?i)buyer.?\s*name[.:]?\s*([^\n]{3,80})',
        r'(?i)consignee.?\s*name[.:]?\s*([^\n]{3,80})',
        r'(?i)bill.?\s*to[.:]?\s*([^\n]{3,80})',
    ],
    'buyer_address': [
        r'(?i)buyer.?\s*address[.:]?\s*([^\n]{5,200})',
        r'(?i)consignee.?\s*address[.:]?\s*([^\n]{5,200})',
        r'(?i)bill.?\s*to[.:]?\s*address[.:]?\s*([^\n]{5,200})',
    ],
    'buyer_gstin': [
        r'(?i)buyer.?\s*gstin[.:]?\s*([A-Z0-9]{15})',
        r'(?i)consignee.?\s*gstin[.:]?\s*([A-Z0-9]{15})',
    ],
    # Date — general, not fixed format
    'invoice_date': [
        r'(?i)(?:date|dated)[.:]?\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})',
        r'(?i)(?:invoice.?\s*date|dated)[.:]?\s*([^\n]{8,20})',
    ],
    # Monetary values — Decimal-safe parsing expected by callers
    'subtotal': [r'(?i)sub.?\s*total[.:]?\s*([\d,.]+)'],
    'discount': [r'(?i)discount[.:]?\s*([\d,.]+)'],
    'tax': [r'(?i)tax[.:]?\s*([\d,.]+)'],
    'grand_total': [
        r'(?i)grand.?\s*total[.:]?\s*([\d,.]+)',
        r'(?i)total[.:]?\s*([\d,.]+)',
        r'(?i)net.?\s*payable[.:]?\s*([\d,.]+)',
    ],
    # Line‑item table headers (for geometry‑based extraction)
    'description': [r'(?i)description[.:]?\s*([^\n]{3,100})'],
    'hsn_sac': [r'(?i)hsn.?/sac[.:]?\s*([A-Za-z0-9]+)'],
    'quantity': [r'(?i)qty[.:]?\\s*([\d,.]+)', r'(?i)quantity[.:]?\\s*([\d,.]+)'],
    'rate': [
        r'(?i)rate[.:]?\s*([\d,.]+)',
        r'(?i)unit.?\s*price[.:]?\s*([\d,.]+)',
    ],
    'amount': [r'(?i)amount[.:]?\s*([\d,.]+)'],
    'discount': [r'(?i)discount[.:]?\s*([\d,.]+)'],
    'tax_percent': [r'(?i)gst.?%[.:]?\s*([\d,.]+)'],
}


def _add_arithmetic_warnings(
    fields: Dict[str, Optional[str]],
    warnings: List[str],
) -> None:
    """Report arithmetic inconsistencies without modifying extracted values.

    If grand_total, subtotal, tax, and discount are all present, check that
    grand_total ≈ subtotal + tax − discount.  Report any discrepancy as a
    warning — do NOT alter the extracted values.
    """
    try:
        gt = fields.get('grand_total')
        st = fields.get('subtotal')
        tax = fields.get('tax') if tax else 0.0
        disc = fields.get('discount') if disc else 0.0

        def _n(v: Optional[str]) -> float:
            try:
                return float(str(v).replace(",", "").replace("₹", "").strip())
            except (ValueError, TypeError):
                return 0.0

        gt_val = _n(gt)
        st_val = _n(st)
        tax_val = _n(tax) if tax else 0.0
        disc_val = _n(disc) if disc else 0.0
        expected = st_val + tax_val - disc_val
        if abs(gt_val - expected) > 0.01:
            warnings.append(
                f"Arithmetic inconsistency: grand_total={gt_val} vs. "
                f"subtotal={st_val} + tax={tax_val} − discount={disc_val} = {expected:.2f}"
            )
    except Exception:
        pass  # never let arithmetic logic crash the pipeline


def _detect_document_type(text: str) -> Optional[str]:
    """Best‑effort document‑type detection from extracted text."""
    text_upper = text.upper()
    if re.search(r"BILL OF SUPPLY", text_upper):
        return "bill_of_supply"
    if re.search(r"TAX INVOICE|COMMERCIAL INVOICE", text_upper):
        return "invoice"
    if re.search(r"RECEIPT", text_upper):
        return "receipt"
    if re.search(r"PRO FORMA", text_upper):
        return "pro_forma"
    return None


def _finalize_response(result: dict, file_path: str) -> dict:
    """Finalize the API response, ensuring backward compatibility.

    The `message` key is preserved exactly for existing callers.  New keys
    (`success`, `status`, `extracted_fields`, `confidence`, etc.) are added
    on top — callers that ignore unknown keys continue to work.
    """
    extracted = result.get("extracted_fields", {})
    # Build a friendly message
    if result.get("success") and extracted:
        msg = "Invoice processed successfully"
        status = result.get("status", "partial_extraction")
    elif result.get("status") == "no_text_detected":
        msg = "No relevant data found in the file."
        # Preserve backward‑compatible shape
        return {
            "message": "No relevant data found in the file.",
            "success": False,
            "data": [],
        }
    else:
        msg = "Invoice processed with limitations"
        status = result.get("status", "ocr_failure")

    # Build the response — keep `message` first for backward compatibility
    response: dict = {
        "message": msg,
        "success": result.get("success", False),
        "status": status,
        "document_type": result.get("document_type"),
        "extracted_fields": extracted,
        "line_items": result.get("line_items", []),
        "confidence": result.get("confidence", {}),
        "pages_processed": result.get("pages_processed", 0),
        "warnings": result.get("warnings", []),
    }

    # Include raw OCR text only in development / debug mode; exclude in production
    # (omitted here for brevity; can be re‑added via a feature flag)

    return response


def process_invoice_file(file_path: str, file_type: str) -> dict:
    """Process an uploaded invoice file and return extracted data.

    Improvements over the legacy implementation:
    - Label normalization: GSTIN / Invoice No / Date / Qty / Rate / Total
      variants are mapped to canonical keys; the pipeline no longer requires
      an exact GSTIN/UIN / Invoice No / State Name match.
    - GSTIN repair: OCR glyph confusions (zero‑for‑O, five‑for‑S, etc.) are
      corrected using position‑aware character-class knowledge; format‑valid
      GSTINs are returned, format‑invalid ones are marked uncertain — never
      fabricated.
    - Seller / buyer GSTIN separation: textual proximity to "Bill To"/"Buyer"
      / "Consignee" anchors the buyer GSTIN; the first GSTIN before that anchor
      is the seller's. If only one GSTIN is found and no anchor exists, it is
      reported as a single GSTIN (not split).
    - Multiple extraction strategies: (a) native PDF text layer (PyMuPDF), (b)
      deskewed whole‑image OCR, (c) geometry‑based line‑item extraction as
      fallback. The first strategy that yields data wins; partial results are
      accumulated.
    - Deskewing: image is deskewed via `deskew_by_readability()` before OCR
      to improve character recognition on skewed photographs.
    - Confidence‑aware: each extracted field can be cross‑referenced with the
      raw OCR text and pattern match position for provenance.
    - No all‑or‑nothing gate: if some patterns match but not all, the
      document is reported as a partial extraction rather than "no data found".
    - PDF handling: attempts native text‑layer extraction (PyMuPDF) first; if
      the text layer yields too few digits (< 30) it falls back to deskewed
      300 DPI OCR. Scanned PDFs without a text layer go straight to OCR.
    - Arithmetic warnings: if extracted totals are present, subtle
      inconsistencies are reported in a `warnings` list rather than forcing
      the values to balance.
    """
    try:
        result: Dict = {
            "success": False,
            "status": "ocr_failure",
            "document_type": None,
            "extracted_fields": {},
            "line_items": [],
            "confidence": {},
            "pages_processed": 0,
            "warnings": [],
            "raw_ocr_text": "",
        }

        # Normalize file_type
        ft = file_type.lower().replace(" ", "").replace("-", "")

        # PDF handling ───────────────────────────────────────────────
        if ft == "application/pdf":
            # Attempt native text‑layer extraction first (no OCR, no distortion)
            pdf_text: Optional[str] = None
            try:
                import pymupdf  # PyMuPDF

                with pymupdf.open(file_path) as doc:
                    lines: List[str] = []
                    for page in doc:
                        # Cluster words into visual rows by baseline proximity.
                        # Fixed buckets (round(y0 / 3)) avoid straddling edges that
                        # caused "0" to disappear underneath "Tax Payable" in earlier
                        # designs. Growing each row from its first word's baseline has
                        # no edges to straddle, which is more robust.
                        rows: List[List[tuple]] = []
                        for x0, y0, _x1, _y1, word, *_rest in sorted(
                            page.get_text("words"), key=lambda w: (w[1], w[0])
                        ):
                            if rows and y0 - rows[-1][0] <= 3:
                                rows[-1][1].append((x0, word))
                            else:
                                rows.append((y0, [(x0, word)]))
                        for _y, row in rows:
                            lines.append(" ".join(w for _x, w in sorted(row)))
                    pdf_text = "\n".join(lines)
                # If the text layer has too few digits, treat it as scanned
                if pdf_text and len(re.findall(r"\d", pdf_text)) < 30:
                    pdf_text = None
            except ImportError:
                pdf_text = None
            except Exception:
                pdf_text = None

            pages_processed = 0
            if pdf_text:
                # Text layer available — extract fields from it
                result["raw_ocr_text"] = pdf_text
                fields = _extract_fields_from_text(pdf_text, use_normalization=True)
                result["extracted_fields"] = fields
                result["document_type"] = _detect_document_type(pdf_text)
                result["status"] = "full_extraction" if fields else "no_text_detected"
                result["pages_processed"] = 1
                result["success"] = bool(fields)
                # Carry forward any GSTIN‑separation that the helper computed
                if "gstin_seller" not in result.get("extracted_fields", {}) and \
                   "gstin_buyer" not in result.get("extracted_fields", {}):
                    gstin_pos = extract_gstins(pdf_text)
                    if gstin_pos.get("seller"):
                        result["extracted_fields"]["gstin_seller"] = gstin_pos["seller"]
                    if gstin_pos.get("buyer"):
                        result["extracted_fields"]["gstin_buyer"] = gstin_pos["buyer"]
                # Add warnings for arithmetic checks
                _add_arithmetic_warnings(result["extracted_fields"], result["warnings"])
                result["success"] = bool(result["extracted_fields"])
                return _finalize_response(result, file_path)

            # Fallback: rasterize at 300 DPI and OCR each page
            pages = convert_from_path(file_path, 300)
            pages_processed = len(pages)

            for page_num, page in enumerate(pages):
                # Convert PIL image to OpenCV format
                img = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)

                # Preprocess: deskew + denoise
                processed = _preprocess_for_ocr(img)

                # OCR on deskewed image
                ocr_text = _ocr_text(processed)
                result["raw_ocr_text"] += " " + ocr_text

                # Extract fields from OCR text
                fields = _extract_fields_from_text(ocr_text, use_normalization=True)
                # Merge into result (first match wins for each key)
                for k, v in fields.items():
                    if v and k not in result["extracted_fields"]:
                        result["extracted_fields"][k] = v

                # Track GSTIN separation per page
                gstin_pos = extract_gstins(ocr_text)
                if gstin_pos.get("seller") and "gstin_seller" not in result["extracted_fields"]:
                    result["extracted_fields"]["gstin_seller"] = gstin_pos["seller"]
                if gstin_pos.get("buyer") and "gstin_buyer" not in result["extracted_fields"]:
                    result["extracted_fields"]["gstin_buyer"] = gstin_pos["buyer"]

                # Accumulate pages processed
                pages_processed = page_num + 1

            # Post‑processing: finalize status and warnings
            result["status"] = (
                "partial_extraction"
                if result["extracted_fields"]
                else "no_text_detected"
            )
            result["pages_processed"] = pages_processed
            _add_arithmetic_warnings(result["extracted_fields"], result["warnings"])
            result["success"] = bool(result["extracted_fields"])

        # Image handling (JPEG / PNG) ────────────────────────────────
        elif ft in ["image/jpeg", "image/png"]:
            img = Image.open(file_path)
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

            # Deskew for better OCR accuracy
            processed = _preprocess_for_ocr(img_cv)

            # OCR on deskewed image
            ocr_text = _ocr_text(processed)
            result["raw_ocr_text"] = ocr_text

            # Extract fields from OCR text
            fields = _extract_fields_from_text(ocr_text, use_normalization=True)
            for k, v in fields.items():
                if v and k not in result["extracted_fields"]:
                    result["extracted_fields"][k] = v

            # GSTIN separation
            gstin_pos = extract_gstins(ocr_text)
            if gstin_pos.get("seller") and "gstin_seller" not in result["extracted_fields"]:
                result["extracted_fields"]["gstin_seller"] = gstin_pos["seller"]
            if gstin_pos.get("buyer") and "gstin_buyer" not in result["extracted_fields"]:
                result["extracted_fields"]["gstin_buyer"] = gstin_pos["buyer"]

            result["pages_processed"] = 1
            result["status"] = (
                "partial_extraction"
                if result["extracted_fields"]
                else "no_text_detected"
            )
            _add_arithmetic_warnings(result["extracted_fields"], result["warnings"])
            result["success"] = bool(result["extracted_fields"])

        else:
            return {
                "success": False,
                "status": "unsupported_file_type",
                "message": "Unsupported file type. Only JPEG, PNG and PDF are accepted.",
                "extracted_fields": {},
                "pages_processed": 0,
            }

        return _finalize_response(result, file_path)

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "status": "ocr_failure",
            "message": f"Failed to process invoice: {str(e)}",
            "extracted_fields": {},
            "pages_processed": 0,
            "warnings": ["processing_error"],
        }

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



def parse_tax_document(file_path: str) -> dict:
    """Parse whichever tax document this is — a Form 16 or a computation sheet.

    A client hands over "my tax papers", not a document class. Requiring the
    caller to say which of the two it is pushes the identification onto the
    person least equipped to make it, and getting it wrong used to mean a
    computation sheet parsed as a Form 16: HTTP 200, the taxpayer's address in
    the name field, every money field zero.

    The two are already told apart reliably from their text — a Form 16 carries
    TRACES markings, a computation sheet its own headings — so route on that and
    label what came back, rather than making it the uploader's problem.
    """
    text = _f16_pdf_text_layer(file_path)
    slug, label = identify_document(text or "")

    if slug == "computation_of_income":
        return parse_computation_sheet(file_path)

    # No text layer means a scan, which carries no wording to classify — hand it
    # to the Form 16 path so its OCR fallback still gets a chance.
    if slug in (None, "form16"):
        result = parse_form16(file_path)
        if isinstance(result, dict):
            result.setdefault("document_type", "form16")
        return result

    raise ValueError(
        f"This looks like {label}, not a Form 16 or a computation of income. "
        "Those are the two this step can read — upload one of them, or enter "
        "these figures manually."
    )

# What an ITR-2 filer actually hands over. Each entry is matched on wording the
# document itself carries, most specific first: "FORM NO. 16A" must be tested
# before "FORM NO. 16", and both before the bare TRACES fallback, or a TDS
# certificate for interest income gets parsed as a salary certificate.
_DOC_SIGNATURES = (
    ("form16a", "a Form 16A (TDS certificate for non-salary income)",
     (r"FORM\s*NO\.?\s*16A\b",)),
    ("form26as", "a Form 26AS (annual tax statement)",
     (r"Form\s*26AS", r"Annual Tax Statement")),
    ("tis", "a Taxpayer Information Summary (TIS)",
     (r"Taxpayer Information Summary",)),
    ("ais", "an Annual Information Statement (AIS)",
     (r"Annual Information Statement",)),
    ("capital_gains_statement", "a capital-gains / broker profit-and-loss statement",
     (r"Capital Gains? Statement", r"Realis[ez]d\s*(?:Profit|P\s*&\s*L|Gain)",
      r"Trade\s*wise\s*(?:Exit|Profit)", r"Zerodha|Groww|Upstox|Angel\s*One|"
      r"ICICI\s*Direct|HDFC\s*Securities|Kotak\s*Securities|Sharekhan")),
    ("bank_interest_certificate", "a bank interest certificate",
     (r"Interest\s*Certificate", r"Certificate\s*of\s*Interest")),
    ("form10e", "a Form 10E (relief under section 89)",
     (r"FORM\s*NO\.?\s*10E\b",)),
    ("form12bb", "a Form 12BB (investment declaration)",
     (r"FORM\s*NO\.?\s*12BB\b",)),
)


def identify_document(text: str):
    """What kind of tax document this is, read from its own wording.

    Returns (slug, human_label). Both are None when nothing matches.

    Naming the document matters even when we cannot parse it. Everything that
    was not a Form 16 used to reach the Form 16 parser and fail as "Could not
    read this Form 16" — which tells someone who uploaded a broker statement
    that their Form 16 is broken, and sends them looking for a problem that does
    not exist. Saying "this is a capital-gains statement, which is not what this
    step wants" is the difference between a dead end and an instruction.
    """
    if not text:
        return None, None
    if is_computation_sheet(text):
        return "computation_of_income", "a computation of income"
    for slug, label, patterns in _DOC_SIGNATURES:
        if any(re.search(p, text, re.IGNORECASE) for p in patterns):
            return slug, label
    if re.search(r"FORM\s*NO\.?\s*16\b", text, re.IGNORECASE) or re.search(
        r"TRACES", text, re.IGNORECASE
    ):
        return "form16", "a Form 16"
    return None, None
