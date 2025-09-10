import aiofiles
from pdf2image import convert_from_path
from fastapi import HTTPException, FastAPI, UploadFile, File
from typing import List, Dict
import os
import cv2
import pytesseract
import numpy as np
import re
from ultralytics import YOLO
from form16_parser import build_parser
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
# Load the YOLO models
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
best_model_path = os.path.join(MODEL_DIR, 'best.pt')
aadhar_model_path = os.path.join(MODEL_DIR, 'yolov8n.pt')
print(best_model_path)
# Verify paths
if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory does not exist: {MODEL_DIR}")
if not os.path.isfile(best_model_path):
    raise FileNotFoundError(f"PAN model not found: {best_model_path}")
if not os.path.isfile(aadhar_model_path):
    raise FileNotFoundError(f"Aadhar model not found: {aadhar_model_path}")

# Configure device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)

# Load models
try:
    model_pan = YOLO(best_model_path).to(device)
    print("PAN model loaded successfully.",model_pan)
    model_aadhar = YOLO(aadhar_model_path).to(device)
    print("Aadhar model loaded successfully.",model_aadhar)
except Exception as e:
    print("Error loading models:", e)
    raise

async def save_file(file, folder: str) -> str:
    """Save uploaded file to the specified folder."""
    os.makedirs(folder, exist_ok=True)  # Ensure the folder exists
    file_location = os.path.join(folder, file.filename)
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

# Regex patterns for extracting specific fields
def extract_fields(ocr_text: str) -> Dict[str, List[str]]:
    # Regex for Aadhar Number (12 digits)
    aadhar_regex = r'\b\d{4}\s\d{4}\s\d{4}\b'
    aadhar_numbers = re.findall(aadhar_regex, ocr_text)

    # Keep only the first Aadhar number if multiple are found
    if len(aadhar_numbers) > 1:
        aadhar_numbers = [aadhar_numbers[0]]

    # Regex for Date of Birth (DD/MM/YYYY)
    dob_regex = r'\b\d{2}/\d{2}/\d{4}\b'
    dob = re.findall(dob_regex, ocr_text)

    # Regex for Gender (Male/Female)
    gender_regex = r'\b(MALE|FEMALE)\b'
    gender = re.findall(gender_regex, ocr_text)

    # Regex for Mobile Number (10 digits)
    mobile_regex = r'\b\d{10}\b'
    mobile_numbers = re.findall(mobile_regex, ocr_text)

    address_pattern = r'(?:Address\s*:\s*)?([\w\s,/-]+)\n([\w\s,/-]+)\n([\w\s,/-]+)\n?PIN\s*[:.-]?\s*(\d{6})'
    address = re.findall(address_pattern, ocr_text)
    # Regex for Name (Assuming name is in "First Last" format)
    name_regex = r'\b([A-Z][a-z]+(?: [A-Z][a-z]+)?)\b'
    names = re.findall(name_regex, ocr_text)
    print(address)
    return {
        "Aadhar Numbers": aadhar_numbers,
        "Date of Birth": dob,
        "Gender": gender,
        "Mobile Numbers": mobile_numbers,
        "Names": names,
        "address":address
    }

# Function to process uploaded image and extract Aadhar fields
def process_image(image_path: str) -> Dict[str, List[str]]:
    # Load the image
    image = cv2.imread(image_path)

    # Deskew the image for better OCR accuracy
    image = deskew_by_readability(image)

    # Perform OCR on the entire image
    ocr_text = pytesseract.image_to_string(image)

    # Apply regex to extract specific information
    extracted_fields = extract_fields(ocr_text)

    # Use YOLO to detect areas of interest (optional)
    results = model_aadhar.predict(image, conf=0.25)  # Set the confidence threshold as needed
    print(results)
    # Process the bounding boxes detected by YOLO and perform OCR on them
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0][:4])  # Extract coordinates of the bounding box

            # Crop the detected region
            roi = image[y1:y2, x1:x2]

            # Perform OCR on the cropped image
            ocr_text_box = pytesseract.image_to_string(roi)

            # Apply regex to extract specific fields from the cropped image
            extracted_fields_box = extract_fields(ocr_text_box)

            # Merge the fields extracted from the box with the full image fields
            for key in extracted_fields_box:
                extracted_fields[key].extend(extracted_fields_box[key])
            print(extract_fields)
    return extracted_fields

# Form 16 parsing function (already defined)
parser = build_parser()

def parse_form16(file_path: str) -> dict:
    # Parse the Form 16 PDF and return the extracted data
    parsed_data = parser.parse(file_path, return_output=True)
    return parsed_data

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


