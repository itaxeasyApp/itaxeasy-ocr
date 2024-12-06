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
pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'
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

def convert_pdf_page_to_image(pdf_path: str, output_folder: str, page_number: int = 0) -> str:
    """
    Convert a specified PDF page to an image and save it to the output folder.
    """
    os.makedirs(output_folder, exist_ok=True)
    images = convert_from_path(pdf_path, first_page=page_number + 1, last_page=page_number + 1)
    if not images:
        raise ValueError(f"No images extracted from page {page_number}")
    
    image_path = os.path.join(output_folder, f"page_{page_number + 1}.jpg")
    images[0].save(image_path, "JPEG")
    return image_path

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

    # Regex for Name (Assuming name is in "First Last" format)
    name_regex = r'\b([A-Z][a-z]+(?: [A-Z][a-z]+)?)\b'
    names = re.findall(name_regex, ocr_text)

    return {
        "Aadhar Numbers": aadhar_numbers[0],
        "Date of Birth": dob[0],
        "Gender": gender[0],
        "Mobile Numbers": mobile_numbers[0],
        "Names": names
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

    return extracted_fields

# Form 16 parsing function (already defined)
parser = build_parser()

def parse_form16(file_path: str) -> dict:
    # Parse the Form 16 PDF and return the extracted data
    parsed_data = parser.parse(file_path, return_output=True)
    return parsed_data

def process_invoice_file(file_path, file_type):
    try:
        extracted_text = ""

        if file_type == "application/pdf":
            # Convert PDF to images (one image per page)
            pages = convert_from_path(file_path, 300)  # 300 DPI for better OCR quality
            
            # Process only the first page
            first_page = pages[0]  # Get the first page of the PDF
            
            # Convert the first page to OpenCV format
            first_page_cv = cv2.cvtColor(np.array(first_page), cv2.COLOR_RGB2BGR)
            
            # Perform OCR using pytesseract on the first page
            extracted_text = pytesseract.image_to_string(first_page_cv)

        elif file_type in ["image/jpeg", "image/png"]:
            # If the file is an image, use OCR directly
            img = Image.open(file_path)
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            extracted_text = pytesseract.image_to_string(img_cv)

        else:
            raise HTTPException(status_code=400, detail="Unsupported file type for processing.")
        
        # Define regex patterns to extract specific information
        patterns = {
            "name": r"(?i)\bname\b.*?([A-Za-z0-9\s]+)\b",
            "account_type": r"(?i)A/C Type: (\w+)",
            "address": r"(?i)Address\s*[:,-]?\s*([\w\s,]+)",
            "account_number": r"(?i)A/C No: (\d+)",
            "ifsc_code": r"(?i)IFSC Code: (\w+)",
            "transaction_period": r"(?i)Transaction Period: (\d{2}/\d{2}/\d{4}) To (\d{2}/\d{2}/\d{4})",
            "cust_id": r"(?i)Cust ID: (\d+)",
        }

        # Extract matching information using regex
        extracted_data = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, extracted_text)
            if match:
                extracted_data[key] = match.group(1).strip()  # Use group(1) to capture the matched text
        print(extracted_data)
        # Return the extracted data
        return {"message": "Invoice processed successfully", "data": extracted_data}

    except Exception as e:
        return {"message": "Failed to process invoice", "error": str(e)}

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
    # Load the image
    image = cv2.imread(file_path)

    # Deskew the image based on readability
    image = deskew_by_readability(image)

    # Perform OCR on the full image
    custom_config = r'--psm 6'
    ocr_text = pytesseract.image_to_string(image, config=custom_config)

    # Extract fields from the full image OCR text
    extracted_fields = extract_fields_with_labels(ocr_text)

    # Load YOLO model
    model = YOLO('yolov8n.pt')  # Load your specific YOLO model here

    # Perform YOLO detection
    results = model.predict(image, conf=0.25)  # Set the confidence threshold

    # Process YOLO results and extract OCR text from detected regions
    box_data = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0][:4])  # Extract bounding box coordinates

            # Crop the detected region
            roi = image[y1:y2, x1:x2]

            # Perform OCR on the cropped region
            ocr_text_box = pytesseract.image_to_string(roi, config=custom_config)

            # Extract fields from the detected region
            extracted_box_fields = extract_fields_with_labels(ocr_text_box)
            box_data.append({
                "box_coordinates": [x1, y1, x2, y2],
                "extracted_fields": extracted_box_fields
            })

    # Combine full-image results and YOLO box results
    result_json = {
        "full_image_extracted_fields": extracted_fields,
        "detected_boxes": box_data
    }
    print(result_json)
    return json.dumps(result_json, indent=4)

def extract_fields_with_labels(ocr_text):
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