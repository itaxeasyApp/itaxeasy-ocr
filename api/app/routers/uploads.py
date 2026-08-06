from fastapi import APIRouter, File, UploadFile, HTTPException
from app.utils.helpers import save_file, convert_pdf_pages_to_images, process_image, process_pan_image, parse_form16, parse_tax_document, process_invoice_file,delete_file,process_dl_image,process_bank_stat,pdf_gst_extraction
from app.utils.purchase_invoice import parse_purchase_invoice
from typing import Dict, List
import shutil
import os
import re

router = APIRouter()

async def delete_file(file_path: str):
    """Helper function to delete a file after processing"""
    try:
        os.remove(file_path)
    except Exception as e:
        print(f"Failed to delete file {file_path}: {e}")

@router.post("/invoice")
async def process_invoice(file: UploadFile = File(...)):
    # Validate the file type
    if file.content_type not in ["application/pdf", "image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Only PDF or image files are accepted.")
    
    # Save the uploaded file
    try:
        file_path = await save_file(file, "uploads/invoice")
        
        # Process the file based on its type (PDF or image)
        result = process_invoice_file(file_path, file.content_type)

        # Clean up the uploaded file after processing
        await delete_file(file_path)
        
        return result

    except Exception as e:
        await delete_file(file_path)  # Ensure the file is deleted in case of an error
        raise HTTPException(status_code=500, detail=f"Error processing the invoice: {str(e)}")


@router.post("/aadhar")
async def process_aadhar(file: UploadFile = File(...)):
    if file.content_type not in ["application/pdf", "image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Only PDF or image files are accepted.")
    # Save the uploaded file
    file_path = await save_file(file, "uploads/aadhar")
    
    try:
        print(file.content_type)
        # If PDF, convert each page to an image and merge the fields found on any
        # page (the previous code referenced `extracted_fields` before it was
        # assigned, so a PDF upload always crashed with a NameError).
        if file.content_type == "application/pdf":
            extracted_fields = {}
            for image_path in convert_pdf_pages_to_images(file_path, "uploads/aadhar"):
                page_fields = process_image(image_path)
                for key, values in page_fields.items():
                    bucket = extracted_fields.setdefault(key, [])
                    for value in values:
                        if value not in bucket:
                            bucket.append(value)
        else:
            # If image, process directly
            extracted_fields = process_image(file_path)
        
        # Return the processed data
        return {"message": "Aadhar processed successfully", "extracted_fields": extracted_fields}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process Aadhar: {e}")
    finally:
        # Ensure the file is deleted after processing
        await delete_file(file_path)


@router.post("/pan")
async def process_pan(file: UploadFile = File(...)):
    # Step 1: Validate file type
    if file.content_type not in ["application/pdf", "image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Only PDF or image files are accepted.")
    
    # Step 2: Save the uploaded file
    file_path = await save_file(file, "uploads/pan")
    
    try:
        # Step 3: If image, process and extract PAN data
        if file.content_type in ["image/jpeg", "image/png"]:
            extracted_data = await process_pan_image(file_path)

            # Step 4: Prepare processed data
            processed_data = []
            for item in extracted_data:
                label = item["label"]
                text = item["text"].strip()

                # Apply regex cleaning for specific fields
                if label.lower() == "name":
                    text = re.sub(r"[^A-Za-z\s]", "", text).strip().upper()
                elif label.lower() == "father's name":
                    text = re.sub(r"[^A-Za-z\s]", "", text).strip().upper()
                else:
                    text = text

                processed_data.append({
                    "label": label,
                    "confidence": item.get("confidence", 0.0),
                    "text": text
                })

            return {
                "message": "PAN processed successfully",
                "data": processed_data
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PAN image: {e}")
    finally:
        # Ensure the file is deleted after processing
        await delete_file(file_path)


@router.post("/parse_form16")
async def parse_form16_endpoint(file: UploadFile = File(...)) -> dict:
    # Save the uploaded file to the server
    upload_dir = './uploads/'
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file.filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Parse the Form 16 PDF
    try:
        parsed_data = parse_form16(file_path)
    except ValueError as e:
        # Unparseable / unsupported PDF — a client problem, not a server crash.
        # (helpers.parse_form16 has already logged the full traceback.)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not parse Form 16 PDF: {e}")
    finally:
        # Clean up the uploaded file after processing
        await delete_file(file_path)

    # Return the parsed data as JSON
    return parsed_data

@router.post("/parse_tax_document")
async def parse_tax_document_endpoint(file: UploadFile = File(...)) -> dict:
    """Accept a Form 16 or a computation sheet and work out which it is.

    /parse_form16 deliberately refuses anything that is not a Form 16, so it
    stays the strict endpoint. This one takes either and says in the response
    which it read, so the app can offer a single "upload your document" step.
    """
    upload_dir = './uploads/'
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        return parse_tax_document(file_path)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not parse this document: {e}")
    finally:
        await delete_file(file_path)


@router.post("/purchase-invoice")
async def process_purchase_invoice(file: UploadFile = File(...)):
    """Extract a supplier invoice into structured fields for the purchase-invoice form.

    Purchase invoices only — the app never calls this for sales invoices.

    Returns header fields, line items, totals and payment mode. Every field is
    nullable: anything not found on the page comes back null rather than guessed,
    because the user reviews and completes the form before saving. A missing
    line-item table is reported via `meta.table_found`, not as an empty invoice.
    """
    if file.content_type not in ["application/pdf", "image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only PDF, JPEG or PNG files are accepted.",
        )

    file_path = None
    try:
        file_path = await save_file(file, "uploads/purchase-invoice")
        result = parse_purchase_invoice(file_path, file.content_type)
        return {"message": "Purchase invoice processed successfully", "data": result}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing the invoice: {e}")
    finally:
        # Never retain a customer's invoice on the server.
        if file_path:
            await delete_file(file_path)


@router.get("/")
async def home():
    """Default route for health check or basic info."""
    return {"message": "Welcome to the OCR API!"}

@router.post("/driving_licence")
async def process_driving_licence(file: UploadFile = File(...)):
    """Process a Driving Licence file (PDF or image) and extract relevant fields."""
    if file.content_type not in ["application/pdf", "image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Only PDF or image files are accepted.")

    file_path = await save_file(file, "uploads/driving_licence")
    print(file)
    
    try:
        if file.content_type == "application/pdf":
            # Convert the first page of the PDF to an image
            image_path = convert_pdf_page_to_image(file_path, "uploads/driving_licence", page_number=0)
            extracted_fields = process_dl_image(image_path)
        else:
            extracted_fields = process_dl_image(file_path)

        # Return the extracted fields directly
        return {"message": "Driving Licence processed successfully", "data": extracted_fields}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process Driving Licence: {e}")
    finally:
        await delete_file(file_path)

@router.post("/process-bank-statement")
async def process_bank_statement(file: UploadFile = File(...)):
    try:
        # Save the uploaded file to a temporary location
        upload_dir = './uploads/'
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Call the function to process the bank statement
        result = process_bank_stat(file_path,num_rows=3)

        return result  # Return the result as JSON

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        await delete_file(file_path)

@router.post("/process-gst")
async def process_gst_route(file: UploadFile = File(...)):
    try:
        # Save the uploaded file to a temporary location
        upload_dir = './uploads/gst_files/'  # Folder where the files will be saved
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)

        # Save the file temporarily
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Call the process_gst function to process the file
        result = pdf_gst_extraction(file_path)  # Call your process_gst function to process the uploaded file

        # Delete the file after processing
        os.remove(file_path)

        # Return the result from the process_gst function
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process GST document: {str(e)}")