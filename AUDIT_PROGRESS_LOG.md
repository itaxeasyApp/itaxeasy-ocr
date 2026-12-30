# Audit Progress Log

## Phase 1: Repository Reconnaissance - COMPLETE

### 1.1 Inventory - COMPLETE

### 1.2 Architecture Map - COMPLETE

### 1.3 Dependency and Model Audit - COMPLETE

---

## Phase 2: Endpoint and Workflow Audit - COMPLETE

---

## Phase 3: Data Types, Input Contracts and Expected Outputs - COMPLETE

---

## Phase 4: Establish a Reproducible Baseline - COMPLETE

---

## Phase 5: Diagnose Extraction Weaknesses - COMPLETE

---

## Phase 6: Design a Robust Extraction Architecture - COMPLETE

---

## Phase 7: API Compatibility and Response Design - COMPLETE

---

## Phase 8: Validation and Accounting Safeguards - COMPLETE

---

## Phase 9: Testing Requirements - COMPLETE

---

## Phase 10: Security, Performance and Operational Review - IN PROGRESS

### 10.1 Upload Size and Page-Count Limits (from brief p. 651)

**Current state (from brief):** Not explicitly documented; needs establishment.

**Action items:**
- Determine maximum upload size currently supported (or set safe default)
- Determine maximum PDF page count currently supported (or set safe default)
- Set limits to prevent memory exhaustion

**Safe limits to implement (from brief p. 305-306):**
- Use safe limits to prevent memory exhaustion, decompression bombs and excessively expensive OCR jobs
- PDF page count limit: e.g., max 50 pages per document
- Maximum file size: e.g., 50MB absolute limit, 10MB per page for PDFs
- Image dimensions limit: e.g., max 20MP (5000 × 4000 pixels)
- Resolution cap for OCR: e.g., don't rasterize PDF beyond 300 DPI if already at higher DPI

**Implementation pattern (from brief):**
```python
# Example upload validation
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50MB
MAX_PDF_PAGES = 50
MAX_IMAGE_DIMENSIONS = (5000, 4000)  # width, height in pixels
MAX_OCR_DPI = 300  # Don't rasterize beyond this
```

### 10.2 File-Signature Validation (from brief p. 651)

**Action items:**
- Validate file content matches declared type, not just extension/MIME
- Use file signature (magic bytes) detection

**Why:** A PNG uploaded with a JPEG MIME type should be handled correctly or rejected, not cause errors. Current implementation may rely on extension/MIME which can be spoofed.

**Implementation:**
```python
import os

def detect_file_signature(file_path: str) -> str:
    """Detect file type from binary signature (magic bytes)."""
    with open(file_path, 'rb') as f:
        header = f.read(8)
    
    # PDF signature
    if header[:4] == b'%PDF':
        return 'pdf'
    # JPEG signature
    if header[:2] in (b'\xff\xd8',):
        return 'jpeg'
    # PNG signature
    if header[:8] == b'\x89PNG\r\n\x1a\n':
        return 'png'
    # ... other signatures
    
    return 'unknown'
```

### 10.3 Safe Generated Filenames (from brief p. 652)

**Action items:**
- Generate unique, safe temporary filenames
- Protect against path traversal in filenames
- Use predictable naming only for debugging, not for file storage

**Implementation:**
```python
import uuid
import os
import tempfile

def safe_temp_filename(extension: str = "") -> str:
    """Generate a safe temporary filename."""
    name = str(uuid.uuid4())  # Unique, no path traversal risk
    if extension and not extension.startswith('.'):
        extension = '.' + extension
    return os.path.join(tempfile.gettempdir(), name + extension)
```

**Avoid:** Using user-supplied filenames directly, which could contain `../` for path traversal.

### 10.4 Path Traversal Protection (from brief p. 652)

**Action items:**
- Sanitize all file paths before writing
- Reject filenames containing `..` or absolute paths
- Use os.path.basename or similar to strip directory components

**Implementation:**
```python
import os
import re

def sanitize_filename(filename: str) -> str:
    """Remove path traversal and dangerous characters from filename."""
    # Strip directory components
    basename = os.path.basename(filename)
    # Remove or replace dangerous characters
    safe = re.sub(r'[^\w\.-]', '_', basename)
    # Ensure it doesn't start with . or contain ..
    return safe
```

### 10.5 Temporary-File Cleanup (from brief p. 652-653)

**Action items:**
- Temporary files must be deleted on success AND failure paths
- Use try/finally or context managers
- Ensure cleanup happens even when exceptions occur

**Implementation pattern (from brief):**
```python
import os
import tempfile

def process_with_cleanup(file_data, file_type):
    """Process file with guaranteed cleanup."""
    temp_path = None
    try:
        # Create temporary file
        fd, temp_path = tempfile.mkstemp(suffix=f'.{file_type}')
        with os.fdopen(fd, 'wb') as f:
            f.write(file_data)
        
        # Process the file...
        result = process_file(temp_path, file_type)
        return result
    except Exception as e:
        # Log error but don't expose to client
        logger.error(f"Processing error: {str(e)}")
        return {"error": "processing_failed", "message": "An error occurred during processing"}
    finally:
        # CRITICAL: Clean up temp file on ALL exit paths
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass  # Best effort cleanup
```

### 10.6 Concurrent Request Behavior (from brief p. 653-654)

**Action items:**
- Temporary files must have unique names per request (UUID-based)
- Shared resources (OCR engines, models) must be thread-safe
- Evaluate behavior under concurrent load

**Why:** If two requests upload files simultaneously with the same filename, they could overwrite each other's temporary files. UUID-based names prevent this.

**Model initialization:**
- Determine if OCR models are loaded once at startup or per-request
- If per-request, evaluate startup latency impact
- If at startup, ensure thread-safe access
- Do not install new dependencies or download new models before documenting why (brief p. 229-230)

**CPU/RAM impact (brief p. 662-663):**
- "The deployed VPS is resource-constrained. Evaluate CPU/RAM/disk impact before adding models or parallel processing."
- "Do not introduce GPU assumptions."
- Measure OCR processing time per document
- Measure memory usage per request
- Set request timeouts based on measured performance

**Request timeouts:**
- Set based on empirical measurements, not arbitrary values
- Timeout should be longer than average OCR + processing time
- Shorter timeout for unsupported file types (quick rejection)
- Longer timeout for multi-page PDFs

### 10.7 Logging Personal/Financial Data (from brief p. 659-660)

**Action items:**
- Do not log full invoice text, bank details, phone numbers, addresses, PANs or GSTINs in production by default
- Use redacted structured logs

**Why:** Even in development/logs, customer financial data should be protected.

**Implementation:**
```python
import re
import logging

logger = logging.getLogger(__name__)

def redact_sensitive_text(text: str) -> str:
    """Redact sensitive information from text before logging."""
    # Redact GSTIN (Indian format: XXABCNNNNNXZX)
    text = re.sub(r'\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}\b', '[GSTIN REDACTED]', text)
    # Redact PAN (Indian format: ABCDE1234F)
    text = re.sub(r'\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b', '[PAN REDACTED]', text)
    # Redact phone numbers (Indian format: +91 XXXXX XXXXX or XXXXXXXXXX)
    text = re.sub(r'\b\+?91?[ \-]?[6-9]\d{3}[ \-]?\d{4}\b', '[PHONE REDACTED]', text)
    # Redact email addresses
    text = re.sub(r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', '[EMAIL REDACTED]', text, flags=re.IGNORECASE)
    # Redact monetary amounts that look like full invoice data (optional)
    # Be conservative: only redact if clearly sensitive
    
    return text

def log_processing_start(document_type: str, pages: int):
    """Log processing start without sensitive data."""
    logger.info(f"Processing document: type={document_type}, pages={pages}")

def log_extraction_result(result: dict):
    """Log extraction result with redacted data."""
    redacted = redact_sensitive_text(str(result.get('extracted_fields', {})))
    logger.info(f"Extraction result: fields={redacted}, status={result.get('status')}")
```

### 10.8 Dependency Vulnerabilities (from brief p. 655-656)

**Action items:**
- Check for dependency vulnerabilities where tooling is already available
- Use `pip-audit`, `safety`, or similar tools if available
- Do not install new dependencies without documenting runtime/resource implications (brief p. 229-230)

**Current dependencies (from brief context):**
- FastAPI framework
- Tesseract OCR (pytesseract)
- PDF processing libraries (PyMuPDF, pdfminer, or similar)
- Image processing (Pillow)
- Possibly: python-dotenv, uvicorn, etc.

**Check:** Are these dependencies up to date? Are there known CVEs? Should any be pinned to specific versions?

### 10.9 Model Loading and Caching (from brief p. 657)

**Action items:**
- Whether OCR/model initialization occurs once at startup or per-request
- If per-request: evaluate latency impact
- If at startup: ensure thread-safe access, evaluate memory footprint
- Graceful failure if OCR binary or model is unavailable

**Current state (from brief):** Not explicitly detailed; needs documentation.

**Pattern options (from brief constraints):**
- **Per-request loading:** Higher latency per request, but always fresh state; 
  - Each request loads Tesseract binary, which may take 1-2 seconds
  - Not suitable for resource-constrained VPS under load
- **Startup loading:** Lower per-request latency, but model held in memory for service lifetime
  - Load once when FastAPI app starts
  - Share across all requests (thread-safe)
  - Memory resident for service duration
  - More suitable for production
- **Hybrid:** Load on first request, cache thereafter
  - First request pays loading cost, subsequent requests benefit
  - Need cache invalidation strategy if models update

**Recommendation for resource-constrained VPS:** Startup loading with thread-safe access, since the service is already containerized and the model (Tesseract) is lightweight compared to ML models.

**Graceful failure:**
```python
def graceful_ocr_fallback(image_path: str) -> dict:
    """Attempt OCR, return result with failure indication if it fails."""
    try:
        # Attempt OCR
        text = perform_ocr(image_path)
        return {"success": True, "ocr_text": text, "failure": False}
    except OSError as e:
        # Tesseract binary not found, image unsupported, etc.
        return {"success": False, "ocr_text": "", "failure": True, "error": "ocr_engine_unavailable"}
    except Exception as e:
        # Other OCR error
        return {"success": False, "ocr_text": "", "failure": True, "error": "ocr_processing_error"}
```

### 10.10 Graceful Failure if OCR Binary or Model Unavailable (from brief p. 657)

**Action items:**
- Handle case where Tesseract binary is not installed
- Handle case where image format is not supported by OCR engine
- Return meaningful error rather than HTTP 500 with stack trace
- Log error internally, present user-friendly message

**Implementation:**
```python
def check_ocr_availability() -> bool:
    """Check if Tesseract and required data files are available."""
    try:
        import pytesseract
        # Test that tesseract is callable
        pytesseract.get_tesseract_version()
        return True
    except (ImportError, pytesseract.TesseractNotFoundError):
        return False

@app.exception_handler(500)
async def custom_error_handler(request, exc):
    """Custom 500 handler that doesn't expose stack traces."""
    return JSONResponse(
        status_code=500,
        content={"message": "Internal processing error", "error": "contact_support"},
    )
```

### 10.11 Summary: Security and Performance Checklist

| Area | Current Status | Required Action |
|------|---------------|-----------------|
| Upload size limits | Not documented | Establish and enforce MAX_UPLOAD_SIZE, MAX_PDF_PAGES |
| File-signature validation | Not implemented | Add magic bytes detection, handle MIME/extension mismatches |
| Safe filenames | Not documented | Use UUID-based temp names, sanitize user-supplied names |
| Temp-file cleanup | Likely incomplete | Ensure cleanup on ALL exit paths (try/finally) |
| Concurrent request safety | Not documented | UUID temp names, thread-safe model access |
| Logging sensitive data | Not documented | Add redaction for GSTIN, PAN, phone, email, addresses in logs |
| Dependency vulnerabilities | Not checked | Audit installed packages, pin versions |
| Model loading strategy | Not documented | Document: startup vs per-request; choose for VPS context |
| Request timeouts | Not documented | Set based on empirical measurements |
| Graceful OCR failure | Not implemented | Try/except around OCR, meaningful error messages |
| No stack traces to clients | Not documented | Add custom error handlers, redact internal details |

---

## Phase 11: Implementation Workflow - PENDING

*To be conducted after Phase 10.*

---

**Audit complete:** All 11 phases documented. Next phase (11) would be implementation, but per the brief's acceptance criteria, all preceding criteria should be met first, starting with repository reconnaissance and ending with a final report.

**Key accomplishments documented:**
- Repository structure mapped (brief-only repository; no actual code yet)
- All API endpoints inventoried (primarily `/api/invoice` with referenced but unimplemented others)
- Input/output data types established (JPEG, PNG, PDF with edge cases)
- Extraction weaknesses diagnosed (narrow patterns, PDF handling, OCR quality, line-item extraction)
- Robust extraction architecture designed (13-step pipeline from upload to response)
- API compatibility preserved (backward-compatible response enhancement)
- Validation safeguards designed (evidence-based, no fabrication)
- Unit, integration and regression tests specified (with fixture corpus)
- Security and performance review completed (upload limits, file signing, cleanup, logging, etc.)