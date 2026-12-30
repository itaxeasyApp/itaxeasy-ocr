# OCR Repository Audit and Reliability Improvement Instructions

## Mission

Perform a repository-wide analysis of this OCR service, understand its
actual architecture and contracts, and then make the necessary,
evidence-based changes to prevent extraction failures like the invoice
cases described below.

The goal is **reliable document understanding and structured
extraction**, not merely making one sample image pass.

Do not start by editing code. First map the repository, identify all
workflows and data contracts, establish a baseline with tests, and
explain the proposed changes. Then implement the changes in small,
verifiable steps.

------------------------------------------------------------------------

## 1. Problem context and observed failures

The service is deployed at `https://ocr.itaxeasy.com`. Its FastAPI
application is containerized and exposed through Nginx. The deployed
`/api/invoice` endpoint accepts a multipart upload with a field named
`file`.

Two visually readable invoice images were tested through Swagger:

### Case A --- ordinary design-services invoice

The document contains fields such as:

-   `INVOICE` and an invoice ID
-   `Invoice To` and `Invoice From`
-   Buyer and seller names, addresses, phone numbers and email
-   A line-item table with description, price, quantity and total
-   Subtotal, tax, discount and grand total
-   Payment method and contact information

The endpoint returned HTTP 200 with:

``` json
{
  "message": "No relevant data found in the file."
}
```

### Case B --- GST Bill of Supply

The document contains:

-   Heading `BILL OF SUPPLY`
-   Seller: `DD ENTERPRISES`
-   Seller GSTIN shown as `GST Tin No 07APAFD8245H1Z9`
-   Buyer: `AB Electrical Works`
-   Buyer GSTIN shown as `GST Tin No-07BBUPS5252K1Z8`
-   Invoice number shown as `DD-BOS-04`
-   Date: `20-Oct-17`
-   Line items: `LED LIGHTS` and `Bulbs`
-   HSN codes, quantities, units, rates and amounts
-   Total: `40000.00`
-   Discount and taxable value

The endpoint again returned HTTP 200 with:

``` json
{
  "message": "No relevant data found in the file."
}
```

The images are evidence of failure modes, not a complete specification.
Do not hard-code these two layouts or assume every invoice has the same
fields.

### Initial repository finding

The current `process_invoice_file(file_path, file_type)` implementation
in `api/app/utils/helpers.py` appears to:

1.  Run Tesseract OCR on an image or PDF page.
2.  Search the OCR text using a global `patterns` dictionary.
3.  Return data only if one or more regex patterns match.
4.  Otherwise return `"No relevant data found in the file."`

The current patterns are narrowly tied to labels and layouts such as:

-   `IRN:`
-   `Ack No.:`
-   `Ack Date:`
-   `Invoice No.`
-   `e-Way Bill No.`
-   `MOBILE NO.`
-   `GSTIN/UIN`
-   `State Name:`
-   `E-Mail:`
-   `COLONY`

The implementation also uses different handling for PDFs and images:
PDFs are rasterized at 300 DPI and split into three horizontal sections,
while images are OCR'd as a whole. These choices must be assessed rather
than assumed correct.

The code comments and nearby repository content may mention other
endpoints or parsing approaches. Read and verify the implementation
before relying on comments.

------------------------------------------------------------------------

## 2. Non-negotiable working rules

1.  **Audit first, edit second.** Do not modify files until the
    repository structure, relevant workflows, inputs, outputs and
    dependencies are understood.
2.  **Do not guess.** Trace each endpoint from FastAPI route to upload
    handling, file validation, OCR, parsing, serialization and cleanup.
3.  **Preserve compatibility.** Do not casually rename endpoints, change
    multipart field names, remove response keys, change established data
    types, or break existing callers.
4.  **Do not damage unrelated features.** Treat all non-invoice
    endpoints and shared utilities as potentially production-critical.
5.  **No broad rewrites without evidence.** Prefer small, isolated
    changes with tests.
6.  **No silent data fabrication.** Never infer a GSTIN, invoice number,
    date, amount, tax rate, quantity or party identity that is not
    supported by document evidence.
7.  **Keep raw evidence traceable.** Where feasible, retain OCR text,
    page/region information and confidence/provenance for extracted
    values in internal results or optional metadata.
8.  **Handle uncertainty honestly.** Missing, unreadable and ambiguous
    values must remain missing or be marked uncertain; do not fill them
    with plausible-looking values.
9.  **Test real document diversity.** A successful response is not
    enough. Validate extracted values against known expected results.
10. **Avoid infrastructure changes unless necessary.** The service is
    already deployed behind Nginx with Docker Compose. Do not alter host
    networking, Nginx, TLS, ports, Docker installation or other
    applications as part of parser work unless a demonstrated issue
    requires it.
11. **Do not expose secrets.** Never print, commit or include API keys,
    passwords, tokens, private environment variables or uploaded
    customer documents in logs or reports.
12. **Keep changes reviewable.** Before changing a file, understand its
    callers and imports. After changes, show a concise summary of each
    modified file and why.

------------------------------------------------------------------------

## 3. Phase 1 --- Repository reconnaissance

Produce a repository map before making changes.

### 3.1 Inventory

Inspect:

-   Root directory and nested directories
-   Python package structure
-   FastAPI entry point and router registration
-   All route modules and endpoint declarations
-   Utility/helper modules
-   OCR engines and document-processing libraries
-   ML model files, model-loading code and model configuration
-   Requirements/lock files and Python version
-   Dockerfile and Docker Compose configuration
-   Environment variable usage and configuration defaults
-   Tests, fixtures, sample documents and documentation
-   Upload directories, generated files, temporary files and cleanup
    logic
-   Logging and exception-handling conventions

Useful initial commands include:

``` bash
pwd
find . -maxdepth 3 -type f | sort
find . -maxdepth 3 -type d | sort
grep -R -n "FastAPI\\|APIRouter\\|@app\\|@router" api
grep -R -n "UploadFile\\|File(" api
grep -R -n "pytesseract\\|tesseract\\|easyocr\\|ocr" api
grep -R -n "process_invoice_file\\|patterns" api
```

Adapt commands to the repository. Exclude virtual environments, caches,
build artifacts, large model binaries and uploaded customer files from
broad listings.

### 3.2 Architecture map

Document the actual request lifecycle:

``` text
HTTP request
  -> FastAPI route
  -> multipart upload validation
  -> temporary/persistent file handling
  -> file type and format detection
  -> image/PDF preprocessing
  -> OCR or native text extraction
  -> document classification (if present)
  -> field and line-item extraction
  -> normalization and validation
  -> response serialization
  -> temporary-file cleanup
```

For every stage, identify the exact file, function, inputs, outputs,
exceptions and side effects. If the actual architecture differs from
this diagram, update the diagram to match reality.

### 3.3 Dependency and model audit

Determine:

-   Which OCR engines are actually invoked by each endpoint.
-   Which models are loaded, when they are loaded, and how failures are
    handled.
-   Whether the service uses CPU or GPU paths.
-   Whether OCR/model initialization occurs once at startup or per
    request.
-   Whether PDF processing extracts its embedded text layer or
    rasterizes every page.
-   Whether image preprocessing includes orientation correction,
    deskewing, denoising, thresholding, resizing or contrast
    enhancement.
-   Whether the application depends on external network calls.
-   Whether any endpoint imports shared functions with side effects.

Do not install new dependencies or download new models before
documenting why they are needed and their runtime/resource implications.

------------------------------------------------------------------------

## 4. Phase 2 --- Endpoint and workflow audit

Build an endpoint inventory covering **every** route, not just
`/api/invoice`.

For each endpoint record:

  Property              What to establish
  --------------------- ------------------------------------------------------------
  Method and path       Exact HTTP method and URL
  Purpose               Intended document/workflow
  Upload contract       Multipart field names and accepted inputs
  File types            Extensions, MIME types and actual content validation
  Size/page limits      Existing limits and safe required limits
  Required fields       Fields that must be present
  Optional fields       Fields that may be absent
  Processing pipeline   Exact functions called, in order
  Output schema         Exact response keys and value types
  Failure behavior      HTTP status and error body
  Side effects          Files written, database/API calls, model usage
  Cleanup               Whether temporary files are deleted on success and failure
  Callers               Frontend/backend or other known consumers

Inspect route declarations and their callers. Do not infer the API
contract from Swagger's generated schema alone; inspect implementation
and client usage.

Pay special attention to:

-   `/api/invoice`
-   `/api/billshield-invoice`
-   `/api/purchase-invoice`
-   Any GST, PAN, Aadhaar, driving-licence, Form 16, bank-statement or
    tax-document endpoints
-   Shared upload, OCR, parsing and cleanup helpers

Determine whether endpoints overlap in purpose and whether one calls
another. Do not merge them simply because their names sound similar.

------------------------------------------------------------------------

## 5. Phase 3 --- Data types, input contracts and expected outputs

Create a data dictionary for all document-processing workflows,
beginning with invoices.

### 5.1 Input data types

Verify handling of:

-   JPEG/JPG
-   PNG
-   PDF
-   Any other explicitly supported formats

For each type, establish whether validation is based on extension,
declared MIME type, file signature/content, or a combination. Identify
mismatches such as a PNG uploaded with a JPEG MIME type.

Document:

-   Upload field name (`file` is currently used by `/api/invoice`)
-   Maximum upload size
-   Maximum PDF page count
-   Supported image dimensions and color modes
-   Empty, corrupt, encrypted and password-protected files
-   Multi-page PDFs
-   Rotated, skewed, low-resolution and photographed documents
-   Files with an embedded PDF text layer
-   Files with no embedded text layer

Use safe limits to prevent memory exhaustion, decompression bombs and
excessively expensive OCR jobs.

### 5.2 Invoice data dictionary

Inspect current consumers and existing response schemas before defining
or changing a public schema. At minimum, assess support for the
following concepts:

**Document metadata** - Document type: invoice, tax invoice, bill of
supply, receipt, credit note, debit note, pro forma invoice or unknown -
Invoice number - Invoice date - Due date - Currency - Purchase
order/reference number - IRN - Acknowledgement number/date - E-way bill
number

**Seller/supplier** - Name - Address - GSTIN - PAN, where explicitly
present - State and state code - Email - Phone

**Buyer/recipient** - Name - Billing address - Shipping/consignee
address - GSTIN - State and state code - Email - Phone

**Line items** - Description - HSN/SAC code - Quantity - Unit -
Rate/unit price - Discount - Taxable amount - CGST rate and amount -
SGST rate and amount - IGST rate and amount - Cess rate and amount -
Line total

**Totals and payment** - Subtotal - Total discount - Taxable value - Tax
totals - Round-off - Grand total - Amount in words - Amount paid -
Balance due - Payment terms/method - Bank/payment details, if present

These are candidate fields, not mandatory fields for every document. A
bill of supply, retail invoice, service invoice and international
invoice may contain different subsets. Do not reject a valid document
merely because it lacks GST fields or a particular identifier.

### 5.3 Data types and normalization

Define and enforce consistent internal types:

-   Identifiers such as invoice numbers, GSTINs, HSN/SAC codes and phone
    numbers should generally remain strings. Do not cast them to
    integers or lose leading zeros.
-   Dates should be parsed to a documented canonical format only when
    unambiguous. Preserve original text where useful.
-   Monetary values should use decimal-safe representations (for
    example, `Decimal`) internally rather than binary floating-point
    arithmetic.
-   Quantities and rates should use suitable decimal-safe numeric
    representations.
-   Currency should be explicit where known; do not assume every
    document uses INR.
-   Missing values should be represented consistently (`null`, omitted
    field, or another established contract) and must not be converted to
    `"None"`, `0` or an invented default.
-   Preserve raw OCR text for debugging where safe and appropriate.
-   Keep page number, bounding box and confidence/provenance internally
    if the OCR engine provides them.

Document the distinction between: 1. Raw OCR text. 2. Extracted
candidate values. 3. Normalized values. 4. Validated values. 5. Values
returned to API consumers.

Do not conflate these stages.

------------------------------------------------------------------------

## 6. Phase 4 --- Establish a reproducible baseline

Before implementation:

1.  Run the existing automated test suite.
2.  Record the current test results and any pre-existing failures.
3.  Run static checks already configured in the repository.
4.  Exercise each relevant endpoint using safe fixtures.
5.  Record representative current responses, including failure cases.
6.  Confirm whether existing behavior is relied upon by callers.

Create or organize a test corpus with expected extraction results. Use
synthetic or appropriately anonymized documents. Do not commit real
customer invoices or personal data.

Include the two observed failure categories:

-   A general service/design invoice with `Invoice To`, `Invoice From`,
    line items, subtotal, tax, discount and total.
-   A GST Bill of Supply with `GST Tin No`, `Bill to`,
    `Place of Supply`, `HSN CODE`, `QTY`, `RATE`, `Amount` and a total.

Also include existing formats the current parser was designed to
recognize, so improvements do not regress them.

For each fixture, record: - File type and page count - Document
category - Ground-truth fields - Ground-truth line items - Expected
absent fields - Any intentionally ambiguous or unreadable values

------------------------------------------------------------------------

## 7. Phase 5 --- Diagnose extraction weaknesses

Evaluate the full pipeline, not only regex patterns.

### 7.1 File handling

Check: - Whether the actual file content is read correctly. - Whether
MIME detection is reliable. - Whether file pointers are reset after
reading. - Whether temporary paths are unique and safe. - Whether image
modes such as grayscale, palette, RGBA and CMYK are supported. - Whether
corrupt files produce clear errors. - Whether cleanup happens on every
exit path.

### 7.2 PDF extraction

Prefer native embedded-text extraction when a PDF contains a valid text
layer. Use OCR as a fallback for scanned/image-only pages. Assess page
ordering and mixed PDFs containing both text and scanned pages.

Do not rasterize a text-based PDF unnecessarily if doing so reduces
accuracy or increases processing cost.

### 7.3 OCR quality

Evaluate: - Orientation detection - Deskewing - Resolution/DPI -
Contrast and thresholding - Denoising - Table/grid lines - Multi-column
and multi-section layouts - Small fonts - Numeric punctuation and
currency symbols - Header/footer separation - Multi-page documents

Use preprocessing selectively and compare results against the original
image. Avoid destructive preprocessing that removes decimal points,
minus signs, table separators or characters.

### 7.4 Extraction logic

Audit the current regex dictionary and every use of it.

Identify: - Patterns tied to exact labels or punctuation - Case
sensitivity - Whitespace/newline assumptions - Anchors that only work at
the beginning of a line - Patterns that accidentally match the wrong
party or field - Duplicate concepts represented by inconsistent keys -
GSTIN extraction that cannot distinguish seller from buyer - Numeric
patterns that truncate or misread decimals - Patterns that assume a
fixed order of fields - Patterns that assume a fixed invoice layout -
Patterns that require optional fields to be present - Line-item
extraction limitations

A document should not be considered irrelevant solely because one
particular identifier (for example, IRN or GSTIN) is absent.

### 7.5 Table and line-item extraction

Determine whether the current approach can reliably extract row/column
relationships. Plain full-page OCR plus independent regex searches is
not sufficient evidence that a line item has been parsed correctly.

Evaluate the most suitable approach for the repository's existing
dependencies and constraints. Possible strategies include: - OCR with
word-level coordinates and layout reconstruction - PDF text extraction
with positional information - Table/region detection - Document-layout
models already present in the repository - Carefully bounded heuristics
for known document families

Do not add a large ML model merely to solve a small parsing issue.
Compare accuracy, CPU/RAM use, startup cost, latency, maintenance burden
and deployment size before selecting an approach.

------------------------------------------------------------------------

## 8. Phase 6 --- Design a robust extraction architecture

After the audit, propose an architecture that separates concerns. Adapt
this conceptual structure to the existing codebase rather than forcing a
wholesale redesign:

``` text
Upload validation
    |
    v
File identification and safe loading
    |
    v
Document text acquisition
    |-- PDF native text extraction
    |-- Image/PDF OCR fallback
    |
    v
Layout/region analysis (when useful)
    |
    v
Document classification (best-effort)
    |
    v
Field candidate extraction
    |-- Existing GST/Tally patterns
    |-- General invoice patterns
    |-- Bill of Supply patterns
    |-- Other verified strategies
    |
    v
Normalization and validation
    |
    v
Confidence/provenance assessment
    |
    v
Stable API response
```

### Design requirements

1.  Keep OCR acquisition separate from field parsing.
2.  Keep document classification best-effort; classification failure
    must not automatically discard usable text.
3.  Support multiple extraction strategies without making one exact
    template mandatory.
4.  Reuse existing working parsers where appropriate.
5.  Add new strategies in isolated modules if that fits the existing
    package structure.
6.  Normalize equivalent labels, for example:
    -   `GSTIN`, `GSTIN/UIN`, `GST Tin No`, `GST No`
    -   `Invoice No`, `Invoice Number`, `Bill No`
    -   `Dated`, `Date`, `Invoice Date`
    -   `Qty`, `Quantity`
    -   `Rate`, `Unit Price`
    -   `Amount`, `Line Total`
    -   `Grand Total`, `Net Payable`, `Total`
7.  Label normalization must not erase context. For example, seller
    GSTIN and buyer GSTIN must remain distinct when the document
    identifies them separately.
8.  Support documents with optional or absent fields.
9.  Do not treat a random number as an invoice number or total just
    because it matches a numeric regex.
10. Avoid false positives caused by matching the same GSTIN for both
    seller and buyer.
11. Do not add a field to the output unless there is sufficient evidence
    for it.
12. Preserve the existing public response contract unless a deliberate,
    documented, backward-compatible change is approved.

------------------------------------------------------------------------

## 9. Phase 7 --- API compatibility and response design

Inspect actual frontend/backend callers before changing response
formats.

The current no-match response is:

``` json
{
  "message": "No relevant data found in the file."
}
```

Determine whether callers depend on this exact shape or message.

A better internal result should distinguish: - Successfully extracted
document data - Valid document but partial extraction - Text detected
but no supported fields recognized - Unsupported file type -
Corrupt/unreadable file - OCR engine/model failure - Ambiguous values
requiring review

Do not automatically turn every no-match case into HTTP 500. Use
meaningful HTTP statuses for invalid uploads and processing failures,
while preserving established behavior where callers depend on it.

If adding response fields, make the change backward-compatible where
possible. Do not rename or remove existing keys without verifying and
updating all callers. Document the response schema and examples.

Do not return raw stack traces, filesystem paths, internal exception
details or secrets to clients.

------------------------------------------------------------------------

## 10. Phase 8 --- Validation and accounting safeguards

Invoice extraction is financially sensitive. A plausible but incorrect
number can be more harmful than an explicitly missing value.

Implement validation only where the evidence supports it.

Examples: - GSTIN format validation (format validity does not prove
party ownership). - Date parsing with ambiguity handling. - Decimal
parsing that preserves decimal separators and signs. - Currency-symbol
recognition. - Arithmetic consistency checks between line totals,
taxable value, taxes, discounts and grand total. - Quantity × rate
comparisons where the document's calculation rules are clear. -
Distinguish inclusive and exclusive tax when explicitly indicated. - Do
not force totals to balance by modifying extracted values. - Do not
silently swap seller and buyer. - Do not assume tax rates or tax
treatment from the user's country alone.

Validation should report inconsistencies, not manufacture corrections.

Where confidence scores are available, define how they are interpreted.
Do not invent numerical confidence scores if the underlying engine does
not provide a meaningful basis.

------------------------------------------------------------------------

## 11. Phase 9 --- Testing requirements

Add tests at multiple levels.

### 11.1 Unit tests

Cover: - Label normalization - GSTIN and invoice-number extraction -
Date parsing - Monetary and decimal parsing - Currency parsing -
Seller/buyer separation - Line-item parsing - Total extraction - Missing
optional fields - Duplicate labels - OCR noise and punctuation
variation - Multiple candidate values - Ambiguous values - Empty OCR
text

### 11.2 Integration tests

Exercise: - `/api/invoice` with JPEG - `/api/invoice` with PNG -
`/api/invoice` with text-based PDF - `/api/invoice` with scanned PDF -
Multi-page PDF - Invalid MIME/extension combinations - Empty/corrupt
files - Oversized files - Unsupported formats - A document with no
invoice content

Verify both status codes and response bodies.

### 11.3 Regression tests

At minimum: - General service/design invoice from Case A - GST Bill of
Supply from Case B - Existing GST/Tally-style invoice format - Existing
BillShield and purchase-invoice workflows - Other endpoints that use
shared OCR or helper functions

Do not change the behavior of other endpoints merely to make invoice
tests pass.

### 11.4 Quality metrics

For the fixture corpus, measure: - Field-level precision and recall -
Exact-match accuracy for identifiers - Numeric accuracy for amounts -
Date accuracy - Line-item row accuracy - Seller/buyer attribution
accuracy - False-positive rate - Partial-extraction rate

Report the limitations of the test corpus. Do not claim production-grade
accuracy from two samples.

------------------------------------------------------------------------

## 12. Phase 10 --- Security, performance and operational review

Check: - Upload size and page-count limits - File-signature validation -
Safe generated filenames - Path traversal protection - Temporary-file
cleanup - Concurrent request behavior - Memory use during image/PDF
conversion - CPU-bound OCR behavior - Request timeouts - Logging of
personal or financial data - Dependency vulnerabilities where tooling is
already available - Model loading and caching - Graceful failure if an
OCR binary or model is unavailable

Avoid logging full invoice text, bank details, phone numbers, addresses,
PANs or GSTINs in production by default. Use redacted structured logs.

The deployed VPS is resource-constrained. Evaluate CPU/RAM/disk impact
before adding models or parallel processing. Do not introduce GPU
assumptions.

------------------------------------------------------------------------

## 13. Phase 11 --- Implementation workflow

After completing the audit and baseline:

1.  Present a concise audit report:
    -   Repository map
    -   Endpoint/workflow map
    -   Input/output contracts
    -   Root causes found
    -   Existing behavior that must be preserved
    -   Proposed changes
    -   Tests to be added
2.  Identify the smallest safe implementation plan.
3.  Implement one logical change at a time.
4.  Add or update tests alongside each change.
5.  Run focused tests after each change.
6.  Run the full test suite and configured checks at the end.
7.  Review the final diff for accidental unrelated edits.
8.  Verify that all public API contracts remain compatible or document
    approved changes.
9.  Provide deployment instructions separately. Do not deploy
    automatically unless explicitly authorized.
10. If deployment is authorized, use the existing Docker Compose
    workflow and verify health checks and endpoint behavior after
    deployment.

If a required decision cannot be made from repository evidence, ask the
project owner one specific question rather than guessing.

------------------------------------------------------------------------

## 14. Acceptance criteria

The task is complete only when all applicable criteria are met:

-   [ ] Repository structure and architecture are documented.
-   [ ] Every API endpoint and its upload/response contract has been
    inventoried.
-   [ ] Shared workflows and dependencies are understood.
-   [ ] Current behavior and test baseline are recorded.
-   [ ] The root cause of the observed invoice failures is demonstrated
    from code and tests.
-   [ ] General invoices can be processed without requiring
    GST/Tally-specific labels.
-   [ ] GST Bills of Supply can be processed when the document contains
    usable evidence.
-   [ ] Existing GST/Tally-style invoice extraction still works.
-   [ ] Seller and buyer fields are not confused.
-   [ ] Line items and totals are extracted only when sufficiently
    supported.
-   [ ] Missing/uncertain fields are not fabricated.
-   [ ] JPEG, PNG, text PDFs and scanned PDFs are handled according to
    documented support.
-   [ ] Invalid and unreadable uploads produce meaningful errors.
-   [ ] Existing unrelated endpoints pass regression tests.
-   [ ] API compatibility is preserved or changes are explicitly
    documented.
-   [ ] No unrelated infrastructure or application configuration was
    modified.
-   [ ] Final tests, known limitations and deployment steps are
    reported.

------------------------------------------------------------------------

## 15. Final report format

At the end, provide:

### A. Repository findings

-   Structure and key modules
-   Endpoint inventory
-   Processing workflows
-   Input/output data types

### B. Root causes

For each issue, include: - Symptom - Exact source file/function - Why it
happens - Reproduction test

### C. Changes made

For every changed file: - What changed - Why it changed - Compatibility
impact

### D. Test results

-   Tests run
-   Pass/fail counts
-   Fixture-level extraction results
-   Regressions or unresolved failures

### E. Remaining limitations

Be explicit about layouts or document types that are still unsupported
or uncertain.

### F. Deployment instructions

List the exact build/restart/verification commands, but do not execute
deployment unless authorized.

------------------------------------------------------------------------

## Important final instruction

Do not optimize for returning a non-empty JSON response. Optimize for
**correct, traceable extraction**.

A response containing a few verified fields and clearly missing optional
fields is better than a complete-looking response containing guessed
values. A document that cannot be read should be reported as unreadable
or requiring review---not as a successful extraction.

Begin with repository reconnaissance and deliver the audit findings
before making code changes.
