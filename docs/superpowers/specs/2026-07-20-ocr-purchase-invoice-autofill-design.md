# OCR Purchase-Invoice Autofill — Design

**Date:** 2026-07-20
**Status:** Approved, implementing
**Scope:** Purchase invoices only. Sales invoices are explicitly out of scope.

## Goal

A user creating a **purchase invoice** uploads the supplier's invoice (PDF or photo).
The OCR service extracts header fields, line items, and totals. The app opens the
existing Create Purchase Invoice form pre-filled and fully editable. The user
reviews, corrects anything wrong, and taps Create.

This must never apply to sales invoices, credit notes, or debit notes.

## Non-goals

- Perfect extraction. The user reviews and edits before saving, so the bar is
  "better than typing from scratch", not "correct".
- Any LLM or third-party document-AI service. Extraction is rules-based and runs
  entirely on our own server. No invoice data leaves it, and there is no
  per-invoice cost.
- Changing the existing `/api/invoice` endpoint (other callers may depend on it).

## Why rules, not an LLM

The design was evaluated against an LLM-based extractor and rules won on the
decisive constraint: **the human-in-the-loop review step means accuracy is not
critical.** A rules extractor that fills 7 of 10 fields and leaves 3 blank is a
win, because blank is the status quo. Rules additionally keep accounting data on
our own infrastructure (consistent with the local-first BillShield decision) and
cost nothing per invoice.

If rules plateau below usefulness, revisit with real failure cases in hand.

## Architecture

New endpoint `POST /api/purchase-invoice` in the OCR service (`OCR-` repo,
deployed at `ocr.itaxeasy.com`). The existing `/api/invoice` is left untouched.

```
upload  →  words+coordinates  →  rows  →  columns  →  typed JSON  →  app draft  →  form
```

### Why coordinates are the unlock

`process_invoice_file` today calls `pytesseract.image_to_string()`, which discards
all position information and returns one flat string. A table cannot be recovered
from that. `pytesseract.image_to_data()` returns every word with x/y/width/height.
Once words carry coordinates, rows and columns are recoverable geometrically.

This technique is already proven in this repo: `_f16_extract_parties_impl`
(`api/app/utils/helpers.py:387`) uses `image_to_data` coordinates for Form 16's
two-column identity block.

### Word sources

Both produce the same `Word{text, x0, y0, x1, y1}` shape, so one algorithm serves
both input types:

| Input | Source | Notes |
|---|---|---|
| Digital PDF (text layer) | `pdfplumber.extract_words()` | Exact coordinates, zero OCR error. The high-accuracy path. |
| Scanned PDF / photo | `pdf2image` + `pytesseract.image_to_data()` | Coordinates carry OCR noise. |

Per page: try the text layer first; if a page yields no words, fall back to OCR
for that page. This handles mixed documents without branching at the API level.

### Table algorithm

1. **Group rows** — cluster words by y-centre within a tolerance derived from
   median word height.
2. **Find the header row** — the row matching the most column keywords:
   - description: `description|item|particulars|goods|product`
   - hsn: `hsn|sac|hsn/sac`
   - quantity: `qty|quantity`
   - rate: `rate|price|unit price|mrp`
   - discount: `disc|discount`
   - tax: `gst|tax|igst|cgst|rate%`
   - amount: `amount|value|total`
   Require ≥2 matched columns including at least one of amount/rate to accept a
   row as the header (guards against false positives).
3. **Derive column bands** from matched header words' x-ranges; midpoints between
   adjacent headers become the boundaries.
4. **Assign words to columns** by x-overlap with each band.
5. **Terminate** at the first row matching `total|sub ?total|grand total|taxable
   value|amount in words|terms|declaration`, or at the last row.
6. **Parse** — numerics (Indian formatting: `1,20,000.50`) from qty/rate/discount/
   amount; free text from description.
7. **Merge wrapped descriptions** — a row with a description but no numerics is
   appended to the previous row's description.

### Header fields and totals

Regex-based, but repaired and broadened beyond the single Tally layout the
existing patterns assume. Known defects being fixed:

- `Seller Name` has no capture group and uses `^` without `re.MULTILINE` — it can
  never return a value, and would raise `IndexError` on `.group(1)` if it matched.
- `Seller gstin` and `Consignee GSTIN` use the identical pattern, so both always
  return the first GSTIN on the page. Buyer GSTIN is currently unreachable.
  Fixed by taking GSTINs in document order and by proximity to seller/buyer
  section anchors.
- No invoice **date** pattern exists at all (only IRP `Ack Date`). Added.

## Response schema

Every field nullable. Absent means "not found", never a guess.

```json
{
  "supplier": { "name", "gstin", "address", "phone", "email", "state_code" },
  "invoice":  { "number", "date", "due_date" },
  "lines": [ { "item_name", "hsn_sac", "quantity", "rate",
               "discount", "tax_percent", "amount" } ],
  "totals":   { "subtotal", "cgst", "sgst", "igst",
                "other_charges", "grand_total" },
  "payment":  { "mode", "is_settled" },
  "notes": null,
  "meta": { "source": "pdf_text|ocr", "pages", "table_found": true }
}
```

### Payment mode is deliberately conservative

`payment.is_settled` is true **only** on explicit evidence of a completed payment
("Paid", "Cash Received", a UPI/NEFT/cheque reference). It is false on
"Payment Terms", "Due on receipt", or anything describing intent.

Rationale: in `engine.createInvoice`, a `payMode` of `cash`/`bank` posts a second
settlement `PMT` voucher, sets `amountPaid`, and marks the invoice Paid. A wrong
`credit` costs the user one tap; a wrong `cash` fabricates a payment in the
ledger. The error is asymmetric, so the extractor biases to `credit`.

## App-side changes (`itaxeasy-app`)

`InvoiceOCRScreen` currently uploads to `/api/invoice` and dumps the raw response
into MMKV, where nothing consumes it. Rewire to:

```
upload → extract → map → setDraftVoucher("purchase", draft)
       → router.navigate('/accounting/create-purchase')
```

This follows the codebase's existing prefill idiom. `DealVoucherCreateScreen`
already seeds every field it needs from the draft, so the form itself needs
almost no change.

### Mapper (the only substantial new app logic)

- **Supplier** — match by GSTIN first, then normalised name, against
  `listParties()` filtered to `type === "supplier"`. No match → leave unselected;
  `InlinePartySelector` already offers "Create New Party".
- **Items** — inventory OFF: OCR name goes into the free-text Item Name field.
  Inventory ON: match against `listItems()` by normalised name; **no match →
  leave the line's item blank** for the user to pick. Never auto-create.
- **Pay mode** — `credit` unless `is_settled`.
- Quantity, rate, discount, tax %, other charges, notes map through directly.

### Type change

`DraftVoucher` (`src/store/accountingSessionStore.ts`) gains three optional
fields: `invoiceNumber`, `payMode`, `paymentLedgerId`. Nothing else changes.

### Data-loss guard (bug fix)

With inventory ON, `isPostableLine` silently drops any line without an `itemId`,
so a 5-line invoice can save as a 3-line invoice with no warning. `handleCreate`
gains a check that blocks and reports: "2 of 5 lines have no item selected — they
won't be saved."

This is pre-existing and independent of OCR, but OCR makes it likely rather than
rare, so it ships with this work.

## Error handling

- Unreadable file, no table found, or extraction failure → clear message on the
  OCR screen; user proceeds with manual entry. **Never navigate to a
  half-populated form on a failed extraction.**
- `table_found: false` with valid header fields is a success: navigate with header
  fields filled and no lines.
- No value is ever invented to fill a schema slot.

## Security

Shipping with this work, since the new endpoint accepts business documents:

- **Filename sanitisation** — `save_file` (`helpers.py:87`) writes using the
  client-supplied `file.filename` with no sanitisation, and `./uploads` is
  bind-mounted from the host (`docker-compose.yml:8`). This is a path-traversal
  hole (`../`). Fixed by generating a server-side name.
- **API key** on the new endpoint. The service currently has no authentication of
  any kind on any endpoint.
- Uploaded file deleted immediately after extraction, success or failure.

## Testing

- **Unit tests on the table algorithm** using synthetic word lists with
  coordinates — no OCR, no fixtures, fully deterministic. Covers: header
  detection, column assignment, terminator rows, wrapped descriptions, Indian
  number formats, missing columns, no-table-found.
- **Mapper unit tests** (app side): supplier matched/unmatched, item
  matched/unmatched, inventory on/off, settled/unsettled, missing fields.
- **Fixture tests** against real supplier invoices. **Blocked on sample
  invoices** — the column keyword list and terminator patterns must be tuned
  against formats users actually receive, not imagined ones.

## Open item

5–10 real purchase invoices needed from Akshat to finalise the column keyword
list and terminator patterns, and to establish a baseline extraction rate.
Implementation proceeds with a reasonable default list until then.
