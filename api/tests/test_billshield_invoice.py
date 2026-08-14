"""
Tests for the BillShield invoice parser.

The fixtures below are the *exact* text layer pdfplumber extracts from PDFs produced by
`PdfInvoiceGenerator.generateAndSharePdf` in the bill-shill repo — captured from real
generated files, not hand-written. Four groups of fields share a baseline in that layout
(voucher-no with date, the party label with its value, the column headers, and the amounts
row), so the extractor merges each group onto one line with variable whitespace. These
fixtures preserve that, because a parser written against an idealised one-field-per-line
layout passes its tests and fails on real output.

Regenerate with `GenerateSampleInvoiceTest` in the app repo after any invoice-layout change.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.billshield_invoice import (  # noqa: E402
    derive_gst_rate,
    looks_like_billshield,
    parse_billshield_text,
    reconciles,
)

INTRASTATE = """Test Traders
T
Proprietor: Anand Kumar
GSTIN: 07AABCU9603R1ZM | Mobile: 9876543210
TAX INVOICE
Voucher No: INV/2026-27/1001 Date: 12 Apr 2026
Customer Name: Anand Traders
Notes: Steel rod supply
Particulars / Description Taxable Value GST Amount Total Amount
Anand Traders (TAX INVOICE) ₹10,000.00 ₹1,800.00 ₹11,800.00
CGST Tax: ₹900.00 | SGST Tax: ₹900.00
Amount in Words: Rupees Eleven Thousand Eight Hundred Only
For Test Traders
Authorized Signatory / Seal"""

INTERSTATE = """Test Traders
T
Proprietor: Anand Kumar
GSTIN: 07AABCU9603R1ZM | Mobile: 9876543210
TAX INVOICE
Voucher No: INV/2026-27/1002 Date: 12 Apr 2026
Customer Name: Mehta Exports
Notes: Steel rod supply
Particulars / Description Taxable Value GST Amount Total Amount
Mehta Exports (TAX INVOICE) ₹50,000.00 ₹9,000.00 ₹59,000.00
IGST Tax: ₹9,000.00
Amount in Words: Rupees Fifty Nine Thousand Only
For Test Traders
Authorized Signatory / Seal"""

# The case the app's whole rounding remediation was written for: CGST takes the odd paisa,
# SGST is the residual, and the two differ by one paisa.
ODD_PAISE = """Test Traders
T
Proprietor: Anand Kumar
GSTIN: 07AABCU9603R1ZM | Mobile: 9876543210
TAX INVOICE
Voucher No: INV/2026-27/1003 Date: 12 Apr 2026
Customer Name: M/s Sharma & Co
Notes: Steel rod supply
Particulars / Description Taxable Value GST Amount Total Amount
M/s Sharma & Co (TAX INVOICE) ₹1,000.05 ₹180.01 ₹1,180.06
CGST Tax: ₹90.01 | SGST Tax: ₹90.00
Amount in Words: Rupees One Thousand One Hundred Eighty and Six Paise Only
For Test Traders
Authorized Signatory / Seal"""

ZERO_GST = """Test Traders
T
Proprietor: Anand Kumar
GSTIN: 07AABCU9603R1ZM | Mobile: 9876543210
TAX INVOICE
Voucher No: INV/2026-27/1004 Date: 12 Apr 2026
Customer Name: Exempt Buyer
Notes: Steel rod supply
Particulars / Description Taxable Value GST Amount Total Amount
Exempt Buyer (TAX INVOICE) ₹5,000.00 ₹0.00 ₹5,000.00
CGST Tax: ₹0.00 | SGST Tax: ₹0.00
Amount in Words: Rupees Five Thousand Only
For Test Traders
Authorized Signatory / Seal"""

# A Tally-shaped invoice, to prove detection does not claim documents it cannot parse.
TALLY = """SHARMA STEEL TRADERS Invoice No. GST/123/24-25
MOBILE NO. 9876543210
GSTIN/UIN : 09AABCU9603R1ZM
IRN : a1b2c3d4e5
Ack No. : 112410012345678
State Name : Uttar Pradesh, Code : 09"""


class TestDetection:
    def test_recognises_every_billshield_variant(self):
        for doc in (INTRASTATE, INTERSTATE, ODD_PAISE, ZERO_GST):
            assert looks_like_billshield(doc)

    def test_does_not_claim_a_tally_invoice(self):
        # Detection requires BOTH markers. A third-party bill must fall through to the
        # geometric parser rather than be parsed with the wrong layout assumptions.
        assert not looks_like_billshield(TALLY)

    def test_does_not_claim_empty_or_garbage(self):
        assert not looks_like_billshield("")
        assert not looks_like_billshield("Voucher No: X")  # marker 1 without marker 2


class TestIntrastate:
    def setup_method(self):
        self.r = parse_billshield_text(INTRASTATE)

    def test_party(self):
        assert self.r["party_name"] == "Anand Traders"

    def test_invoice_number_survives_its_slashes(self):
        assert self.r["invoice"]["number"] == "INV/2026-27/1001"

    def test_date(self):
        assert self.r["invoice"]["date"] == "2026-04-12"

    def test_amounts(self):
        t = self.r["totals"]
        assert t["taxable_value"] == 10000.00
        assert t["gst_amount"] == 1800.00
        assert t["grand_total"] == 11800.00

    def test_tax_heads(self):
        t = self.r["totals"]
        assert (t["cgst"], t["sgst"], t["igst"]) == (900.00, 900.00, None)

    def test_rate_is_derived_and_snapped(self):
        # The rate is printed nowhere on the invoice — only amounts.
        assert self.r["gst_rate"] == 18.0

    def test_not_interstate(self):
        assert self.r["is_interstate"] is False

    def test_voucher_type(self):
        assert self.r["voucher_type"] == "SALES"

    def test_seller_details(self):
        assert self.r["supplier"]["gstin"] == "07AABCU9603R1ZM"
        assert self.r["supplier"]["name"] == "Test Traders"

    def test_notes(self):
        assert self.r["notes"] == "Steel rod supply"

    def test_reconciles(self):
        assert reconciles(self.r)


class TestInterstate:
    def setup_method(self):
        self.r = parse_billshield_text(INTERSTATE)

    def test_igst_only(self):
        t = self.r["totals"]
        assert t["igst"] == 9000.00
        assert t["cgst"] is None and t["sgst"] is None

    def test_detected_as_interstate(self):
        # Charging the wrong head means the buyer cannot claim the credit, so this must
        # come from the document rather than be assumed.
        assert self.r["is_interstate"] is True

    def test_reconciles(self):
        assert reconciles(self.r)


class TestOddPaise:
    """The residual split — CGST carries the odd paisa, SGST is the remainder."""

    def setup_method(self):
        self.r = parse_billshield_text(ODD_PAISE)

    def test_amounts_to_the_paisa(self):
        t = self.r["totals"]
        assert t["taxable_value"] == 1000.05
        assert t["gst_amount"] == 180.01
        assert t["grand_total"] == 1180.06

    def test_heads_differ_by_one_paisa_and_still_sum(self):
        t = self.r["totals"]
        assert t["cgst"] == 90.01
        assert t["sgst"] == 90.00
        assert round(t["cgst"] + t["sgst"], 2) == t["gst_amount"]

    def test_rate_still_snaps(self):
        # 180.01 / 1000.05 = 18.0001% — within the 0.05 tolerance, so it snaps to 18.0.
        # It must, because the app rejects any rate not EXACTLY equal to a slab.
        assert self.r["gst_rate"] == 18.0

    def test_party_name_with_a_slash(self):
        assert self.r["party_name"] == "M/s Sharma & Co"

    def test_reconciles(self):
        assert reconciles(self.r)


class TestZeroGst:
    def setup_method(self):
        self.r = parse_billshield_text(ZERO_GST)

    def test_zero_rate_not_null(self):
        # 0% is a real slab (exempt/nil-rated), distinct from "could not determine".
        assert self.r["gst_rate"] == 0.0

    def test_totals(self):
        t = self.r["totals"]
        assert t["gst_amount"] == 0.0
        assert t["taxable_value"] == t["grand_total"] == 5000.00

    def test_reconciles(self):
        assert reconciles(self.r)


class TestRateDerivation:
    def test_every_slab_round_trips(self):
        for slab in (0.25, 3.0, 5.0, 12.0, 18.0, 28.0, 40.0):
            taxable = 10_000.0
            gst = round(taxable * slab / 100.0, 2)
            assert derive_gst_rate(taxable, gst) == slab

    def test_an_off_slab_rate_is_not_snapped(self):
        # A voucher whose figures imply 9.6% is NOT a 12% voucher. Reporting it as one
        # would put a rate on a GST return that contradicts the tax printed beside it.
        assert derive_gst_rate(10_000.0, 960.0) == 9.6

    def test_missing_inputs_give_none_not_zero(self):
        # None means "could not determine"; 0.0 means "exempt". Conflating them would
        # file a taxed supply as nil-rated.
        assert derive_gst_rate(None, 100.0) is None
        assert derive_gst_rate(0.0, 100.0) is None
        assert derive_gst_rate(100.0, None) is None


class TestReconciliation:
    def test_a_consistent_parse_reconciles(self):
        assert reconciles(parse_billshield_text(INTRASTATE))

    def test_a_partial_parse_does_not(self):
        assert not reconciles({"totals": {"taxable_value": 100.0, "gst_amount": None}})

    def test_mismatched_totals_are_caught(self):
        bad = {"totals": {"taxable_value": 100.0, "gst_amount": 18.0,
                          "grand_total": 999.0, "cgst": 9.0, "sgst": 9.0, "igst": None}}
        assert not reconciles(bad)

    def test_heads_not_summing_to_the_tax_is_caught(self):
        bad = {"totals": {"taxable_value": 100.0, "gst_amount": 18.0,
                          "grand_total": 118.0, "cgst": 9.0, "sgst": 5.0, "igst": None}}
        assert not reconciles(bad)


class TestRobustness:
    def test_a_missing_notes_line_does_not_break_anything(self):
        doc = "\n".join(l for l in INTRASTATE.splitlines() if not l.startswith("Notes:"))
        r = parse_billshield_text(doc)
        assert r["notes"] is None
        assert r["party_name"] == "Anand Traders"
        assert reconciles(r)

    def test_empty_input_returns_nulls_rather_than_raising(self):
        r = parse_billshield_text("")
        assert r["party_name"] is None
        assert r["invoice"]["number"] is None
        assert not reconciles(r)

    def test_purchase_voucher_label_is_read(self):
        doc = (INTRASTATE
               .replace("TAX INVOICE", "PURCHASE VOUCHER")
               .replace("Customer Name:", "Party / Vendor Name:"))
        r = parse_billshield_text(doc)
        assert r["party_name"] == "Anand Traders"
        assert r["voucher_type"] == "PURCHASE"

    def test_a_large_amount_with_lakh_grouping(self):
        doc = INTRASTATE.replace("₹10,000.00 ₹1,800.00 ₹11,800.00",
                                 "₹12,34,567.00 ₹2,22,222.06 ₹14,56,789.06")
        r = parse_billshield_text(doc)
        assert r["totals"]["taxable_value"] == 1234567.00
        assert r["totals"]["grand_total"] == 1456789.06
