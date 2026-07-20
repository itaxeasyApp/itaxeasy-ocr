"""Unit tests for header-field, totals, and payment extraction."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.invoice_fields import (  # noqa: E402
    extract_gstins,
    extract_header_fields,
    extract_payment,
    extract_supplier_name,
    normalise_gstin,
    extract_totals,
    state_code_from_gstin,
)

SELLER_GSTIN = "09AABCU9603R1ZM"
BUYER_GSTIN = "27AAPFU0939F1ZV"


class TestGstinSplit:
    def test_separates_seller_from_buyer_using_bill_to_anchor(self):
        text = f"""
        SHARMA TRADERS
        GSTIN: {SELLER_GSTIN}
        Bill To:
        AKSHAT ENTERPRISES
        GSTIN: {BUYER_GSTIN}
        """
        result = extract_gstins(text)
        assert result["seller"] == SELLER_GSTIN
        assert result["buyer"] == BUYER_GSTIN

    @pytest.mark.parametrize("anchor", ["Bill To", "Buyer", "Consignee", "Ship To", "Customer"])
    def test_recognises_common_buyer_anchors(self, anchor):
        text = f"SELLER\nGSTIN {SELLER_GSTIN}\n{anchor}:\nGSTIN {BUYER_GSTIN}"
        assert extract_gstins(text)["buyer"] == BUYER_GSTIN

    def test_falls_back_to_document_order_without_an_anchor(self):
        text = f"GSTIN {SELLER_GSTIN}\nsome text\nGSTIN {BUYER_GSTIN}"
        result = extract_gstins(text)
        assert result["seller"] == SELLER_GSTIN
        assert result["buyer"] == BUYER_GSTIN

    def test_single_gstin_leaves_buyer_none(self):
        result = extract_gstins(f"GSTIN {SELLER_GSTIN}")
        assert result["seller"] == SELLER_GSTIN
        assert result["buyer"] is None

    def test_no_gstin_returns_none_not_empty_string(self):
        result = extract_gstins("no tax id here")
        assert result == {"seller": None, "buyer": None}

    def test_repairs_ocr_letter_o_for_zero_in_state_code(self):
        """Tesseract reads '09AABCU...' as 'O9AABCU...' on scanned invoices."""
        result = extract_gstins("GSTIN: O9AABCU9603R1ZM")
        assert result["seller"] == SELLER_GSTIN

    @pytest.mark.parametrize(
        "scanned",
        [
            "O9AABCU9603R1ZM",   # O -> 0 in state code
            "09AABCU96O3R1ZM",   # O -> 0 inside the PAN digits
            "09AABCU9603R12M",   # 2 -> Z in the fixed Z position
            "o9aabcu9603r1zm",   # lowercase throughout
        ],
    )
    def test_normalises_common_ocr_confusions(self, scanned):
        assert normalise_gstin(scanned) == SELLER_GSTIN

    def test_rejects_non_gstin_15_char_tokens(self):
        """A 15-char run that can't be repaired into a GSTIN must not become one."""
        assert normalise_gstin("ABCDEFGHIJKLMNO") is None
        assert normalise_gstin("123456789012345") is None
        assert normalise_gstin("SHORT") is None

    def test_random_15_char_words_do_not_become_gstins(self):
        assert extract_gstins("CONFIDENTIALDOC and ABCDEFGHIJKLMNO") == {
            "seller": None,
            "buyer": None,
        }

    def test_state_code_is_first_two_digits(self):
        assert state_code_from_gstin(SELLER_GSTIN) == "09"
        assert state_code_from_gstin(BUYER_GSTIN) == "27"
        assert state_code_from_gstin(None) is None


class TestPaymentMode:
    """A wrong 'cash' fabricates a settlement voucher, so these guard hard."""

    @pytest.mark.parametrize(
        "text",
        [
            "Payment Terms: Cash",
            "Terms: Due on receipt",
            "Payment Terms: Net 30 days",
            "Credit Period: 45 days",
            "Mode of payment: Cash on delivery",
        ],
    )
    def test_intent_language_never_marks_settled(self, text):
        result = extract_payment(text)
        assert result["is_settled"] is False
        assert result["mode"] == "credit"

    @pytest.mark.parametrize(
        "text",
        [
            "PAID IN FULL",
            "Payment Received - thank you",
            "Cash Received",
            "Amount Received: 5000",
        ],
    )
    def test_explicit_settlement_marks_settled(self, text):
        assert extract_payment(text)["is_settled"] is True

    def test_transaction_reference_implies_bank_settlement(self):
        result = extract_payment("Paid via UPI Ref: 442310982211")
        assert result["is_settled"] is True
        assert result["mode"] == "bank"

    def test_cash_received_is_cash_mode(self):
        result = extract_payment("Cash Received in full")
        assert result == {"mode": "cash", "is_settled": True}

    def test_ambiguous_paid_with_terms_present_stays_credit(self):
        # "Paid" appears, but so do payment terms — don't invent a settlement.
        result = extract_payment("Payment Terms: Net 30 days. To be paid by cheque.")
        assert result["is_settled"] is False
        assert result["mode"] == "credit"

    def test_empty_text_defaults_to_credit(self):
        assert extract_payment("") == {"mode": "credit", "is_settled": False}


class TestTotals:
    def test_extracts_gst_split_and_grand_total(self):
        text = """
        Sub Total        1,000.00
        CGST 9%             90.00
        SGST 9%             90.00
        Freight             50.00
        Grand Total      1,230.00
        """
        totals = extract_totals(text)
        assert totals["subtotal"] == 1000.00
        assert totals["cgst"] == 90.00
        assert totals["sgst"] == 90.00
        assert totals["other_charges"] == 50.00
        assert totals["grand_total"] == 1230.00
        assert totals["igst"] is None

    def test_igst_for_interstate(self):
        totals = extract_totals("Taxable Value 1,000.00\nIGST 18% 180.00\nGrand Total 1,180.00")
        assert totals["igst"] == 180.00
        assert totals["cgst"] is None

    def test_handles_indian_lakh_grouping(self):
        totals = extract_totals("Grand Total  1,20,000.50")
        assert totals["grand_total"] == pytest.approx(120000.50)

    def test_missing_totals_are_none_not_zero(self):
        totals = extract_totals("Some invoice with no totals block")
        assert all(value is None for value in totals.values())


class TestSupplierName:
    def test_takes_the_prominent_top_line(self):
        lines = ["TAX INVOICE", "SHARMA TRADERS PVT LTD", f"GSTIN: {SELLER_GSTIN}"]
        assert extract_supplier_name(lines, SELLER_GSTIN) == "SHARMA TRADERS PVT LTD"

    def test_skips_document_titles_and_labels(self):
        lines = ["ORIGINAL FOR RECIPIENT", "Tax Invoice", "KUMAR ENTERPRISES"]
        assert extract_supplier_name(lines, None) == "KUMAR ENTERPRISES"

    def test_skips_lines_that_are_only_identifiers(self):
        lines = [f"GSTIN {SELLER_GSTIN}", "info@sharma.co.in", "12345678", "SHARMA TRADERS"]
        assert extract_supplier_name(lines, SELLER_GSTIN) == "SHARMA TRADERS"

    def test_returns_none_when_nothing_plausible(self):
        assert extract_supplier_name(["TAX INVOICE", "GSTIN"], None) is None


class TestHeaderFields:
    def test_extracts_a_realistic_invoice_header(self):
        text = f"""TAX INVOICE
SHARMA TRADERS PVT LTD
GSTIN: {SELLER_GSTIN}
E-Mail: sales@sharmatraders.in
Mobile: 9876543210
Invoice No: INV-2291
Invoice Date: 12/07/2026
Due Date: 11/08/2026
Bill To:
AKSHAT ENTERPRISES
GSTIN: {BUYER_GSTIN}
Grand Total 1,230.00
Payment Terms: Net 30 days
"""
        result = extract_header_fields(text)

        assert result["supplier"]["name"] == "SHARMA TRADERS PVT LTD"
        assert result["supplier"]["gstin"] == SELLER_GSTIN
        assert result["supplier"]["state_code"] == "09"
        assert result["supplier"]["email"] == "sales@sharmatraders.in"
        assert result["supplier"]["phone"] == "9876543210"
        assert result["buyer_gstin"] == BUYER_GSTIN
        assert result["invoice"]["number"] == "INV-2291"
        assert result["invoice"]["date"] == "2026-07-12"
        assert result["invoice"]["due_date"] == "2026-08-11"
        assert result["totals"]["grand_total"] == 1230.00
        # Terms only — must not be marked settled.
        assert result["payment"] == {"mode": "credit", "is_settled": False}

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Invoice Date: 12/07/2026", "2026-07-12"),
            ("Invoice Date: 12-07-2026", "2026-07-12"),
            ("Invoice Date: 12.07.2026", "2026-07-12"),
            ("Invoice Date: 12-Jul-2026", "2026-07-12"),
            ("Dated: 5/1/26", "2026-01-05"),
        ],
    )
    def test_parses_common_indian_date_formats(self, raw, expected):
        assert extract_header_fields(raw)["invoice"]["date"] == expected

    def test_rejects_implausible_dates_rather_than_guessing(self):
        assert extract_header_fields("Invoice Date: 45/99/2026")["invoice"]["date"] is None

    def test_missing_fields_are_none(self):
        result = extract_header_fields("Just some text with nothing useful")
        assert result["invoice"]["number"] is None
        assert result["invoice"]["date"] is None
        assert result["supplier"]["gstin"] is None
