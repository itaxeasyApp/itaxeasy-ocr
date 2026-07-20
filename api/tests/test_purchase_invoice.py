"""Unit tests for the coordinate-based table extractor.

Words are synthesised with explicit coordinates, so these tests need neither
Tesseract nor sample PDFs and are fully deterministic.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.purchase_invoice import (  # noqa: E402
    Word,
    assign_to_columns,
    build_column_bands,
    extract_line_items,
    find_header_row,
    group_rows,
    parse_number,
)

ROW_H = 12.0


def make_row(y, cells):
    """Build a row of Words. `cells` is a list of (text, x0) pairs; width follows text length."""
    words = []
    for text, x0 in cells:
        for token in text.split():
            width = max(len(token) * 6.0, 6.0)
            words.append(Word(token, x0, y, x0 + width, y + ROW_H))
            x0 += width + 6.0
    return words


def flatten(*rows):
    return [word for row in rows for word in row]


# Column x-positions reused across tests, mimicking a typical invoice layout.
X_DESC, X_HSN, X_QTY, X_RATE, X_AMOUNT = 50.0, 300.0, 400.0, 480.0, 580.0


def header_row(y=100.0):
    return make_row(
        y,
        [("Description", X_DESC), ("HSN", X_HSN), ("Qty", X_QTY),
         ("Rate", X_RATE), ("Amount", X_AMOUNT)],
    )


class TestParseNumber:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("240.00", 240.0),
            ("1,200.50", 1200.50),
            ("1,20,000.50", 120000.50),   # Indian grouping
            ("₹450", 450.0),
            ("Rs. 99", 99.0),
            ("24", 24.0),
            ("18%", 18.0),
            ("(150.00)", -150.0),          # parenthesised negative
            ("  75.25  ", 75.25),
        ],
    )
    def test_parses_invoice_numerics(self, raw, expected):
        assert parse_number(raw) == pytest.approx(expected)

    @pytest.mark.parametrize("raw", [None, "", "   ", "Parle-G", "-", "N/A", "1.2.3"])
    def test_returns_none_rather_than_guessing(self, raw):
        assert parse_number(raw) is None


class TestGroupRows:
    def test_groups_words_sharing_a_baseline(self):
        words = flatten(
            make_row(100.0, [("Parle-G", X_DESC), ("24", X_QTY)]),
            make_row(130.0, [("Britannia", X_DESC), ("6", X_QTY)]),
        )
        rows = group_rows(words)
        assert len(rows) == 2
        assert [w.text for w in rows[0]] == ["Parle-G", "24"]

    def test_tolerates_ocr_baseline_jitter(self):
        # Same visual row, y off by 3px — well inside tolerance for 12px-tall text.
        words = [
            Word("Parle-G", X_DESC, 100.0, X_DESC + 40, 112.0),
            Word("24", X_QTY, 103.0, X_QTY + 12, 115.0),
        ]
        assert len(group_rows(words)) == 1

    def test_orders_rows_top_to_bottom_and_words_left_to_right(self):
        words = flatten(
            make_row(200.0, [("Second", X_DESC)]),
            make_row(100.0, [("Zulu", X_RATE), ("Alpha", X_DESC)]),
        )
        rows = group_rows(words)
        assert [w.text for w in rows[0]] == ["Alpha", "Zulu"]
        assert rows[1][0].text == "Second"

    def test_ignores_blank_words(self):
        assert group_rows([Word("  ", 0, 0, 5, 10), Word("", 10, 0, 15, 10)]) == []


class TestFindHeaderRow:
    def test_finds_header_and_maps_columns(self):
        rows = group_rows(flatten(
            make_row(50.0, [("TAX INVOICE", X_DESC)]),
            header_row(),
            make_row(130.0, [("Parle-G", X_DESC), ("24", X_QTY)]),
        ))
        found = find_header_row(rows)
        assert found is not None
        _, matched = found
        assert set(matched) == {"description", "hsn_sac", "quantity", "rate", "amount"}

    def test_recognises_alternate_column_names(self):
        rows = group_rows(make_row(
            100.0,
            [("Particulars", X_DESC), ("Quantity", X_QTY), ("Price", X_RATE), ("Value", X_AMOUNT)],
        ))
        found = find_header_row(rows)
        assert found is not None
        assert {"description", "quantity", "rate", "amount"} <= set(found[1])

    def test_ignores_prose_containing_a_column_word(self):
        # "Total" alone must not be mistaken for a header.
        rows = group_rows(make_row(100.0, [("Total in words only", X_DESC)]))
        assert find_header_row(rows) is None

    def test_returns_none_when_no_table(self):
        rows = group_rows(flatten(
            make_row(50.0, [("TAX INVOICE", X_DESC)]),
            make_row(80.0, [("Thank you for your business", X_DESC)]),
        ))
        assert find_header_row(rows) is None


class TestColumnAssignment:
    def test_assigns_words_to_the_column_above_them(self):
        rows = group_rows(header_row())
        _, matched = find_header_row(rows)
        bands = build_column_bands(matched)

        data = group_rows(make_row(
            130.0,
            [("Parle-G Biscuit", X_DESC), ("1905", X_HSN), ("24", X_QTY),
             ("10.00", X_RATE), ("240.00", X_AMOUNT)],
        ))[0]
        cells = assign_to_columns(data, bands)

        assert cells["description"] == "Parle-G Biscuit"
        assert cells["hsn_sac"] == "1905"
        assert cells["quantity"] == "24"
        assert cells["rate"] == "10.00"
        assert cells["amount"] == "240.00"

    def test_outer_bands_are_unbounded(self):
        rows = group_rows(header_row())
        _, matched = find_header_row(rows)
        bands = build_column_bands(matched)
        assert bands["description"][0] == float("-inf")
        assert bands["amount"][1] == float("inf")


class TestExtractLineItems:
    def test_extracts_multiple_items(self):
        rows = group_rows(flatten(
            header_row(),
            make_row(130.0, [("Parle-G Biscuit", X_DESC), ("1905", X_HSN),
                             ("24", X_QTY), ("10.00", X_RATE), ("240.00", X_AMOUNT)]),
            make_row(160.0, [("Britannia Marie", X_DESC), ("1905", X_HSN),
                             ("6", X_QTY), ("45.00", X_RATE), ("270.00", X_AMOUNT)]),
        ))
        lines, found = extract_line_items(rows)

        assert found is True
        assert len(lines) == 2
        assert lines[0]["item_name"] == "Parle-G Biscuit"
        assert lines[0]["quantity"] == 24
        assert lines[0]["rate"] == 10.0
        assert lines[0]["amount"] == 240.0
        assert lines[1]["item_name"] == "Britannia Marie"
        assert lines[1]["quantity"] == 6

    def test_stops_at_total_row(self):
        rows = group_rows(flatten(
            header_row(),
            make_row(130.0, [("Parle-G", X_DESC), ("24", X_QTY),
                             ("10.00", X_RATE), ("240.00", X_AMOUNT)]),
            make_row(160.0, [("Sub Total", X_DESC), ("240.00", X_AMOUNT)]),
            make_row(190.0, [("Freight", X_DESC), ("50.00", X_AMOUNT)]),
        ))
        lines, _ = extract_line_items(rows)
        assert [line["item_name"] for line in lines] == ["Parle-G"]

    def test_stops_at_grand_total(self):
        rows = group_rows(flatten(
            header_row(),
            make_row(130.0, [("Item A", X_DESC), ("1", X_QTY), ("5.00", X_AMOUNT)]),
            make_row(160.0, [("Grand Total", X_DESC), ("5.00", X_AMOUNT)]),
            make_row(190.0, [("Item B", X_DESC), ("2", X_QTY), ("9.00", X_AMOUNT)]),
        ))
        lines, _ = extract_line_items(rows)
        assert len(lines) == 1

    def test_merges_wrapped_item_name(self):
        rows = group_rows(flatten(
            header_row(),
            make_row(130.0, [("Parle-G Biscuit", X_DESC), ("24", X_QTY),
                             ("10.00", X_RATE), ("240.00", X_AMOUNT)]),
            make_row(150.0, [("100g Family Pack", X_DESC)]),   # continuation, no numerics
            make_row(180.0, [("Britannia", X_DESC), ("6", X_QTY), ("270.00", X_AMOUNT)]),
        ))
        lines, _ = extract_line_items(rows)

        assert len(lines) == 2
        assert lines[0]["item_name"] == "Parle-G Biscuit 100g Family Pack"
        assert lines[1]["item_name"] == "Britannia"

    def test_skips_rows_with_no_description(self):
        rows = group_rows(flatten(
            header_row(),
            make_row(130.0, [("Item A", X_DESC), ("1", X_QTY), ("5.00", X_AMOUNT)]),
            make_row(160.0, [("99.00", X_AMOUNT)]),   # stray numeric, no item
        ))
        lines, _ = extract_line_items(rows)
        assert len(lines) == 1

    def test_reports_table_not_found_rather_than_empty(self):
        rows = group_rows(flatten(
            make_row(50.0, [("TAX INVOICE", X_DESC)]),
            make_row(80.0, [("Thank you", X_DESC)]),
        ))
        lines, found = extract_line_items(rows)
        assert lines == []
        assert found is False

    def test_missing_columns_become_none_not_zero(self):
        """A blank field must stay blank so the user notices, not default to 0."""
        rows = group_rows(flatten(
            make_row(100.0, [("Description", X_DESC), ("Qty", X_QTY), ("Amount", X_AMOUNT)]),
            make_row(130.0, [("Consulting", X_DESC), ("2", X_QTY), ("5000.00", X_AMOUNT)]),
        ))
        lines, _ = extract_line_items(rows)
        assert lines[0]["rate"] is None
        assert lines[0]["discount"] is None
        assert lines[0]["hsn_sac"] is None

    def test_handles_indian_number_grouping_in_amounts(self):
        rows = group_rows(flatten(
            header_row(),
            make_row(130.0, [("Machinery", X_DESC), ("1", X_QTY),
                             ("1,20,000.50", X_RATE), ("1,20,000.50", X_AMOUNT)]),
        ))
        lines, _ = extract_line_items(rows)
        assert lines[0]["amount"] == pytest.approx(120000.50)
