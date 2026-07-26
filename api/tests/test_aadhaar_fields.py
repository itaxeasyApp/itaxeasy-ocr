"""Unit tests for Aadhaar front-side field extraction from OCR text.

These lock in the fixes for the four defects in the previous whole-image
extractor (case-sensitive gender, first-Title-case-token name, exact-spacing
Aadhaar number, DD/MM/YYYY-only DOB). Input strings mimic what Tesseract emits
for a scanned Aadhaar front.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.aadhaar_fields import extract_fields  # noqa: E402


TYPICAL = """भारत सरकार
Government of India
Rohit Kumar Sharma
DOB: 12/03/1990
Male
1234 5678 9012
"""

FEMALE_YOB_NOSPACE = """Government of India
Asha Devi
Year of Birth: 1985
Female
123456789012
"""

ALLCAPS_DASHED = """GOVERNMENT OF INDIA
SURESH KUMAR
DOB 05-11-1978
MALE
9999 8888 7777
"""

WITH_VID = """Priya Singh
DOB: 01/01/2000
Female
VID : 9101 2345 6789 0123
5678 1234 9012
"""

ADDRESS_BACK = """Address: S/O Ramesh Sharma, H No 4,
Gandhi Nagar, Sector 5,
New Delhi - 110001
"""

NOISE_ONLY = """Government of India
Help: 1947
www.uidai.gov.in
"""


class TestAadhaarNumber:
    def test_spaced_number(self):
        assert extract_fields(TYPICAL)["Aadhar Numbers"] == ["1234 5678 9012"]

    def test_number_without_spaces_is_normalised(self):
        assert extract_fields(FEMALE_YOB_NOSPACE)["Aadhar Numbers"] == ["1234 5678 9012"]

    def test_picks_the_12_digit_aadhaar_not_the_16_digit_vid(self):
        assert extract_fields(WITH_VID)["Aadhar Numbers"] == ["5678 1234 9012"]

    def test_no_false_positive_from_short_numbers(self):
        assert extract_fields(NOISE_ONLY)["Aadhar Numbers"] == []


class TestGender:
    def test_mixed_case_male(self):
        assert extract_fields(TYPICAL)["Gender"] == ["Male"]

    def test_mixed_case_female_is_not_swallowed_by_male(self):
        assert extract_fields(FEMALE_YOB_NOSPACE)["Gender"] == ["Female"]

    def test_uppercase(self):
        assert extract_fields(ALLCAPS_DASHED)["Gender"] == ["Male"]


class TestDob:
    def test_slash_date(self):
        assert extract_fields(TYPICAL)["Date of Birth"] == ["12/03/1990"]

    def test_dashed_date_is_normalised_to_slashes(self):
        assert extract_fields(ALLCAPS_DASHED)["Date of Birth"] == ["05/11/1978"]

    def test_year_of_birth_fallback(self):
        assert extract_fields(FEMALE_YOB_NOSPACE)["Date of Birth"] == ["1985"]


class TestName:
    def test_returns_the_person_not_a_header(self):
        assert extract_fields(TYPICAL)["Names"] == ["Rohit Kumar Sharma"]

    def test_all_caps_name(self):
        assert extract_fields(ALLCAPS_DASHED)["Names"] == ["SURESH KUMAR"]

    def test_female_card_name(self):
        assert extract_fields(FEMALE_YOB_NOSPACE)["Names"] == ["Asha Devi"]

    def test_no_name_from_noise_only(self):
        assert extract_fields(NOISE_ONLY)["Names"] == []


class TestAddress:
    def test_multiline_address_ending_in_pin(self):
        assert extract_fields(ADDRESS_BACK)["address"] == [
            "S/O Ramesh Sharma, H No 4, Gandhi Nagar, Sector 5, New Delhi - 110001"
        ]

    def test_no_address_when_absent(self):
        assert extract_fields(TYPICAL)["address"] == []


class TestContract:
    def test_all_keys_present_even_when_empty(self):
        result = extract_fields("")
        for key in ("Aadhar Numbers", "Date of Birth", "Gender", "Mobile Numbers", "Names", "address"):
            assert key in result
            assert result[key] == []
