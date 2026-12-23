"""Self-hosted Passport Bio-Page & Back-Page Extractor (100% CPU, RAM-only).

Combines:
  1. ICAO 9303 TD3 2-line MRZ parser with Modulo-10 check-digit verification
     and smart OCR-confusion auto-correction (O<->0, I/L<->1, S<->5, B<->8, Z<->2).
  2. Multi-pass image pipeline reusing the shared RapidOCR singleton (+0 MB extra RAM):
       - Pass 1: Upright full-page OCR (captures both MRZ + Visual Inspection Zone)
       - Pass 2: High-contrast zoomed bottom MRZ strip crop (if MRZ missing/unverified)
       - Pass 3: Auto-rotation (90 / 270 / 180 deg) for sideways WhatsApp photos
  3. Visual Inspection Zone (VIZ) parser for Date of Issue (not in MRZ!), Place of Birth,
     Place of Issue, and fallback bio fields if MRZ is cropped/damaged.
  4. Optional Back-Page parser (Father/Mother/Spouse name, Address, File No, Old Passport).

Privacy & Security:
  - Strictly in-memory processing; zero disk writes, zero DB persistence, zero PII logging.
  - Capabilities endpoint exposes only clean boolean readiness flags.
"""

from __future__ import annotations

import base64
import io
import itertools
import logging
import re
from datetime import date, timedelta
from typing import Any

from app.group_extractor import _get_rapid_ocr, _has_pkg

logger = logging.getLogger(__name__)

MAX_PASSPORT_FILES = 2
MAX_PASSPORT_FILE_BYTES = 5 * 1024 * 1024

# Comprehensive ICAO 3-letter -> ISO-2 country mapping (matches flight/IRCTC dropdowns)
ISO3_TO_ISO2: dict[str, str] = {
    "AFG": "AF", "ALB": "AL", "DZA": "DZ", "AND": "AD", "AGO": "AO",
    "ARG": "AR", "ARM": "AM", "AUS": "AU", "AUT": "AT", "AZE": "AZ",
    "BHS": "BS", "BHR": "BH", "BGD": "BD", "BRB": "BB", "BLR": "BY",
    "BEL": "BE", "BLZ": "BZ", "BEN": "BJ", "BTN": "BT", "BOL": "BO",
    "BIH": "BA", "BWA": "BW", "BRA": "BR", "BRN": "BN", "BGR": "BG",
    "BFA": "BF", "BDI": "BI", "KHM": "KH", "CMR": "CM", "CAN": "CA",
    "CPV": "CV", "CAF": "CF", "TCD": "TD", "CHL": "CL", "CHN": "CN",
    "COL": "CO", "COM": "KM", "COG": "CG", "COD": "CD", "CRI": "CR",
    "HRV": "HR", "CUB": "CU", "CYP": "CY", "CZE": "CZ", "DNK": "DK",
    "DJI": "DJ", "DMA": "DM", "DOM": "DO", "ECU": "EC", "EGY": "EG",
    "SLV": "SV", "GNQ": "GQ", "ERI": "ER", "EST": "EE", "SWZ": "SZ",
    "ETH": "ET", "FJI": "FJ", "FIN": "FI", "FRA": "FR", "GAB": "GA",
    "GMB": "GM", "GEO": "GE", "DEU": "DE", "D": "DE", "D<<": "DE",
    "GHA": "GH", "GRC": "GR", "GRD": "GD", "GTM": "GT", "GIN": "GN",
    "GNB": "GW", "GUY": "GY", "HTI": "HT", "HND": "HN", "HKG": "HK",
    "HUN": "HU", "ISL": "IS", "IND": "IN", "IDN": "ID", "IRN": "IR",
    "IRQ": "IQ", "IRL": "IE", "ISR": "IL", "ITA": "IT", "JAM": "JM",
    "JPN": "JP", "JOR": "JO", "KAZ": "KZ", "KEN": "KE", "KIR": "KI",
    "PRK": "KP", "KOR": "KR", "KWT": "KW", "KGZ": "KG", "LAO": "LA",
    "LVA": "LV", "LBN": "LB", "LSO": "LS", "LBR": "LR", "LBY": "LY",
    "LIE": "LI", "LTU": "LT", "LUX": "LU", "MAC": "MO", "MDG": "MG",
    "MWI": "MW", "MYS": "MY", "MDV": "MV", "MLI": "ML", "MLT": "MT",
    "MHL": "MH", "MRT": "MR", "MUS": "MU", "MEX": "MX", "FSM": "FM",
    "MDA": "MD", "MCO": "MC", "MNG": "MN", "MNE": "ME", "MAR": "MA",
    "MOZ": "MZ", "MMR": "MM", "NAM": "NA", "NRU": "NR", "NPL": "NP",
    "NLD": "NL", "NZL": "NZ", "NIC": "NI", "NER": "NE", "NGA": "NG",
    "MKD": "MK", "NOR": "NO", "OMN": "OM", "PAK": "PK", "PLW": "PW",
    "PSE": "PS", "PAN": "PA", "PNG": "PG", "PRY": "PY", "PER": "PE",
    "PHL": "PH", "POL": "PL", "PRT": "PT", "QAT": "QA", "ROU": "RO",
    "RUS": "RU", "RWA": "RW", "KNA": "KN", "LCA": "LC", "VCT": "VC",
    "WSM": "WS", "SMR": "SM", "STP": "ST", "SAU": "SA", "SEN": "SN",
    "SRB": "RS", "SYC": "SC", "SLE": "SL", "SGP": "SG", "SVK": "SK",
    "SVN": "SI", "SLB": "SB", "SOM": "SO", "ZAF": "ZA", "SSD": "SS",
    "ESP": "ES", "LKA": "LK", "SDN": "SD", "SUR": "SR", "SWE": "SE",
    "CHE": "CH", "SYR": "SY", "TWN": "TW", "TJK": "TJ", "TZA": "TZ",
    "THA": "TH", "TLS": "TL", "TGO": "TG", "TON": "TO", "TTO": "TT",
    "TUN": "TN", "TUR": "TR", "TKM": "TM", "TUV": "TV", "UGA": "UG",
    "UKR": "UA", "ARE": "AE", "GBR": "GB", "GBD": "GB", "GBN": "GB",
    "GBO": "GB", "GBP": "GB", "GBS": "GB", "USA": "US", "URY": "UY",
    "UZB": "UZ", "VUT": "VU", "VAT": "VA", "VEN": "VE", "VNM": "VN",
    "YEM": "YE", "ZMB": "ZM", "ZWE": "ZW", "UTO": "UT",
}

COUNTRY_NAME_TO_ISO2: dict[str, str] = {
    "INDIA": "IN", "INDIAN": "IN", "REPUBLIC OF INDIA": "IN",
    "UNITED STATES": "US", "USA": "US", "AMERICAN": "US",
    "UNITED KINGDOM": "GB", "BRITISH": "GB", "UK": "GB",
    "UNITED ARAB EMIRATES": "AE", "UAE": "AE", "EMIRATI": "AE",
    "CANADA": "CA", "CANADIAN": "CA",
    "AUSTRALIA": "AU", "AUSTRALIAN": "AU",
    "SINGAPORE": "SG", "SINGAPOREAN": "SG",
    "GERMANY": "DE", "GERMAN": "DE",
    "FRANCE": "FR", "FRENCH": "FR",
    "NEPAL": "NP", "NEPALESE": "NP",
    "BANGLADESH": "BD", "BANGLADESHI": "BD",
    "SRI LANKA": "LK", "SRI LANKAN": "LK",
    "SAUDI ARABIA": "SA", "QATAR": "QA", "OMAN": "OM", "KUWAIT": "KW",
    "BAHRAIN": "BH", "THAILAND": "TH", "MALAYSIA": "MY", "INDONESIA": "ID",
    "JAPAN": "JP", "CHINA": "CN", "SOUTH KOREA": "KR", "ITALY": "IT",
    "SPAIN": "ES", "NETHERLANDS": "NL", "SWITZERLAND": "CH", "NEW ZEALAND": "NZ",
    "PHILIPPINES": "PH", "VIETNAM": "VN", "MALDIVES": "MV", "MAURITIUS": "MU",
    "PAKISTAN": "PK", "RUSSIA": "RU", "TURKEY": "TR", "SOUTH AFRICA": "ZA",
}

_MONTH_MAP: dict[str, int] = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "SEPT": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# Common OCR confusions
_ALPHA_TO_DIGIT: dict[str, str] = {
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "L": "1", "|": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6", "C": "6",
    "T": "7",
    "B": "8",
}
_DIGIT_TO_ALPHA: dict[str, str] = {
    "0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B",
}
_ALNUM_SWAPS: dict[str, tuple[str, ...]] = {
    "O": ("0",), "0": ("O", "D"),
    "I": ("1",), "1": ("I", "L"), "L": ("1",),
    "S": ("5",), "5": ("S",),
    "B": ("8",), "8": ("B",),
    "Z": ("2",), "2": ("Z",),
    "G": ("6",), "6": ("G",),
    "D": ("0",), "Q": ("0",),
}


def get_passport_extractor_capabilities() -> dict[str, bool]:
    """Return strictly clean boolean readiness flags (zero package/config leakage)."""
    has_pillow = _has_pkg("PIL")
    has_pymupdf = _has_pkg("fitz")
    has_rapidocr = _has_pkg("rapidocr_onnxruntime")
    return {
        "ocrReady": has_pillow and has_rapidocr,
        "pdfReady": has_pillow and has_pymupdf and has_rapidocr,
    }


def _icao_char_value(ch: str) -> int:
    if "0" <= ch <= "9":
        return ord(ch) - ord("0")
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    return 0


def _icao_check_digit(field: str) -> str:
    weights = (7, 3, 1)
    total = 0
    for idx, ch in enumerate(field):
        total += _icao_char_value(ch) * weights[idx % 3]
    return str(total % 10)


def _to_digits(text: str) -> str:
    return "".join(_ALPHA_TO_DIGIT.get(ch, ch) for ch in text)


def _to_alpha(text: str) -> str:
    return "".join(_DIGIT_TO_ALPHA.get(ch, ch) for ch in text)


def _correct_with_check_digit(
    raw_field: str,
    raw_check: str,
    *,
    digits_only: bool = False,
    max_flips: int = 2,
) -> tuple[str, str, bool]:
    """Try to validate field against check digit; attempt small OCR-confusion fixes if needed."""
    field = _to_digits(raw_field) if digits_only else raw_field
    check = _to_digits(raw_check)
    if len(check) == 1 and check.isdigit() and _icao_check_digit(field) == check:
        return field, check, True

    # Candidate check digits (raw + OCR swaps)
    check_candidates = []
    if len(check) == 1 and check.isdigit():
        check_candidates.append(check)
    for alt in _ALNUM_SWAPS.get(raw_check, ()):
        if alt.isdigit() and alt not in check_candidates:
            check_candidates.append(alt)

    # First try keeping field as-is and only fixing check digit
    computed = _icao_check_digit(field)
    if computed in check_candidates:
        return field, computed, True

    # Next try 1..max_flips OCR-confusion substitutions inside field
    ambiguous_positions: list[tuple[int, list[str]]] = []
    for idx, ch in enumerate(raw_field):
        alts: list[str] = []
        if digits_only:
            d = _ALPHA_TO_DIGIT.get(ch, ch)
            if d != field[idx] and d.isdigit():
                alts.append(d)
            for sw in _ALNUM_SWAPS.get(ch, ()):
                if sw.isdigit() and sw != field[idx] and sw not in alts:
                    alts.append(sw)
            # Also handle 8<->3, 6<->8, 1<->7 common digit confusions
            extra_digit = {"8": ["3", "6"], "3": ["8"], "6": ["8", "0"], "0": ["6", "8"], "1": ["7"], "7": ["1"], "5": ["6"]}
            for sw in extra_digit.get(field[idx], []):
                if sw not in alts:
                    alts.append(sw)
        else:
            for sw in _ALNUM_SWAPS.get(ch, ()):
                if sw != field[idx] and sw not in alts:
                    alts.append(sw)
        if alts:
            ambiguous_positions.append((idx, alts))

    # Bound search space tightly (<5ms worst case)
    ambiguous_positions = ambiguous_positions[:8]
    for flips in range(1, max_flips + 1):
        for combo in itertools.combinations(ambiguous_positions, flips):
            idx_list = [c[0] for c in combo]
            alt_lists = [c[1] for c in combo]
            for repl in itertools.product(*alt_lists):
                chars = list(field)
                for pos, ch_new in zip(idx_list, repl):
                    chars[pos] = ch_new
                cand = "".join(chars)
                comp = _icao_check_digit(cand)
                if comp in check_candidates:
                    return cand, comp, True

    return field, check, False


def _parse_yymmdd(yymmdd: str, *, kind: str) -> str | None:
    """Convert MRZ YYMMDD into YYYY-MM-DD."""
    digits = _to_digits(yymmdd)
    if len(digits) != 6 or not digits.isdigit():
        return None
    yy = int(digits[0:2])
    mm = int(digits[2:4])
    dd = int(digits[4:6])
    if not (1 <= mm <= 12 and 1 <= dd <= 31):
        return None

    today = date.today()
    curr_yy = today.year % 100
    if kind == "dob":
        year = 2000 + yy if yy <= curr_yy else 1900 + yy
    else:
        # Passport expiry: usually within [-10, +25] years of today
        cand_2000 = 2000 + yy
        if cand_2000 - today.year > 35:
            year = 1900 + yy
        else:
            year = cand_2000
    try:
        dt = date(year, mm, dd)
        return dt.isoformat()
    except ValueError:
        return None


def _compute_age(iso_dob: str | None) -> int | None:
    if not iso_dob:
        return None
    try:
        dob = date.fromisoformat(iso_dob)
        today = date.today()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        return max(0, age)
    except ValueError:
        return None


def _clean_mrz_line(raw: str) -> str:
    """Normalize an OCR line into valid MRZ characters [A-Z0-9<]."""
    s = raw.upper().strip()
    # Replace common OCR substitutes for '<'
    s = s.replace("«", "<<").replace("»", ">>").replace(" ", "")
    s = re.sub(r"[^A-Z0-9<]", "<", s)
    return s


def _score_mrz_line1(line: str) -> int:
    if len(line) < 30:
        return 0
    score = 0
    if line.startswith("P<") or (line[0] == "P" and len(line) >= 36):
        score += 40
    if "<<" in line[4:]:
        score += 35
    if 40 <= len(line) <= 48:
        score += 20
    if line.count("<") >= 4:
        score += 15
    return score


def _score_mrz_line2(line: str) -> int:
    if len(line) < 30:
        return 0
    score = 0
    digits = sum(ch.isdigit() for ch in line)
    if digits >= 12:
        score += 35
    if 40 <= len(line) <= 48:
        score += 25
    if re.search(r"[0-9O]{6}[0-9O][MFX<][0-9O]{6}[0-9O]", line):
        score += 45
    if line.count("<") >= 2:
        score += 10
    return score


def _pad_or_trim_mrz(line: str, target_len: int = 44) -> str:
    if len(line) > target_len:
        # Prefer trimming trailing filler noise if excess is small
        return line[:target_len]
    return line.ljust(target_len, "<")


def _extract_mrz_pair(lines: list[str]) -> tuple[str, str] | None:
    """Locate the best TD3 MRZ (Line 1, Line 2) pair from OCR lines."""
    cleaned = [_clean_mrz_line(ln) for ln in lines if ln and len(ln.strip()) >= 12]
    # Also try joining adjacent short fragments that OCR occasionally splits horizontally
    merged: list[str] = list(cleaned)
    for i in range(len(cleaned) - 1):
        comb = cleaned[i] + cleaned[i + 1]
        if 36 <= len(comb) <= 50:
            merged.append(comb)

    best_l1: tuple[int, str] = (0, "")
    best_l2: tuple[int, str] = (0, "")

    for cand in merged:
        s1 = _score_mrz_line1(cand)
        if s1 > best_l1[0]:
            best_l1 = (s1, cand)
        s2 = _score_mrz_line2(cand)
        if s2 > best_l2[0] and cand != best_l1[1]:
            best_l2 = (s2, cand)

    # Second pass for best_l2 in case best_l1 shifted
    if best_l2[0] < 45:
        for cand in merged:
            if cand == best_l1[1]:
                continue
            s2 = _score_mrz_line2(cand)
            if s2 > best_l2[0]:
                best_l2 = (s2, cand)

    if best_l1[0] >= 45 and best_l2[0] >= 45:
        return best_l1[1], best_l2[1]
    if best_l2[0] >= 65:
        return best_l1[1] if best_l1[0] >= 30 else "", best_l2[1]
    return None


def _parse_mrz(line1_raw: str, line2_raw: str) -> dict[str, Any]:
    """Parse TD3 MRZ lines with check-digit verification & smart OCR correction."""
    l1 = _pad_or_trim_mrz(line1_raw, 44) if line1_raw else ""
    l2 = _pad_or_trim_mrz(line2_raw, 44) if line2_raw else ""

    # --- Line 1: P<CCCSURNAME<<GIVEN<NAMES<<<... ---
    doc_type = "P"
    issuing_iso3 = ""
    surname = ""
    given_name = ""

    if l1:
        doc_type = l1[0] if l1[0] in ("P", "V", "I", "A", "C") else "P"
        raw_country = _to_alpha(l1[2:5]).replace("<", "")
        if len(raw_country) == 3 and raw_country in ISO3_TO_ISO2:
            issuing_iso3 = raw_country
        elif l1[2:5].startswith("D<"):
            issuing_iso3 = "DEU"
        elif raw_country:
            issuing_iso3 = raw_country

        name_section = l1[5:]
        if "<<" in name_section:
            parts = name_section.split("<<", 1)
            raw_sur = parts[0]
            raw_giv = parts[1]
        else:
            raw_sur = name_section
            raw_giv = ""

        def _clean_mrz_name(seg: str) -> str:
            # Strip trailing runs of filler '<' or OCR misreads of '<' ('K', 'C', 'E' at end)
            seg = re.sub(r"<+$", "", seg)
            tokens = [t for t in seg.split("<") if t]
            cleaned_tokens: list[str] = []
            for tok in tokens:
                t = _to_alpha(tok)
                t = re.sub(r"[^A-Z]", "", t)
                # Drop trailing OCR noise like "KKKKK" or "CCC" from '<<<<<'
                if len(t) >= 3 and len(set(t)) == 1 and t[0] in ("K", "C", "L", "E"):
                    continue
                if t:
                    cleaned_tokens.append(t)
            return " ".join(cleaned_tokens).strip()

        surname = _clean_mrz_name(raw_sur)
        given_name = _clean_mrz_name(raw_giv)

    # --- Line 2: PASSPORT(0:9) + CHK(9) + NAT(10:13) + DOB(13:19) + CHK(19) + SEX(20) + EXP(21:27) + CHK(27) + PERS(28:42) + CHK(42) + COMP(43) ---
    # Re-align line 2 if OCR dropped/added 1-2 chars before DOB/SEX/EXP anchor
    anchor = re.search(r"([A-Z]{3})([0-9OQDILZASGTB]{6})([0-9OQDILZASGTB])([MFX<])([0-9OQDILZASGTB]{6})([0-9OQDILZASGTB])", l2)
    if anchor:
        nat_start = anchor.start(1)
        if nat_start != 10 and 7 <= nat_start <= 13:
            prefix = l2[:nat_start]
            suffix = l2[nat_start:]
            if len(prefix) < 10:
                # Pad passport field with '<' before its check digit
                if len(prefix) >= 2:
                    prefix = prefix[:-1].ljust(9, "<") + prefix[-1]
                else:
                    prefix = prefix.ljust(10, "<")
            elif len(prefix) > 10:
                prefix = prefix[:10]
            l2 = _pad_or_trim_mrz(prefix + suffix, 44)

    raw_pass_field = l2[0:9]
    raw_pass_chk = l2[9:10]
    raw_nat = _to_alpha(l2[10:13]).replace("<", "")
    raw_dob = l2[13:19]
    raw_dob_chk = l2[19:20]
    raw_sex = l2[20:21]
    raw_exp = l2[21:27]
    raw_exp_chk = l2[27:28]
    raw_personal = l2[28:42]
    raw_personal_chk = l2[42:43]
    raw_comp_chk = l2[43:44]

    fixed_pass_field, fixed_pass_chk, pass_ok = _correct_with_check_digit(
        raw_pass_field, raw_pass_chk, digits_only=False, max_flips=2
    )
    fixed_dob, fixed_dob_chk, dob_ok = _correct_with_check_digit(
        raw_dob, raw_dob_chk, digits_only=True, max_flips=2
    )
    fixed_exp, fixed_exp_chk, exp_ok = _correct_with_check_digit(
        raw_exp, raw_exp_chk, digits_only=True, max_flips=2
    )
    fixed_personal, fixed_personal_chk, _ = _correct_with_check_digit(
        raw_personal, raw_personal_chk, digits_only=False, max_flips=1
    )

    # Composite check over: pass(0:10) + dob(13:20) + exp(21:28) + personal(28:43)
    comp_source = (
        fixed_pass_field
        + fixed_pass_chk
        + fixed_dob
        + fixed_dob_chk
        + fixed_exp
        + fixed_exp_chk
        + fixed_personal
        + (fixed_personal_chk if fixed_personal_chk != "<" else "0")
    )
    comp_chk_digit = _to_digits(raw_comp_chk)
    comp_ok = bool(
        len(comp_chk_digit) == 1
        and comp_chk_digit.isdigit()
        and _icao_check_digit(comp_source) == comp_chk_digit
    )

    passport_number = fixed_pass_field.replace("<", "").strip()
    dob_iso = _parse_yymmdd(fixed_dob, kind="dob")
    exp_iso = _parse_yymmdd(fixed_exp, kind="expiry")

    gender_code = raw_sex if raw_sex in ("M", "F") else ("O" if raw_sex in ("X", "<") else "")
    gender_label = "Male" if gender_code == "M" else ("Female" if gender_code == "F" else ("Other" if gender_code == "O" else ""))

    nat_iso3 = raw_nat if raw_nat in ISO3_TO_ISO2 else (issuing_iso3 if issuing_iso3 in ISO3_TO_ISO2 else raw_nat)
    if not issuing_iso3 and nat_iso3:
        issuing_iso3 = nat_iso3

    return {
        "documentType": doc_type,
        "passportNumber": passport_number,
        "surname": surname,
        "givenName": given_name,
        "gender": gender_label,
        "genderCode": gender_code,
        "dateOfBirth": dob_iso,
        "dateOfExpiry": exp_iso,
        "nationalityIso3": nat_iso3,
        "nationalityCode": ISO3_TO_ISO2.get(nat_iso3, ""),
        "issuingCountryIso3": issuing_iso3,
        "issuingCountryCode": ISO3_TO_ISO2.get(issuing_iso3, ISO3_TO_ISO2.get(nat_iso3, "")),
        "verification": {
            "mrzDetected": True,
            "passportNumberVerified": pass_ok,
            "dobVerified": dob_ok and bool(dob_iso),
            "expiryVerified": exp_ok and bool(exp_iso),
            "compositeVerified": comp_ok,
        },
    }


def _extract_dates_from_text(lines: list[str]) -> list[tuple[date, int, str]]:
    """Find all valid calendar dates in VIZ text along with their line index."""
    found: list[tuple[date, int, str]] = []
    seen: set[tuple[int, date]] = set()

    # Format 1: DD/MM/YYYY or DD-MM-YYYY or DD.MM.YYYY
    pat_num = re.compile(r"\b(\d{1,2})\s*[/\-\.]\s*(\d{1,2})\s*[/\-\.]\s*((?:19|20)\d{2})\b")
    # Format 2: DD MMM YYYY (e.g. 14 AUG 1995)
    pat_mon = re.compile(r"\b(\d{1,2})\s+([A-Z]{3,4})\s+((?:19|20)\d{2})\b", re.IGNORECASE)

    for idx, line in enumerate(lines):
        up = line.upper()
        for m in pat_num.finditer(up):
            dd, mm, yyyy = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                dt = date(yyyy, mm, dd)
                if (idx, dt) not in seen and 1905 <= yyyy <= 2060:
                    seen.add((idx, dt))
                    found.append((dt, idx, up))
            except ValueError:
                pass
        for m in pat_mon.finditer(up):
            dd = int(m.group(1))
            mm = _MONTH_MAP.get(m.group(2).upper())
            yyyy = int(m.group(3))
            if mm:
                try:
                    dt = date(yyyy, mm, dd)
                    if (idx, dt) not in seen and 1905 <= yyyy <= 2060:
                        seen.add((idx, dt))
                        found.append((dt, idx, up))
                except ValueError:
                    pass
    return found


def _extract_viz_fields(
    lines: list[str],
    mrz_dob: str | None = None,
    mrz_expiry: str | None = None,
) -> dict[str, Any]:
    """Extract Visual Inspection Zone fields (Date of Issue, Place of Birth/Issue, fallback bio)."""
    result: dict[str, Any] = {
        "dateOfIssue": None,
        "placeOfBirth": None,
        "placeOfIssue": None,
        "fallbackPassportNumber": None,
        "fallbackDob": None,
        "fallbackExpiry": None,
        "fallbackGenderCode": None,
        "fallbackNationalityCode": None,
        "fallbackSurname": None,
        "fallbackGivenName": None,
    }
    if not lines:
        return result

    today = date.today()
    all_dates = _extract_dates_from_text(lines)
    mrz_dob_dt = date.fromisoformat(mrz_dob) if mrz_dob else None
    mrz_exp_dt = date.fromisoformat(mrz_expiry) if mrz_expiry else None

    # 1. Explicit label-based Date of Issue search
    for idx, line in enumerate(lines):
        up = line.upper()
        if re.search(r"DATE\s+OF\s+ISSUE|ISSUED\s+ON|ISSUE\s+DATE|ISSUANCE", up):
            for dt, d_idx, _ in all_dates:
                if idx <= d_idx <= idx + 2 and dt <= today:
                    if (not mrz_dob_dt or dt > mrz_dob_dt) and (not mrz_exp_dt or dt < mrz_exp_dt):
                        result["dateOfIssue"] = dt.isoformat()
                        break
            if result["dateOfIssue"]:
                break

    # 2. Smart positional inference for Date of Issue when label was missed by OCR:
    #    On passports, there are typically 3 dates: DOB < IssueDate (<= today) < ExpiryDate
    #    And typically ExpiryDate - IssueDate is ~5 years or ~10 years!
    if not result["dateOfIssue"] and all_dates:
        candidates = [
            dt
            for dt, _, _ in all_dates
            if dt <= today
            and (not mrz_dob_dt or dt > mrz_dob_dt)
            and (not mrz_exp_dt or dt < mrz_exp_dt)
        ]
        if candidates:
            # Prefer a date ~5 or ~10 years before MRZ expiry
            if mrz_exp_dt:
                best_dt = min(
                    candidates,
                    key=lambda d: min(
                        abs((mrz_exp_dt - d).days - 3652),
                        abs((mrz_exp_dt - d).days - 1826),
                    ),
                )
                result["dateOfIssue"] = best_dt.isoformat()
            else:
                result["dateOfIssue"] = max(candidates).isoformat()

    # Fallback DOB / Expiry if MRZ wasn't detected
    if not mrz_dob_dt and all_dates:
        past_dates = sorted({dt for dt, _, _ in all_dates if dt <= today})
        if past_dates:
            result["fallbackDob"] = past_dates[0].isoformat()
            if not result["dateOfIssue"] and len(past_dates) >= 2:
                result["dateOfIssue"] = past_dates[-1].isoformat()
    if not mrz_exp_dt and all_dates:
        future_dates = sorted({dt for dt, _, _ in all_dates if dt > today})
        if future_dates:
            result["fallbackExpiry"] = future_dates[-1].isoformat()

    # 3. Place of Birth & Place of Issue
    def _clean_place(val: str) -> str | None:
        v = re.sub(r"[^A-Za-z0-9 ,\-]", " ", val).strip(" ,-")
        v = re.sub(r"\s+", " ", v).strip()
        if len(v) < 2 or len(v) > 60:
            return None
        if re.search(r"PASSPORT|REPUBLIC|DATE\s+OF|NATIONALITY|GIVEN\s+NAME|SURNAME|SIGNATURE", v, re.I):
            return None
        return v.upper()

    for idx, line in enumerate(lines):
        up = line.upper()
        if not result["placeOfBirth"] and re.search(r"PLACE\s+OF\s+BIRTH|BIRTH\s+PLACE", up):
            after = re.split(r"PLACE\s+OF\s+BIRTH|BIRTH\s+PLACE", up, maxsplit=1)[-1].strip(" :/-")
            cand = _clean_place(after) if len(after) >= 3 else None
            if not cand and idx + 1 < len(lines):
                cand = _clean_place(lines[idx + 1])
            if cand:
                result["placeOfBirth"] = cand
        if not result["placeOfIssue"] and re.search(r"PLACE\s+OF\s+ISSUE|ISSUING\s+AUTHORITY|ISSUE\s+PLACE", up):
            after = re.split(r"PLACE\s+OF\s+ISSUE|ISSUING\s+AUTHORITY|ISSUE\s+PLACE", up, maxsplit=1)[-1].strip(" :/-")
            cand = _clean_place(after) if len(after) >= 3 else None
            if not cand and idx + 1 < len(lines):
                cand = _clean_place(lines[idx + 1])
            if cand:
                result["placeOfIssue"] = cand

    # 4. Fallback Passport Number (Indian standard: 1 letter + 7 digits, or labeled Passport No with >=3 digits)
    full_text = "\n".join(lines)
    m_labeled_pp = re.search(
        r"PASSPORT\s*(?:NO\.?|NUMBER)\s*[:/\-]?\s*([A-Z][0-9]{7}|(?=[A-Z0-9]*\d{3,})[A-Z0-9]{6,9})\b",
        full_text,
        re.IGNORECASE,
    )
    if m_labeled_pp:
        result["fallbackPassportNumber"] = m_labeled_pp.group(1).upper()
    else:
        m_in_pp = re.search(r"\b([A-Z][0-9]{7})\b", full_text.upper())
        if m_in_pp:
            result["fallbackPassportNumber"] = m_in_pp.group(1).upper()

    # 5. Fallback Surname / Given Name / Nationality / Gender
    for idx, line in enumerate(lines):
        up = line.upper().strip()
        if not result["fallbackSurname"] and re.search(r"\bSURNAME\b", up):
            after = re.split(r"\bSURNAME\b", up, maxsplit=1)[-1].strip(" :/-")
            cand = re.sub(r"[^A-Z ]", "", after).strip()
            if len(cand) < 2 and idx + 1 < len(lines):
                cand = re.sub(r"[^A-Z ]", "", lines[idx + 1].upper()).strip()
            if 2 <= len(cand) <= 32 and "GIVEN" not in cand:
                result["fallbackSurname"] = cand
        if not result["fallbackGivenName"] and re.search(r"GIVEN\s+NAME", up):
            after = re.split(r"GIVEN\s+NAMES?", up, maxsplit=1)[-1].strip(" :/-")
            cand = re.sub(r"[^A-Z ]", "", after).strip()
            if len(cand) < 2 and idx + 1 < len(lines):
                cand = re.sub(r"[^A-Z ]", "", lines[idx + 1].upper()).strip()
            if 2 <= len(cand) <= 40 and "NATIONALITY" not in cand:
                result["fallbackGivenName"] = cand
        if not result["fallbackNationalityCode"]:
            for cname, iso2 in COUNTRY_NAME_TO_ISO2.items():
                if re.search(rf"\b{re.escape(cname)}\b", up):
                    result["fallbackNationalityCode"] = iso2
                    break

    if re.search(r"\bFEMALE\b|\bSEX\s*[:/\-]?\s*F\b", full_text, re.I):
        result["fallbackGenderCode"] = "F"
    elif re.search(r"\bMALE\b|\bSEX\s*[:/\-]?\s*M\b", full_text, re.I):
        result["fallbackGenderCode"] = "M"

    return result


def _extract_back_page_fields(lines: list[str]) -> dict[str, Any]:
    """Extract optional Indian/International passport back-page details."""
    out: dict[str, Any] = {
        "fatherName": None,
        "motherName": None,
        "spouseName": None,
        "address": None,
        "fileNumber": None,
        "oldPassportNumber": None,
    }
    if not lines:
        return out

    def _next_value(idx: int, label_pat: str) -> str | None:
        after = re.split(label_pat, lines[idx], maxsplit=1, flags=re.I)[-1].strip(" :/-")
        if len(after) >= 3 and not re.search(r"NAME\s+OF|LEGAL\s+GUARDIAN", after, re.I):
            return re.sub(r"\s+", " ", after).strip().upper()
        if idx + 1 < len(lines):
            nxt = re.sub(r"\s+", " ", lines[idx + 1]).strip()
            if len(nxt) >= 2 and not re.search(r"NAME\s+OF|ADDRESS|FILE\s+NO|OLD\s+PASSPORT", nxt, re.I):
                return nxt.upper()
        return None

    for idx, line in enumerate(lines):
        up = line.upper()
        if not out["fatherName"] and re.search(r"NAME\s+OF\s+FATHER|FATHER'?S?\s+NAME", up):
            out["fatherName"] = _next_value(idx, r"NAME\s+OF\s+FATHER(?:\s*/\s*LEGAL\s+GUARDIAN)?|FATHER'?S?\s+NAME")
        elif not out["motherName"] and re.search(r"NAME\s+OF\s+MOTHER|MOTHER'?S?\s+NAME", up):
            out["motherName"] = _next_value(idx, r"NAME\s+OF\s+MOTHER|MOTHER'?S?\s+NAME")
        elif not out["spouseName"] and re.search(r"NAME\s+OF\s+SPOUSE|SPOUSE'?S?\s+NAME", up):
            out["spouseName"] = _next_value(idx, r"NAME\s+OF\s+SPOUSE|SPOUSE'?S?\s+NAME")
        elif not out["address"] and re.search(r"\bADDRESS\b", up):
            addr_parts: list[str] = []
            after = re.split(r"\bADDRESS\b", line, maxsplit=1, flags=re.I)[-1].strip(" :/-")
            if len(after) >= 4:
                addr_parts.append(after)
            for j in range(idx + 1, min(len(lines), idx + 5)):
                if re.search(r"OLD\s+PASSPORT|FILE\s+NO|PIN\s*[:\-]?\s*\d{6}|DATE\s+OF", lines[j], re.I):
                    if re.search(r"PIN\s*[:\-]?\s*\d{6}", lines[j], re.I):
                        addr_parts.append(lines[j].strip())
                    break
                addr_parts.append(lines[j].strip())
            if addr_parts:
                out["address"] = re.sub(r"\s+", " ", ", ".join(addr_parts)).strip().upper()
        elif not out["oldPassportNumber"] and re.search(r"OLD\s+PASSPORT", up):
            snippet = re.sub(
                r"OLD\s+PASSPORT\s*(?:NO\.?|NUMBER)?",
                " ",
                " ".join(lines[idx : idx + 2]).upper(),
            )
            m = re.search(r"\b([A-Z][0-9]{7}|(?=[A-Z0-9]*\d{3,})[A-Z0-9]{6,9})\b", snippet)
            if m:
                out["oldPassportNumber"] = m.group(1)
        elif not out["fileNumber"] and re.search(r"FILE\s+NO", up):
            m = re.search(r"\b([A-Z]{2}[0-9A-Z]{8,16})\b", " ".join(lines[idx : idx + 2]).upper())
            if m:
                out["fileNumber"] = m.group(1)

    return out


def _ocr_pil_image(img: Any) -> list[str]:
    """Run shared RapidOCR on a PIL RGB image and reconstruct horizontal text lines."""
    import numpy as np  # type: ignore

    ocr = _get_rapid_ocr()
    if ocr is None:
        return []
    result, _ = ocr(np.array(img))
    if not result:
        return []

    # Cluster boxes by Y-midpoint into clean horizontal lines (important for MRZ + VIZ)
    boxes: list[tuple[float, float, float, str]] = []
    for item in result:
        if not item or len(item) < 3:
            continue
        quad, text = item[0], str(item[1] or "").strip()
        if not text:
            continue
        ys = [float(pt[1]) for pt in quad]
        xs = [float(pt[0]) for pt in quad]
        y_mid = (min(ys) + max(ys)) / 2.0
        h = max(8.0, max(ys) - min(ys))
        boxes.append((y_mid, min(xs), h, text))

    boxes.sort(key=lambda b: b[0])
    rows: list[list[tuple[float, float, float, str]]] = []
    for b in boxes:
        if not rows:
            rows.append([b])
            continue
        last_row = rows[-1]
        avg_y = sum(x[0] for x in last_row) / len(last_row)
        avg_h = sum(x[2] for x in last_row) / len(last_row)
        if abs(b[0] - avg_y) <= max(10.0, avg_h * 0.55):
            last_row.append(b)
        else:
            rows.append([b])

    lines: list[str] = []
    for row in rows:
        row.sort(key=lambda b: b[1])
        joined = " ".join(b[3] for b in row).strip()
        if joined:
            lines.append(joined)
    return lines


def _prepare_image_list(files: list[dict[str, Any]]) -> tuple[list[Any], list[str]]:
    """Decode uploaded image/PDF base64 payloads into PIL RGB images in RAM."""
    from PIL import Image, ImageOps  # type: ignore

    images: list[Any] = []
    warnings: list[str] = []

    for item in files[:MAX_PASSPORT_FILES]:
        fname = str(item.get("fileName") or "passport").strip()
        mime = str(item.get("mimeType") or "").lower()
        b64 = str(item.get("dataBase64") or "").strip()
        if not b64:
            continue
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            raw = base64.b64decode(b64, validate=False)
        except Exception:
            warnings.append(f"Could not decode file '{fname}'.")
            continue
        if len(raw) > MAX_PASSPORT_FILE_BYTES:
            warnings.append(f"File '{fname}' exceeds 5 MB limit.")
            continue

        ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
        if ext == "pdf" or "pdf" in mime:
            if not _has_pkg("fitz"):
                warnings.append("PDF passport scanning is currently unavailable.")
                continue
            import fitz  # type: ignore

            try:
                with fitz.open(stream=raw, filetype="pdf") as doc:
                    for page_idx in range(min(2, len(doc))):
                        pix = doc[page_idx].get_pixmap(dpi=200)
                        im = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                        images.append(im)
            except Exception:
                warnings.append(f"Could not read PDF '{fname}'.")
        else:
            try:
                im = Image.open(io.BytesIO(raw))
                im = ImageOps.exif_transpose(im).convert("RGB")
                images.append(im)
            except Exception:
                warnings.append(f"Could not read image '{fname}'.")

    # Resize very large mobile camera photos to max 1600px side to protect 2-vCPU latency
    resized: list[Any] = []
    for im in images[:MAX_PASSPORT_FILES]:
        w, h = im.size
        max_side = max(w, h)
        if max_side > 1600:
            scale = 1600.0 / max_side
            im = im.resize((int(w * scale), int(h * scale)))
        resized.append(im)
    return resized, warnings


def _crop_mrz_strip(im: Any) -> Any:
    """High-contrast zoom on the bottom 38% MRZ strip of a passport bio page."""
    from PIL import ImageEnhance, ImageFilter, ImageOps  # type: ignore

    w, h = im.size
    crop = im.crop((0, int(h * 0.62), w, h))
    cw, ch = crop.size
    if cw < 1200:
        scale = min(2.0, 1300.0 / max(1, cw))
        crop = crop.resize((int(cw * scale), int(ch * scale)))
    gray = ImageOps.grayscale(crop)
    gray = ImageOps.autocontrast(gray, cutoff=2)
    gray = ImageEnhance.Contrast(gray).enhance(1.5)
    gray = gray.filter(ImageFilter.SHARPEN)
    return gray.convert("RGB")


def _mrz_verification_score(parsed: dict[str, Any] | None) -> int:
    if not parsed:
        return 0
    v = parsed.get("verification") or {}
    return (
        (3 if v.get("passportNumberVerified") else 0)
        + (2 if v.get("dobVerified") else 0)
        + (2 if v.get("expiryVerified") else 0)
        + (2 if v.get("compositeVerified") else 0)
        + (1 if parsed.get("surname") or parsed.get("givenName") else 0)
    )


def _scan_single_bio_image(im: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """Run fast multi-pass OCR on a bio-page image (0 deg -> MRZ zoom -> rotations if needed)."""
    # Pass 1: Upright full-page OCR
    full_lines = _ocr_pil_image(im)
    pair = _extract_mrz_pair(full_lines)
    best_mrz = _parse_mrz(pair[0], pair[1]) if pair else None
    best_score = _mrz_verification_score(best_mrz)
    best_lines = full_lines

    if best_score >= 8:
        return best_mrz, best_lines

    # Pass 2: Zoomed high-contrast bottom MRZ strip (same orientation)
    strip_lines = _ocr_pil_image(_crop_mrz_strip(im))
    strip_pair = _extract_mrz_pair(strip_lines)
    if strip_pair:
        cand = _parse_mrz(strip_pair[0], strip_pair[1])
        cand_score = _mrz_verification_score(cand)
        if cand_score > best_score:
            best_mrz = cand
            best_score = cand_score
    if best_score >= 8:
        return best_mrz, best_lines

    # Pass 3: Auto-rotation for sideways / upside-down WhatsApp photos (90, 270, 180)
    for angle in (90, 270, 180):
        rotated = im.rotate(angle, expand=True)
        # Fast check on bottom strip first (~0.25s)
        r_strip_lines = _ocr_pil_image(_crop_mrz_strip(rotated))
        r_pair = _extract_mrz_pair(r_strip_lines)
        if r_pair:
            r_cand = _parse_mrz(r_pair[0], r_pair[1])
            r_score = _mrz_verification_score(r_cand)
            if r_score > best_score:
                # Found the right orientation! Run full page once so VIZ Date of Issue works too
                r_full_lines = _ocr_pil_image(rotated)
                best_lines = r_full_lines
                full_r_pair = _extract_mrz_pair(r_full_lines)
                if full_r_pair:
                    full_cand = _parse_mrz(full_r_pair[0], full_r_pair[1])
                    if _mrz_verification_score(full_cand) >= r_score:
                        r_cand = full_cand
                        r_score = _mrz_verification_score(full_cand)
                best_mrz = r_cand
                best_score = r_score
                if best_score >= 7:
                    break

    return best_mrz, best_lines


def extract_passport_from_files(files: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract structured passport details from 1 (front) or 2 (front + back) photos/PDFs."""
    caps = get_passport_extractor_capabilities()
    if not caps["ocrReady"]:
        return {
            "success": False,
            "warnings": ["Passport photo extraction is currently unavailable on the server."],
            "capabilities": caps,
        }

    images, warnings = _prepare_image_list(files)
    if not images:
        return {
            "success": False,
            "warnings": warnings or ["No readable passport image or PDF was provided."],
            "capabilities": caps,
        }

    # Scan page 1 (and page 2 if uploaded — auto-detect which is bio-page vs back-page!)
    mrz_1, lines_1 = _scan_single_bio_image(images[0])
    score_1 = _mrz_verification_score(mrz_1)

    bio_mrz = mrz_1
    bio_lines = lines_1
    back_lines: list[str] = []

    if len(images) >= 2:
        if score_1 >= 6:
            # Image 1 is clearly the bio page -> treat Image 2 as back page
            back_lines = _ocr_pil_image(images[1])
        else:
            # Maybe user uploaded Back Page first and Front Page second -> check Image 2!
            mrz_2, lines_2 = _scan_single_bio_image(images[1])
            if _mrz_verification_score(mrz_2) > score_1:
                bio_mrz = mrz_2
                bio_lines = lines_2
                back_lines = lines_1
            else:
                back_lines = lines_2

    mrz_dob = bio_mrz.get("dateOfBirth") if bio_mrz else None
    mrz_expiry = bio_mrz.get("dateOfExpiry") if bio_mrz else None
    viz = _extract_viz_fields(bio_lines, mrz_dob=mrz_dob, mrz_expiry=mrz_expiry)
    back = _extract_back_page_fields(back_lines) if back_lines else {}

    passport_number = (
        (bio_mrz or {}).get("passportNumber") or viz.get("fallbackPassportNumber") or ""
    ).strip().upper()
    surname = ((bio_mrz or {}).get("surname") or viz.get("fallbackSurname") or "").strip().upper()
    given_name = ((bio_mrz or {}).get("givenName") or viz.get("fallbackGivenName") or "").strip().upper()
    full_name = " ".join(p for p in (given_name, surname) if p).strip()

    dob = mrz_dob or viz.get("fallbackDob") or None
    expiry = mrz_expiry or viz.get("fallbackExpiry") or None
    issue_date = viz.get("dateOfIssue") or None

    gender_code = (bio_mrz or {}).get("genderCode") or viz.get("fallbackGenderCode") or ""
    gender_label = (
        "Male" if gender_code == "M" else ("Female" if gender_code == "F" else ("Other" if gender_code == "O" else ""))
    )

    nat_code = (bio_mrz or {}).get("nationalityCode") or viz.get("fallbackNationalityCode") or ""
    nat_iso3 = (bio_mrz or {}).get("nationalityIso3") or ""
    issuing_code = (bio_mrz or {}).get("issuingCountryCode") or nat_code or ""
    issuing_iso3 = (bio_mrz or {}).get("issuingCountryIso3") or nat_iso3 or ""

    # Travel-agent smart expiry warnings
    today = date.today()
    is_expired = False
    expiring_within_6m = False
    if expiry:
        try:
            exp_dt = date.fromisoformat(expiry)
            if exp_dt < today:
                is_expired = True
                warnings.append("Passport is EXPIRED! Please ask passenger for a valid passport.")
            elif exp_dt < today + timedelta(days=180):
                expiring_within_6m = True
                warnings.append("Passport expires in less than 6 months (many countries require 6+ months validity).")
        except ValueError:
            pass

    ver = (bio_mrz or {}).get("verification") or {
        "mrzDetected": False,
        "passportNumberVerified": False,
        "dobVerified": False,
        "expiryVerified": False,
        "compositeVerified": False,
    }

    verified_count = sum(
        bool(ver.get(k))
        for k in ("passportNumberVerified", "dobVerified", "expiryVerified")
    )
    if ver.get("mrzDetected") and verified_count == 3:
        confidence = "high"
    elif ver.get("mrzDetected") and verified_count >= 1:
        confidence = "medium"
        warnings.append("Some MRZ check-digits could not be verified — please double-check Passport No & Dates.")
    else:
        confidence = "verify"
        warnings.append("MRZ bottom strip was not clearly visible — please verify extracted fields manually.")

    if not issue_date:
        warnings.append("Date of Issue was not clearly readable — please verify/enter Passport Issue Date.")

    success = bool(passport_number or full_name or dob)

    payload: dict[str, Any] = {
        "success": success,
        "documentType": (bio_mrz or {}).get("documentType", "P"),
        "passportNumber": passport_number,
        "firstName": given_name,
        "lastName": surname,
        "givenName": given_name,
        "surname": surname,
        "fullName": full_name,
        "gender": gender_label,
        "genderCode": gender_code,
        "dateOfBirth": dob,
        "age": _compute_age(dob),
        "dateOfIssue": issue_date,
        "dateOfExpiry": expiry,
        "nationalityCode": nat_code,
        "nationalityIso3": nat_iso3,
        "issuingCountryCode": issuing_code,
        "issuingCountryIso3": issuing_iso3,
        "placeOfBirth": viz.get("placeOfBirth"),
        "placeOfIssue": viz.get("placeOfIssue"),
        "isExpired": is_expired,
        "expiringWithin6Months": expiring_within_6m,
        "verification": {
            **ver,
            "confidence": confidence,
        },
        "warnings": warnings,
    }

    if any(back.values()):
        payload["backPage"] = back

    return payload
