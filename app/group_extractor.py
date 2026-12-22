"""
Isolated AI Unstructured Group-Booking Extractor & IRCTC Auto-Fix Engine (`confirm-prob`).

Handles:
  1. Unstructured WhatsApp / multi-line raw text passenger lists
  2. Any-Format Excel / CSV 2D grids (auto header-row detection, fuzzy column mapping, DOB -> Age)
  3. Digital PDFs via `pdfplumber` (optional dep, graceful status when missing)
  4. Screenshots, Excel/Ticket images & ID Cards (Aadhaar/PAN/Passport) via `rapidocr-onnxruntime` + `Pillow` + `PyMuPDF`
     (100% RAM-only, zero disk retention, never outputs/stores Aadhaar or PAN ID numbers!)
  5. IRCTC Smart Auto-Fixer (16-char shortening with Before->After diff, salutation/symbol cleanup,
     Indian first-name gender hint, Infant 0-4 & Child 5-11 & Senior 60+ & Duplicate detection)
  6. Natural-language Hinglish/English Bulk Table Command Executor
"""

from __future__ import annotations

import base64
import csv
import importlib.util
import io
import logging
import re
from datetime import date, datetime
from typing import Any

from app.messy_normalizer import extract_gst_details

logger = logging.getLogger(__name__)

# Lazy singleton for RapidOCR (loaded once on first image OCR call -> ~280 MB RAM, 0 MB if unused)
_RAPID_OCR_INSTANCE: Any = None
_RAPID_OCR_INIT_FAILED = False

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB per file
MAX_PDF_PAGES = 5

_SALUTATION_RE = re.compile(
    r"^(?:mr|mrs|ms|miss|shri|shree|smt|kumari|km|dr|prof|er|adv|capt|col|maj|master|mast|baby|late|mohd|md)\.?\s+",
    re.IGNORECASE,
)

_MOBILE_RE = re.compile(r"(?:\+91[\s\-]?|0)?\b([6-9]\d{9})\b")

# Privacy: patterns to scrub so ID numbers NEVER leak into extracted names or raw summaries
_AADHAAR_NUM_RE = re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")
_PAN_NUM_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")

_DOB_RE = re.compile(
    r"\b(?:dob|d\.o\.b|date\s*of\s*birth|birth\s*date)?\s*[:\-]?\s*(\d{1,2})[/\-.](\d{1,2})[/\-.]((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_YOB_RE = re.compile(
    r"\b(?:yob|year\s*of\s*birth|birth\s*year)\s*[:\-]?\s*((?:19|20)\d{2})\b",
    re.IGNORECASE,
)

# Common Indian first names for gentle gender suggestion when gender is omitted (always marked verify!)
_FEMALE_FIRST_NAMES = {
    "priya", "neha", "pooja", "puja", "anjali", "anita", "sunita", "kavita", "savita",
    "rekha", "meena", "seema", "geeta", "sita", "radha", "shreya", "sneha", "divya",
    "nisha", "asha", "usha", "kiran", "jyoti", "swati", "preeti", "priti", "arti",
    "aarti", "komal", "sonam", "sonal", "payal", "kajal", "sheetal", "shital",
    "manisha", "monika", "monica", "ritu", "richa", "rashmi", "pallavi", "nidhi",
    "sakshi", "simran", "khushi", "muskan", "tanvi", "aditi", "kriti", "shruti",
    "meera", "maya", "laxmi", "lakshmi", "saraswati", "durga", "parvati", "kamla",
    "bimla", "shanti", "saroj", "pushpa", "suman", "madhu", "renu", "indu", "bindu",
    "vandana", "archana", "bhavna", "sapna", "mamta", "babita", "lalita", "sarita",
    "sangeeta", "sangita", "sushma", "sudha", "veena", "beena", "hema", "lata",
    "fatima", "ayesha", "zoya", "sana", "heena", "farah", "shabnam", "ruksana",
    "gurpreet", "harpreet", "simranjeet", "manpreet", "jaspreet", "deepika", "alia",
    "ananya", "ishita", "riya", "diya", "siya", "prachi", "garima", "varsha", "megha",
}
_MALE_FIRST_NAMES = {
    "rohit", "rahul", "amit", "sumit", "ankit", "mohit", "vikram", "vikas", "vishal",
    "vivek", "deepak", "pradeep", "sandeep", "kuldeep", "rajesh", "suresh", "ramesh",
    "mahesh", "naresh", "dinesh", "mukesh", "rakesh", "lokesh", "yogesh", "ganesh",
    "manish", "harish", "girish", "satish", "ashish", "nitish", "manoj", "vinod",
    "pramod", "ashok", "alok", "sanjay", "vijay", "ajay", "jay", "ravi", "kavi",
    "arjun", "karan", "varun", "tarun", "arun", "nikhil", "akhil", "sahil", "kapil",
    "sunil", "anil", "pankaj", "neeraj", "dhiraj", "suraj", "gopal", "krishna",
    "mohan", "sohan", "rohan", "shyam", "ram", "shiva", "shivam", "shubham", "sachin",
    "nitin", "vipin", "jatin", "yatin", "gaurav", "saurabh", "vaibhav", "abhishek",
    "prashant", "hemant", "vasant", "sushant", "nishant", "kartik", "harsh", "yash",
    "ayush", "piyush", "ankur", "mayank", "shashank", "tushar", "kunal", "kushal",
    "dev", "devendra", "rajendra", "surendra", "narendra", "mahendra", "jitendra",
    "dharmendra", "upendra", "ravindra", "bhupendra", "chandra", "prakash", "subhash",
    "naveen", "praveen", "pradip", "dilip", "rajeev", "sanjeev", "rajiv", "sanjiv",
    "imran", "salman", "amir", "irfan", "farhan", "adnan", "danish", "sameer", "zaid",
    "arman", "rehan", "faizan", "arjun", "kabir", "aarav", "vivaan", "aditya", "pranav",
}


def get_group_extractor_capabilities() -> dict[str, Any]:
    """Report which optional CPU extraction engines are installed in the active Python env."""
    has_pillow = bool(importlib.util.find_spec("PIL"))
    has_pdfplumber = bool(importlib.util.find_spec("pdfplumber"))
    has_pymupdf = bool(importlib.util.find_spec("fitz"))
    has_rapidocr = bool(importlib.util.find_spec("rapidocr_onnxruntime"))
    return {
        "excelAndTextReady": True,
        "pdfReady": has_pdfplumber or has_pymupdf,
        "screenshotOcrReady": has_pillow and has_rapidocr,
        "scannedPdfOcrReady": has_pillow and has_pymupdf and has_rapidocr,
        "packages": {
            "pillow": has_pillow,
            "pdfplumber": has_pdfplumber,
            "pymupdf": has_pymupdf,
            "rapidocr_onnxruntime": has_rapidocr,
        },
        "installCommand": (
            "pip install pillow pdfplumber pymupdf rapidocr-onnxruntime"
        ),
    }


def _get_rapid_ocr() -> Any | None:
    global _RAPID_OCR_INSTANCE, _RAPID_OCR_INIT_FAILED
    if _RAPID_OCR_INSTANCE is not None:
        return _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INIT_FAILED:
        return None
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        _RAPID_OCR_INSTANCE = RapidOCR()
        return _RAPID_OCR_INSTANCE
    except Exception as exc:
        logger.warning("RapidOCR unavailable: %s", exc)
        _RAPID_OCR_INIT_FAILED = True
        return None


def _dob_to_age(day: int, month: int, year: int) -> int | None:
    today = date.today()
    if year < 1905 or year > today.year:
        return None
    try:
        bday = date(year, month, day)
    except ValueError:
        return None
    age = today.year - bday.year - ((today.month, today.day) < (bday.month, bday.day))
    if 0 <= age <= 120:
        return max(1, age) if age == 0 else age
    return None


def _yob_to_age(year: int) -> int | None:
    today = date.today()
    if year < 1905 or year > today.year:
        return None
    age = today.year - year
    return max(1, min(120, age))


def normalize_gender_group(raw: Any) -> str | None:
    s = re.sub(r"[^a-z]", "", str(raw or "").strip().lower())
    if not s:
        return None
    if s in {"m", "male", "man", "boy", "mr", "gents", "gentleman", "purush", "ladka"}:
        return "Male"
    if s in {"f", "female", "woman", "girl", "mrs", "ms", "miss", "lady", "ladies", "mahila", "aurat", "ladki"}:
        return "Female"
    if s in {"t", "trans", "transgender", "other", "tg"}:
        return "Trans"
    return None


def normalize_meal_group(raw: Any) -> str | None:
    s = str(raw or "").strip().lower()
    if not s or s in {"-", "na", "n/a", "none", "nil", "no preference", "any"}:
        return None
    compact = re.sub(r"[^a-z]", "", s)
    if compact in {"d", "nofood", "nomeal", "dontwantfood", "withoutfood", "binakhana", "nakhana", "no"}:
        return "D"
    if compact in {"j", "jain", "jainmeal", "jainfood"}:
        return "J"
    if compact in {"f", "vegdiabetic", "diabeticveg"}:
        return "F"
    if compact in {"g", "nonvegdiabetic", "diabeticnonveg"}:
        return "G"
    if compact in {"n", "nv", "nonveg", "nonvegetarian", "chicken", "egg"} or "non-veg" in s or "non veg" in s:
        return "N"
    if compact in {"v", "veg", "vegetarian", "shakahari"}:
        return "V"
    if compact in {"t", "tea", "coffee", "teacoffee"}:
        return "T"
    if compact in {"e", "snacks", "eveningsnacks"}:
        return "E"
    return None


def normalize_seat_group(raw: Any) -> str | None:
    s = str(raw or "").strip().lower()
    if not s or s in {"-", "na", "n/a", "none", "nil", "any", "no preference", "np"}:
        return None
    compact = re.sub(r"[^a-z]", "", s)
    if compact in {"sl", "sidelower", "sidelwr", "sidel"}:
        return "SL"
    if compact in {"su", "sideupper", "sideup", "sideu"}:
        return "SU"
    if compact in {"lb", "lower", "lwr", "lowerberth", "niche", "neeche"}:
        return "LB"
    if compact in {"mb", "middle", "mid", "middleberth", "beech"}:
        return "MB"
    if compact in {"up", "ub", "upper", "upr", "upperberth", "upar", "oopar"}:
        return "UP"
    if compact in {"ws", "window", "windowseat", "khidki"}:
        return "WS"
    return None


def clean_and_shorten_irctc_name(raw_name: str) -> tuple[str, str | None]:
    """Clean salutations/symbols and smartly shorten >16-char names for IRCTC.

    Returns (cleaned_name, fix_reason_or_none).
    """
    orig = str(raw_name or "").strip()
    if not orig:
        return "", None

    work = orig
    fixes: list[str] = []

    # Strip leading serial numbers like "1.", "2)", "#3"
    work_no_num = re.sub(r"^\s*#?\d{1,3}\s*[.)\-:]\s*", "", work)
    if work_no_num != work:
        work = work_no_num

    # Strip salutations repeatedly (e.g. "Dr. Mr. ...")
    while True:
        stripped = _SALUTATION_RE.sub("", work).strip()
        if stripped == work:
            break
        fixes.append("Removed title/salutation")
        work = stripped

    # Replace dots/hyphens/underscores with spaces, remove non-alpha
    cleaned = re.sub(r"[^A-Za-z\s]", " ", work)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned != work and not fixes:
        fixes.append("Removed special chars/spaces")

    # Proper Title Case
    cleaned = " ".join(w.capitalize() for w in cleaned.split(" ") if w)

    # Smart 16-char IRCTC shortening
    if len(cleaned) > 16:
        parts = cleaned.split(" ")
        shortened = cleaned
        if len(parts) >= 3:
            # Try First + Last (dropping middle name)
            cand1 = f"{parts[0]} {parts[-1]}"
            if len(cand1) <= 16:
                shortened = cand1
            else:
                # Try First + Last Initial or Initials + Last
                cand2 = f"{parts[0]} {parts[-1][0]}"
                cand3 = f"{' '.join(p[0] for p in parts[:-1])} {parts[-1]}"
                if len(cand3) <= 16:
                    shortened = cand3
                elif len(cand2) <= 16:
                    shortened = cand2
                else:
                    shortened = cand1[:16].strip()
        elif len(parts) == 2:
            cand_init_first = f"{parts[0][0]} {parts[1]}"
            cand_init_last = f"{parts[0]} {parts[1][0]}"
            if len(cand_init_last) <= 16:
                shortened = cand_init_last
            elif len(cand_init_first) <= 16:
                shortened = cand_init_first
            else:
                shortened = cleaned[:16].strip()
        else:
            shortened = cleaned[:16].strip()
        fixes.append(f"Shortened to 16 chars ({len(cleaned)}→{len(shortened)})")
        cleaned = shortened

    reason = "; ".join(fixes) if fixes else None
    return cleaned, reason


def validate_group_passenger(p: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    name = str(p.get("name") or "").strip()
    age = p.get("age")
    gender = p.get("gender")
    meal = p.get("meal")
    seat = p.get("seat")

    if not name:
        errs.append("Name is required")
    else:
        if not re.fullmatch(r"[A-Za-z ]+", name):
            errs.append("Only letters & spaces allowed")
        if len(name) < 3:
            errs.append("Name min 3 chars")
        if len(name) > 16:
            errs.append("Name max 16 chars")
        if "  " in name:
            errs.append("Multiple spaces not allowed")

    if not isinstance(age, int) or age <= 0 or age > 120:
        errs.append("Valid age (1–120) required")

    if gender not in {"Male", "Female", "Trans"}:
        errs.append("Gender required (Male/Female/Trans)")

    if meal is not None and meal not in {"V", "N", "D", "J", "F", "G", "T", "E"}:
        errs.append("Invalid meal code")

    if seat is not None and seat not in {"UP", "LB", "MB", "SU", "SL", "WS"}:
        errs.append("Invalid seat code")

    return errs


def _infer_gender_from_first_name(name: str) -> str | None:
    first = (name or "").strip().split(" ")[0].lower()
    if not first:
        return None
    if first in _FEMALE_FIRST_NAMES:
        return "Female"
    if first in _MALE_FIRST_NAMES:
        return "Male"
    return None


def _parse_age_value(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = int(round(raw))
        return val if 1 <= val <= 120 else None
    s = str(raw).strip()
    if not s:
        return None
    dob_m = _DOB_RE.search(s)
    if dob_m:
        return _dob_to_age(int(dob_m.group(1)), int(dob_m.group(2)), int(dob_m.group(3)))
    yob_m = _YOB_RE.search(s)
    if yob_m:
        return _yob_to_age(int(yob_m.group(1)))
    m = re.search(r"(?<!\d)(\d{1,3})(?!\d)", s)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 120:
            return val
    return None


def _parse_single_text_line(line: str, ocr_conf: float | None = None) -> dict[str, Any] | None:
    """Parse one unstructured passenger line like:
    '1. Mr. Rajesh Kumar Sharma 64M lower veg'
    'Priya Sharma (29/F) - SL, Jain'
    'Rohit Verma, 32, Male, LB, Veg'
    'Suresh Patel DOB 12/05/1978 M'
    """
    raw = line.strip()
    if len(raw) < 4:
        return None
    # Scrub privacy IDs immediately
    raw = _AADHAAR_NUM_RE.sub(" ", raw)
    raw = _PAN_NUM_RE.sub(" ", raw)

    lower = raw.lower()
    # Skip non-passenger header/footer lines
    if re.match(
        r"^(?:s\.?\s*no|sr\.?\s*no|sl\.?\s*no|passenger\s*name|full\s*name|name\s+age|total\s*:|train\s*no|pnr\s*:|mobile\s*:|phone\s*:|gst|gstin|date\s*:|route\s*:|from\s*:|to\s*:|government\s+of\s+india|unique\s+identification|income\s+tax)",
        lower,
    ):
        return None
    if _MOBILE_RE.fullmatch(re.sub(r"^(?:mob(?:ile)?|phone|contact|ph|tel)\s*[:\-]?\s*", "", lower).strip()):
        return None

    work = re.sub(r"^\s*#?\d{1,3}\s*[.)\-:]\s*", "", raw).strip()
    # Strip any embedded 10-digit mobile so it isn't mistaken for age
    work = _MOBILE_RE.sub(" ", work)

    age: int | None = None
    gender: str | None = None
    meal: str | None = None
    seat: str | None = None

    # 1. Extract DOB / YOB first if present
    dob_m = _DOB_RE.search(work)
    if dob_m:
        age = _dob_to_age(int(dob_m.group(1)), int(dob_m.group(2)), int(dob_m.group(3)))
        work = work[: dob_m.start()] + " " + work[dob_m.end() :]
    else:
        yob_m = _YOB_RE.search(work)
        if yob_m:
            age = _yob_to_age(int(yob_m.group(1)))
            work = work[: yob_m.start()] + " " + work[yob_m.end() :]

    # 2. Extract meal phrases
    meal_patterns = [
        (r"\bnon[\s\-]?veg(?:\s*diabetic)?\b", "N"),
        (r"\b(?:no\s*food|no\s*meal|without\s*food|bina\s*khana|dont\s*want\s*food)\b", "D"),
        (r"\bjain(?:\s*(?:food|meal))?\b", "J"),
        (r"\bveg(?:\s*diabetic)\b", "F"),
        (r"\b(?:veg|vegetarian|shakahari)(?:\s*(?:food|meal))?\b", "V"),
        (r"\b(?:tea\s*/\s*coffee|tea|coffee)\b", "T"),
        (r"\b(?:evening\s*snacks?|snacks?)\b", "E"),
    ]
    for pat, code in meal_patterns:
        mm = re.search(pat, work, re.IGNORECASE)
        if mm:
            meal = code
            work = work[: mm.start()] + " " + work[mm.end() :]
            break

    # 3. Extract seat/berth phrases
    seat_patterns = [
        (r"\b(?:side\s*lower|side\s*lwr|sl)\b", "SL"),
        (r"\b(?:side\s*upper|side\s*up|su)\b", "SU"),
        (r"\b(?:lower\s*berth|lower|lwr|lb)\b", "LB"),
        (r"\b(?:middle\s*berth|middle|mid|mb)\b", "MB"),
        (r"\b(?:upper\s*berth|upper|upr|ub|up)\b", "UP"),
        (r"\b(?:window\s*seat|window|ws)\b", "WS"),
    ]
    for pat, code in seat_patterns:
        sm = re.search(pat, work, re.IGNORECASE)
        if sm:
            seat = code
            work = work[: sm.start()] + " " + work[sm.end() :]
            break

    # 4. Extract combined Age+Gender like "32M", "29/F", "(64 / M)", "32 yrs Male"
    comb_m = re.search(
        r"[\(\[]?\s*\b(\d{1,2})\s*(?:yrs?|years?|y|saal)?\s*[/\-,\s]\s*(male|female|trans|m|f|t)\b\s*[\)\]]?",
        work,
        re.IGNORECASE,
    )
    if comb_m and age is None:
        a_val = int(comb_m.group(1))
        if 1 <= a_val <= 120:
            age = a_val
            gender = normalize_gender_group(comb_m.group(2))
            work = work[: comb_m.start()] + " " + work[comb_m.end() :]

    if age is None:
        tight_m = re.search(r"\b(\d{1,2})(m|f|t)\b", work, re.IGNORECASE)
        if tight_m:
            a_val = int(tight_m.group(1))
            if 1 <= a_val <= 120:
                age = a_val
                gender = normalize_gender_group(tight_m.group(2))
                work = work[: tight_m.start()] + " " + work[tight_m.end() :]

    # 5. Extract standalone gender & age if still missing
    if gender is None:
        gm = re.search(r"\b(male|female|transgender|trans|lady|ladies|boy|girl)\b", work, re.IGNORECASE)
        if gm:
            gender = normalize_gender_group(gm.group(1))
            work = work[: gm.start()] + " " + work[gm.end() :]
        else:
            # Trailing single M/F token
            gm2 = re.search(r"(?:^|[\s,/\-|])(m|f|t)(?:[\s,/\-|]|$)", work, re.IGNORECASE)
            if gm2 and age is not None:
                gender = normalize_gender_group(gm2.group(1))
                work = work[: gm2.start(1)] + " " + work[gm2.end(1) :]

    if age is None:
        am = re.search(r"\b(?:age\s*[:\-]?\s*)?(\d{1,2})\s*(?:yrs?|years?|y|saal)?\b", work, re.IGNORECASE)
        if am:
            a_val = int(am.group(1))
            if 1 <= a_val <= 120:
                age = a_val
                work = work[: am.start()] + " " + work[am.end() :]

    # Strip trailing noise words & punctuation
    work = re.sub(r"\b(?:age|sex|gender|berth|seat|meal|food|pax|passenger|years?|yrs?|saal|chahiye|dena|do)\b", " ", work, flags=re.IGNORECASE)
    work = re.sub(r"[,|/\-\(\)\[\]:;]+", " ", work)
    work = re.sub(r"\s+", " ", work).strip()

    # Check salutation gender hint before cleaning name
    sal_gender: str | None = None
    if re.match(r"^(?:mrs|ms|miss|smt|kumari|km)\.?\s+", work, re.IGNORECASE):
        sal_gender = "Female"
    elif re.match(r"^(?:mr|shri|shree|master|mast)\.?\s+", work, re.IGNORECASE):
        sal_gender = "Male"

    cleaned_name, name_fix = clean_and_shorten_irctc_name(work)
    if len(cleaned_name) < 2:
        return None
    # Must have at least age OR gender OR salutation to avoid capturing random sentences
    if age is None and gender is None and sal_gender is None:
        return None

    auto_fixes: list[str] = []
    if name_fix:
        auto_fixes.append(f"Name: '{work[:30]}' → '{cleaned_name}' ({name_fix})")

    gender_guessed = False
    if gender is None and sal_gender:
        gender = sal_gender
        auto_fixes.append(f"Gender from salutation → {gender}")
    elif gender is None:
        guessed = _infer_gender_from_first_name(cleaned_name)
        if guessed:
            gender = guessed
            gender_guessed = True
            auto_fixes.append(f"Gender AI-suggested → {gender} (please verify)")

    confidence = "high"
    if (ocr_conf is not None and ocr_conf < 0.85) or gender_guessed or age is None or gender is None:
        confidence = "verify"

    return {
        "name": cleaned_name,
        "age": age or 0,
        "gender": gender,
        "meal": meal,
        "seat": seat,
        "confidence": confidence,
        "ocrScore": round(ocr_conf * 100) if ocr_conf is not None else None,
        "autoFixes": auto_fixes,
        "rawSource": raw[:120],
    }


def _try_parse_id_card_block(lines: list[tuple[str, float]]) -> dict[str, Any] | None:
    """Detect Aadhaar / PAN / Passport / Voter ID card OCR text and extract ONLY Name, Age (from DOB), Gender."""
    full_text = "\n".join(t for t, _ in lines)
    lower = full_text.lower()
    is_id_card = bool(
        re.search(
            r"government\s+of\s+india|unique\s+identification|aadhaar|income\s+tax\s+department|permanent\s+account|election\s+commission|passport|driving\s+licen",
            lower,
        )
    )
    if not is_id_card:
        return None

    avg_conf = sum(c for _, c in lines) / max(1, len(lines))
    age: int | None = None
    gender: str | None = None
    dob_line_idx = -1

    for idx, (txt, _) in enumerate(lines):
        if age is None:
            dm = _DOB_RE.search(txt)
            if dm:
                age = _dob_to_age(int(dm.group(1)), int(dm.group(2)), int(dm.group(3)))
                dob_line_idx = idx
            else:
                ym = _YOB_RE.search(txt)
                if ym:
                    age = _yob_to_age(int(ym.group(1)))
                    dob_line_idx = idx
        if gender is None:
            gm = re.search(r"\b(male|female|transgender)\b", txt, re.IGNORECASE)
            if gm:
                gender = normalize_gender_group(gm.group(1))

    # Candidate name: line right above DOB (common in Aadhaar/PAN) or first clean alphabetic line after header
    ignore_re = re.compile(
        r"government|india|unique|identification|authority|aadhaar|income\s*tax|department|permanent|account|number|card|signature|father|dob|birth|male|female|address|help@|www\.|uidai|enrolment|download|issue",
        re.IGNORECASE,
    )
    candidate_name = ""
    search_order = (
        list(range(max(0, dob_line_idx - 2), dob_line_idx)) + list(range(len(lines)))
        if dob_line_idx > 0
        else list(range(len(lines)))
    )
    for idx in search_order:
        txt = _AADHAAR_NUM_RE.sub("", _PAN_NUM_RE.sub("", lines[idx][0])).strip()
        if ignore_re.search(txt):
            continue
        # Only English alphabet + spaces, 2-4 words
        clean_alpha = re.sub(r"[^A-Za-z\s]", " ", txt)
        clean_alpha = re.sub(r"\s+", " ", clean_alpha).strip()
        words = [w for w in clean_alpha.split(" ") if len(w) >= 2]
        if 1 <= len(words) <= 4 and len(clean_alpha) >= 4:
            candidate_name = clean_alpha
            break

    if not candidate_name:
        return None

    cleaned_name, fix_note = clean_and_shorten_irctc_name(candidate_name)
    if gender is None:
        gender = _infer_gender_from_first_name(cleaned_name)

    fixes = ["Extracted from ID Card (ID number ignored for privacy)"]
    if fix_note:
        fixes.append(f"Name: {fix_note}")

    return {
        "name": cleaned_name,
        "age": age or 0,
        "gender": gender,
        "meal": None,
        "seat": None,
        "confidence": "verify" if (avg_conf < 0.88 or not age or not gender) else "high",
        "ocrScore": round(avg_conf * 100),
        "autoFixes": fixes,
        "rawSource": "ID Card Photo",
    }


def _reconstruct_ocr_lines(ocr_result: list[Any]) -> list[tuple[str, float]]:
    """Cluster RapidOCR bounding boxes into horizontal table rows by Y-midpoint."""
    boxes: list[tuple[float, float, float, str, float]] = []
    for item in ocr_result or []:
        if not item or len(item) < 3:
            continue
        pts, text, score = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
        if not text:
            continue
        ys = [p[1] for p in pts]
        xs = [p[0] for p in pts]
        y_mid = (min(ys) + max(ys)) / 2.0
        h = max(12.0, max(ys) - min(ys))
        boxes.append((y_mid, min(xs), h, text, score))

    if not boxes:
        return []

    boxes.sort(key=lambda b: (b[0], b[1]))
    grouped: list[list[tuple[float, float, float, str, float]]] = []
    for b in boxes:
        placed = False
        for row in grouped:
            row_y = sum(r[0] for r in row) / len(row)
            row_h = sum(r[2] for r in row) / len(row)
            if abs(b[0] - row_y) <= max(12.0, row_h * 0.65):
                row.append(b)
                placed = True
                break
        if not placed:
            grouped.append([b])

    lines: list[tuple[str, float]] = []
    for row in grouped:
        row.sort(key=lambda r: r[1])
        line_text = "  ".join(r[3] for r in row)
        avg_score = sum(r[4] for r in row) / len(row)
        lines.append((line_text, avg_score))
    return lines


def _run_ocr_on_image_bytes(img_bytes: bytes) -> tuple[list[tuple[str, float]], str | None]:
    caps = get_group_extractor_capabilities()
    if not caps["screenshotOcrReady"]:
        return [], (
            "Screenshot/Image OCR engine abhi server par installed nahi hai. "
            f"VPS par run karein: `{caps['installCommand']}`"
        )
    try:
        import numpy as np  # type: ignore
        from PIL import Image, ImageOps  # type: ignore

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        # Auto-detect Dark-Mode screenshots (WhatsApp/App dark mode) -> invert for crisp OCR!
        gray = img.convert("L")
        mean_luma = float(np.asarray(gray).mean())
        if mean_luma < 115.0:
            img = ImageOps.invert(img)
        img = ImageOps.autocontrast(img)

        # Upscale small screenshots gently so tiny table text reads cleanly
        w, h = img.size
        if max(w, h) < 1200:
            scale = min(2.0, 1400.0 / max(1, max(w, h)))
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        elif max(w, h) > 2600:
            scale = 2400.0 / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

        ocr = _get_rapid_ocr()
        if ocr is None:
            return [], "RapidOCR initialization failed on server."

        res, _ = ocr(np.asarray(img))
        return _reconstruct_ocr_lines(res or []), None
    except Exception as exc:
        logger.warning("Image OCR error: %s", exc)
        return [], f"Image read failed: {exc}"


def extract_from_2d_grid(rows: list[list[Any]], source_label: str = "Excel") -> dict[str, Any]:
    """Any-Format Excel / CSV / PDF-Table Auto-Mapper (auto header-row detection + fuzzy columns)."""
    clean_rows = [
        [str(c if c is not None else "").strip() for c in r]
        for r in rows
        if isinstance(r, list) and any(str(c if c is not None else "").strip() for c in r)
    ]
    if not clean_rows:
        return {"passengers": [], "detectedMobile": None, "detectedGroupName": None, "columnMapping": {}}

    detected_mobile: str | None = None
    detected_group_name: str | None = None

    # Scan top 5 rows for title / mobile / header row
    header_idx = -1
    col_map: dict[str, int] = {}

    def _classify_header_cell(cell: str) -> str | None:
        h = re.sub(r"[^a-z0-9\s/]", "", cell.lower()).strip()
        if not h:
            return None
        if re.search(r"\b(age\s*/\s*sex|age\s*/\s*gender|age\s+sex|age\s+gender)\b", h):
            return "age_gender"
        if re.search(r"\b(passenger\s*name|pax\s*name|full\s*name|first\s*name|traveller|traveler|guest\s*name|name)\b", h):
            return "name"
        if re.search(r"\b(dob|date\s*of\s*birth|birth\s*date|yob)\b", h):
            return "dob"
        if re.search(r"\b(age|yrs|years)\b", h):
            return "age"
        if re.search(r"\b(gender|sex|m/f|m\s*f)\b", h):
            return "gender"
        if re.search(r"\b(meal|food|catering|diet|veg)\b", h):
            return "meal"
        if re.search(r"\b(seat|berth|preference|pref|choice)\b", h):
            return "seat"
        if re.search(r"\b(mobile|phone|contact|whatsapp)\b", h):
            return "mobile"
        return None

    for idx, row in enumerate(clean_rows[:6]):
        row_joined = " ".join(c for c in row if c)
        if not detected_mobile:
            mm = _MOBILE_RE.search(row_joined)
            if mm:
                detected_mobile = mm.group(1)
        cand_map: dict[str, int] = {}
        for col_i, cell in enumerate(row):
            field = _classify_header_cell(cell)
            if field and field not in cand_map:
                cand_map[field] = col_i
        if "name" in cand_map and (
            "age" in cand_map or "dob" in cand_map or "age_gender" in cand_map or "gender" in cand_map
        ):
            header_idx = idx
            col_map = cand_map
            break
        elif idx == 0 and len([c for c in row if c]) == 1 and len(row_joined) <= 60:
            detected_group_name = row_joined

    passengers: list[dict[str, Any]] = []

    if header_idx >= 0:
        data_rows = clean_rows[header_idx + 1 :]
        for r in data_rows:
            if not any(r):
                continue
            get_col = lambda k: r[col_map[k]] if k in col_map and col_map[k] < len(r) else ""
            raw_name = get_col("name")
            if not raw_name or re.match(r"^(?:total|grand\s*total|count|s\.?no)\b", raw_name.lower()):
                continue

            if not detected_mobile and "mobile" in col_map:
                mm = _MOBILE_RE.search(get_col("mobile"))
                if mm:
                    detected_mobile = mm.group(1)

            age: int | None = None
            gender: str | None = None
            if "age_gender" in col_map:
                ag = get_col("age_gender")
                age = _parse_age_value(ag)
                gm = re.search(r"(male|female|trans|m|f|t)", ag, re.IGNORECASE)
                if gm:
                    gender = normalize_gender_group(gm.group(1))
            if age is None and "age" in col_map:
                age = _parse_age_value(get_col("age"))
            if age is None and "dob" in col_map:
                age = _parse_age_value(get_col("dob"))
            if gender is None and "gender" in col_map:
                gender = normalize_gender_group(get_col("gender"))

            meal = normalize_meal_group(get_col("meal")) if "meal" in col_map else None
            seat = normalize_seat_group(get_col("seat")) if "seat" in col_map else None

            sal_g = (
                "Female"
                if re.match(r"^(?:mrs|ms|miss|smt|kumari|km)\.?\s+", raw_name, re.IGNORECASE)
                else "Male"
                if re.match(r"^(?:mr|shri|shree|master)\.?\s+", raw_name, re.IGNORECASE)
                else None
            )
            cleaned_name, fix_note = clean_and_shorten_irctc_name(raw_name)
            if not cleaned_name:
                continue

            fixes: list[str] = []
            if fix_note:
                fixes.append(f"Name: '{raw_name}' → '{cleaned_name}' ({fix_note})")
            g_guessed = False
            if gender is None and sal_g:
                gender = sal_g
                fixes.append(f"Gender from salutation → {gender}")
            elif gender is None:
                g_hint = _infer_gender_from_first_name(cleaned_name)
                if g_hint:
                    gender = g_hint
                    g_guessed = True
                    fixes.append(f"Gender AI-suggested → {gender} (verify)")

            passengers.append(
                {
                    "name": cleaned_name,
                    "age": age or 0,
                    "gender": gender,
                    "meal": meal,
                    "seat": seat,
                    "confidence": "verify" if (g_guessed or not age or not gender) else "high",
                    "ocrScore": None,
                    "autoFixes": fixes,
                    "rawSource": f"{source_label} Row",
                }
            )
    else:
        # Fallback: treat each row as unstructured space-joined text line!
        for r in clean_rows:
            joined = " ".join(c for c in r if c)
            parsed = _parse_single_text_line(joined)
            if parsed:
                passengers.append(parsed)

    pretty_map = {k: f"Col {chr(65 + v)}" for k, v in col_map.items()}
    return {
        "passengers": passengers,
        "detectedMobile": detected_mobile,
        "detectedGroupName": detected_group_name,
        "columnMapping": pretty_map,
    }


def _enrich_extraction_response(
    passengers: list[dict[str, Any]],
    *,
    source_summary: str,
    detected_mobile: str | None = None,
    detected_group_name: str | None = None,
    detected_gst: dict[str, Any] | None = None,
    column_mapping: dict[str, str] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Attach IRCTC validation errors, duplicate indices, infants, children, seniors & 6/4-pax batch plan."""
    warnings_out = list(warnings or [])
    seen_dup: dict[tuple[str, int], int] = {}
    duplicate_indices: list[int] = []
    infant_indices: list[int] = []
    child_indices: list[int] = []
    senior_indices: list[int] = []
    total_auto_fixes = 0

    enriched: list[dict[str, Any]] = []
    for idx, p in enumerate(passengers):
        age = int(p.get("age") or 0)
        gender = p.get("gender")
        name = str(p.get("name") or "").strip()
        row_errors = validate_group_passenger(p)
        auto_fixes = list(p.get("autoFixes") or [])
        total_auto_fixes += len(auto_fixes)

        is_infant = 0 < age <= 4
        is_child = 5 <= age <= 11
        is_senior = (gender == "Female" and age >= 58) or (gender != "Female" and age >= 60)

        if is_infant:
            infant_indices.append(idx)
        elif is_child:
            child_indices.append(idx)
        if is_senior:
            senior_indices.append(idx)

        dup_key = (name.lower(), age)
        is_dup = False
        if name and age > 0:
            if dup_key in seen_dup:
                is_dup = True
                duplicate_indices.append(idx)
            else:
                seen_dup[dup_key] = idx

        enriched.append(
            {
                "name": name,
                "age": age,
                "gender": gender,
                "meal": p.get("meal"),
                "seat": p.get("seat"),
                "confidence": p.get("confidence") or ("verify" if row_errors else "high"),
                "ocrScore": p.get("ocrScore"),
                "autoFixes": auto_fixes,
                "errors": row_errors,
                "isDuplicate": is_dup,
                "isInfant": is_infant,
                "isChild": is_child,
                "isSenior": is_senior,
            }
        )

    adult_count = max(0, len(enriched) - len(infant_indices))
    gn_batches: list[int] = []
    rem = adult_count
    while rem > 0:
        gn_batches.append(min(6, rem))
        rem -= min(6, rem)

    tq_batches: list[int] = []
    rem_t = adult_count
    while rem_t > 0:
        tq_batches.append(min(4, rem_t))
        rem_t -= min(4, rem_t)

    error_rows_count = sum(1 for r in enriched if r["errors"])

    return {
        "passengers": enriched,
        "summary": {
            "totalExtracted": len(enriched),
            "validCount": len(enriched) - error_rows_count,
            "errorRowsCount": error_rows_count,
            "autoFixesApplied": total_auto_fixes,
            "duplicatesCount": len(duplicate_indices),
            "infantsCount": len(infant_indices),
            "childrenCount": len(child_indices),
            "seniorsCount": len(senior_indices),
            "gnBatchPlan": gn_batches,
            "tatkalBatchPlan": tq_batches,
        },
        "detectedMobile": detected_mobile,
        "detectedGroupName": detected_group_name,
        "detectedGst": detected_gst,
        "columnMapping": column_mapping or {},
        "sourceSummary": source_summary,
        "warnings": warnings_out,
        "capabilities": get_group_extractor_capabilities(),
    }


def extract_group_from_text_or_grid(
    *,
    raw_text: str | None = None,
    grid_rows: list[list[Any]] | None = None,
    file_name: str | None = None,
) -> dict[str, Any]:
    """Extract passengers from unstructured WhatsApp/text paste OR any-format Excel/CSV 2D grid."""
    warnings: list[str] = []
    detected_mobile: str | None = None
    detected_group_name: str | None = None
    detected_gst: dict[str, Any] | None = None
    column_mapping: dict[str, str] = {}
    passengers: list[dict[str, Any]] = []

    if file_name:
        stem = re.sub(r"\.[^.]+$", "", file_name)
        stem = re.sub(r"[_\-]+", " ", stem).strip()
        if stem and stem.lower() not in {"passenger sample", "passengers", "sheet1", "book1", "download", "image", "screenshot"}:
            detected_group_name = " ".join(w.capitalize() for w in stem.split())[:48]

    if grid_rows and len(grid_rows) > 0:
        grid_res = extract_from_2d_grid(grid_rows, source_label=file_name or "Excel")
        passengers.extend(grid_res["passengers"])
        detected_mobile = grid_res["detectedMobile"] or detected_mobile
        detected_group_name = grid_res["detectedGroupName"] or detected_group_name
        column_mapping = grid_res["columnMapping"]

    if raw_text and raw_text.strip():
        text = raw_text.strip()
        gst_obj, cleaned_after_gst = extract_gst_details(text)
        if gst_obj:
            detected_gst = gst_obj
            text = cleaned_after_gst

        mob_m = _MOBILE_RE.search(text)
        if mob_m and not detected_mobile:
            detected_mobile = mob_m.group(1)

        # Check if CSV/TSV style text pasted
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines and not detected_group_name:
            first_ln = lines[0]
            if (
                not re.search(r"\b\d{1,2}\s*[/\- ]?\s*[mft]\b", first_ln, re.IGNORECASE)
                and not _MOBILE_RE.search(first_ln)
                and 4 <= len(first_ln) <= 50
                and re.search(r"\b(group|wedding|tour|trip|family|office|team|yatra|school|corporate|booking)\b", first_ln, re.IGNORECASE)
            ):
                detected_group_name = re.sub(r"[^A-Za-z0-9\s\-]", "", first_ln).strip()[:48]

        # If pasted text looks like a TSV/CSV table with header row, use grid mapper
        delim = "\t" if any("\t" in ln for ln in lines[:3]) else ("," if sum(ln.count(",") for ln in lines[:3]) >= 4 else None)
        if delim and len(lines) >= 2 and re.search(r"\b(name|passenger|age|gender|sex)\b", lines[0], re.IGNORECASE):
            reader = csv.reader(io.StringIO(text), delimiter=delim)
            csv_res = extract_from_2d_grid(list(reader), source_label="Pasted Table")
            if csv_res["passengers"]:
                passengers.extend(csv_res["passengers"])
                column_mapping.update(csv_res["columnMapping"])
        else:
            for ln in lines:
                parsed = _parse_single_text_line(ln)
                if parsed:
                    passengers.append(parsed)

    if not passengers:
        warnings.append(
            "Koi valid passenger row detect nahi hui — kripya check karein ki har line me Name + Age + Gender (e.g. 'Rohit Sharma 32 M LB') likha ho."
        )

    return _enrich_extraction_response(
        passengers,
        source_summary=file_name or ("Excel/Table Smart Import" if grid_rows else "WhatsApp / Unstructured Text"),
        detected_mobile=detected_mobile,
        detected_group_name=detected_group_name,
        detected_gst=detected_gst,
        column_mapping=column_mapping,
        warnings=warnings,
    )


def extract_group_from_files(files: list[dict[str, Any]]) -> dict[str, Any]:
    """Process up to 6 uploaded files (PDF, PNG/JPG/WEBP screenshots, ID photos, CSV) in RAM only."""
    all_passengers: list[dict[str, Any]] = []
    warnings: list[str] = []
    detected_mobile: str | None = None
    detected_group_name: str | None = None
    detected_gst: dict[str, Any] | None = None
    column_mapping: dict[str, str] = {}
    processed_names: list[str] = []

    for f in files[:6]:
        fname = str(f.get("fileName") or "file").strip()
        mime = str(f.get("mimeType") or "").lower()
        b64 = str(f.get("dataBase64") or "").strip()
        if not b64:
            continue
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64)
        except Exception:
            warnings.append(f"{fname}: Invalid file encoding.")
            continue

        if len(raw_bytes) > MAX_FILE_BYTES:
            warnings.append(f"{fname}: File 5 MB limit se badi hai — skip ki gayi.")
            continue

        processed_names.append(fname)
        ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""

        if not detected_group_name:
            stem = re.sub(r"\.[^.]+$", "", fname)
            stem = re.sub(r"[_\-]+", " ", stem).strip()
            if stem and not re.match(r"^(?:img|image|screenshot|whatsapp|photo|scan|document|file|paste)\b", stem, re.IGNORECASE):
                detected_group_name = " ".join(w.capitalize() for w in stem.split())[:48]

        # 1. Plain CSV / TXT
        if ext in {"csv", "txt"} or "text/" in mime:
            txt = raw_bytes.decode("utf-8", errors="ignore")
            sub = extract_group_from_text_or_grid(raw_text=txt, file_name=fname)
            all_passengers.extend(sub["passengers"])
            detected_mobile = detected_mobile or sub["detectedMobile"]
            detected_gst = detected_gst or sub["detectedGst"]
            column_mapping.update(sub["columnMapping"])
            continue

        # 2. PDF (Digital first via pdfplumber/PyMuPDF -> Scanned OCR fallback!)
        if ext == "pdf" or "pdf" in mime:
            caps = get_group_extractor_capabilities()
            if not caps["pdfReady"]:
                warnings.append(
                    f"{fname}: PDF reader server par installed nahi hai. VPS par run karein: `{caps['installCommand']}`"
                )
                continue

            pdf_extracted_any = False
            # 2a. Try pdfplumber tables + text
            if caps["packages"]["pdfplumber"]:
                try:
                    import pdfplumber  # type: ignore

                    with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                        for page in pdf.pages[:MAX_PDF_PAGES]:
                            tables = page.extract_tables() or []
                            for tbl in tables:
                                g_res = extract_from_2d_grid(tbl, source_label=fname)
                                if g_res["passengers"]:
                                    all_passengers.extend(g_res["passengers"])
                                    detected_mobile = detected_mobile or g_res["detectedMobile"]
                                    column_mapping.update(g_res["columnMapping"])
                                    pdf_extracted_any = True
                            if not pdf_extracted_any:
                                p_txt = page.extract_text() or ""
                                if p_txt.strip():
                                    t_res = extract_group_from_text_or_grid(raw_text=p_txt, file_name=fname)
                                    if t_res["passengers"]:
                                        all_passengers.extend(t_res["passengers"])
                                        detected_mobile = detected_mobile or t_res["detectedMobile"]
                                        detected_gst = detected_gst or t_res["detectedGst"]
                                        pdf_extracted_any = True
                except Exception as exc:
                    logger.warning("pdfplumber failed on %s: %s", fname, exc)

            # 2b. Fallback: PyMuPDF text OR scanned-page OCR
            if not pdf_extracted_any and caps["packages"]["pymupdf"]:
                try:
                    import fitz  # type: ignore

                    doc = fitz.open(stream=raw_bytes, filetype="pdf")
                    for p_idx in range(min(MAX_PDF_PAGES, len(doc))):
                        page = doc[p_idx]
                        p_txt = (page.get_text("text") or "").strip()
                        if len(p_txt) >= 15:
                            t_res = extract_group_from_text_or_grid(raw_text=p_txt, file_name=fname)
                            if t_res["passengers"]:
                                all_passengers.extend(t_res["passengers"])
                                detected_mobile = detected_mobile or t_res["detectedMobile"]
                                detected_gst = detected_gst or t_res["detectedGst"]
                                pdf_extracted_any = True
                                continue
                        # Scanned PDF page -> render PNG in RAM -> RapidOCR
                        if caps["screenshotOcrReady"]:
                            pix = page.get_pixmap(dpi=180)
                            ocr_lines, ocr_err = _run_ocr_on_image_bytes(pix.tobytes("png"))
                            if ocr_err:
                                warnings.append(f"{fname} (Page {p_idx + 1}): {ocr_err}")
                            elif ocr_lines:
                                id_pax = _try_parse_id_card_block(ocr_lines)
                                if id_pax:
                                    all_passengers.append(id_pax)
                                    pdf_extracted_any = True
                                else:
                                    for ln, conf in ocr_lines:
                                        mm = _MOBILE_RE.search(ln)
                                        if mm and not detected_mobile:
                                            detected_mobile = mm.group(1)
                                        parsed = _parse_single_text_line(ln, ocr_conf=conf)
                                        if parsed:
                                            all_passengers.append(parsed)
                                            pdf_extracted_any = True
                    doc.close()
                except Exception as exc:
                    logger.warning("PyMuPDF failed on %s: %s", fname, exc)
                    warnings.append(f"{fname}: PDF parse error — {exc}")

            if not pdf_extracted_any and not any(fname in w for w in warnings):
                warnings.append(
                    f"{fname}: Scanned PDF ya empty table mila — agar OCR chahiye to `{caps['installCommand']}` install karein."
                )
            continue

        # 3. Screenshot / Photo / ID Card (PNG / JPG / JPEG / WEBP)
        if ext in {"png", "jpg", "jpeg", "webp", "bmp"} or "image/" in mime:
            ocr_lines, ocr_err = _run_ocr_on_image_bytes(raw_bytes)
            if ocr_err:
                warnings.append(f"{fname}: {ocr_err}")
                continue
            if not ocr_lines:
                warnings.append(f"{fname}: Image me readable text nahi mila — clear screenshot upload karein.")
                continue

            full_ocr_txt = "\n".join(t for t, _ in ocr_lines)
            if not detected_gst:
                gst_hit, _ = extract_gst_details(full_ocr_txt)
                if gst_hit:
                    detected_gst = gst_hit
            if not detected_mobile:
                mm = _MOBILE_RE.search(full_ocr_txt)
                if mm:
                    detected_mobile = mm.group(1)

            # Check if this image is an Aadhaar / PAN / Passport / DL ID Card first!
            id_pax = _try_parse_id_card_block(ocr_lines)
            if id_pax:
                all_passengers.append(id_pax)
                continue

            # Otherwise parse each reconstructed row (WhatsApp list, Excel screenshot, Old IRCTC ticket!)
            found_in_img = 0
            for ln, conf in ocr_lines:
                parsed = _parse_single_text_line(ln, ocr_conf=conf)
                if parsed:
                    all_passengers.append(parsed)
                    found_in_img += 1

            if found_in_img == 0:
                warnings.append(
                    f"{fname}: Text read hua lekin passenger row (Name + Age + Gender) match nahi hui."
                )
            continue

        warnings.append(f"{fname}: Unsupported file format (.{ext}).")

    return _enrich_extraction_response(
        all_passengers,
        source_summary=", ".join(processed_names[:3]) + (f" +{len(processed_names) - 3} more" if len(processed_names) > 3 else ""),
        detected_mobile=detected_mobile,
        detected_group_name=detected_group_name,
        detected_gst=detected_gst,
        column_mapping=column_mapping,
        warnings=warnings,
    )


def apply_group_bulk_command(
    command: str,
    passengers: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute 1-sentence Hinglish/English bulk edits on the extracted passenger table."""
    cmd = (command or "").strip()
    lower = cmd.lower()
    rows = [dict(p) for p in passengers]
    actions_taken: list[str] = []

    if not cmd:
        return {
            "passengers": _enrich_extraction_response(rows, source_summary="Bulk Edit")["passengers"],
            "summary": _enrich_extraction_response(rows, source_summary="Bulk Edit")["summary"],
            "reply": "Koi command likhein jaise `60+ sabko LB de do`, `sabko veg kar do`, ya `duplicates hata do`.",
        }

    # 1. Remove duplicates
    if re.search(r"\b(?:dup|duplicate|duplicates)\b.*\b(?:hata|remove|delete|clear|clean)\b|\b(?:remove|delete|clean)\s+duplicates?\b", lower):
        seen: set[tuple[str, int]] = set()
        kept: list[dict[str, Any]] = []
        removed = 0
        for r in rows:
            key = (str(r.get("name") or "").strip().lower(), int(r.get("age") or 0))
            if key[0] and key in seen:
                removed += 1
                continue
            seen.add(key)
            kept.append(r)
        rows = kept
        actions_taken.append(f"{removed} duplicate row(s) removed")

    # 2. Remove infants (0-4 yrs) from adult list
    if re.search(r"\b(?:infant|infants|bacche|baby|0\s*[-to]+\s*4)\b.*\b(?:hata|remove|delete|alag|separate)\b|\b(?:remove|separate)\s+infants?\b", lower):
        before = len(rows)
        rows = [r for r in rows if not (0 < int(r.get("age") or 0) <= 4)]
        actions_taken.append(f"{before - len(rows)} infant(s) removed from adult list")

    # 3. Delete specific row numbers ("row 3 hata do", "delete row 2, 5")
    del_m = re.search(r"\b(?:row|sr|no\.?)\s*([\d,\s&]+)\s*(?:hata|remove|delete)\b|\b(?:delete|remove|hatao)\s*(?:row|sr)\s*([\d,\s&]+)", lower)
    if del_m:
        nums_str = del_m.group(1) or del_m.group(2) or ""
        del_idxs = {int(n) - 1 for n in re.findall(r"\d+", nums_str) if int(n) >= 1}
        if del_idxs:
            before = len(rows)
            rows = [r for i, r in enumerate(rows) if i not in del_idxs]
            actions_taken.append(f"Removed {before - len(rows)} row(s)")

    # 4. Auto-fix all names (salutations + 16 chars + proper case + gender guess)
    if re.search(r"\b(?:auto\s*fix|fix\s*all|naam\s*short|16\s*char|clean\s*all|sab\s*thik|sab\s*sahi)\b", lower):
        fixed_cnt = 0
        for r in rows:
            old_n = str(r.get("name") or "")
            new_n, note = clean_and_shorten_irctc_name(old_n)
            if new_n and new_n != old_n:
                r["name"] = new_n
                r["autoFixes"] = [*list(r.get("autoFixes") or []), f"Auto-fixed: '{old_n}' → '{new_n}'"]
                fixed_cnt += 1
            if not r.get("gender"):
                gh = _infer_gender_from_first_name(r.get("name") or "")
                if gh:
                    r["gender"] = gh
                    fixed_cnt += 1
        actions_taken.append(f"Auto-fixed {fixed_cnt} field(s) to IRCTC rules")

    def _seat_in_cmd(s: str) -> str | None:
        if re.search(r"\b(?:side\s*lower|sl)\b", s):
            return "SL"
        if re.search(r"\b(?:side\s*upper|su)\b", s):
            return "SU"
        if re.search(r"\b(?:lower|lwr|lb|niche|neeche)\b", s):
            return "LB"
        if re.search(r"\b(?:middle|mid|mb)\b", s):
            return "MB"
        if re.search(r"\b(?:upper|upr|ub|up)\b", s):
            return "UP"
        if re.search(r"\b(?:window|ws)\b", s):
            return "WS"
        return None

    def _meal_in_cmd(s: str) -> str | None:
        if re.search(r"\b(?:no\s*food|no\s*meal|food\s*hata|khana\s*hata|bina\s*khana|without\s*food)\b", s):
            return "D"
        if re.search(r"\b(?:non[\s\-]?veg)\b", s):
            return "N"
        if re.search(r"\bjain\b", s):
            return "J"
        if re.search(r"\b(?:veg|vegetarian|shakahari)\b", s):
            return "V"
        return None

    # 5. Assign Lower Berth to Seniors ("60+ sabko LB de do", "seniors ko lower berth")
    if re.search(r"(?:\b(?:senior|seniors|bujurg|elderly)\b|\b(?:60|58)\s*\+)", lower) and re.search(
        r"\b(?:lb|lower|berth|seat)\b", lower
    ):
        seat_code = _seat_in_cmd(lower) or "LB"
        cnt = 0
        for r in rows:
            age = int(r.get("age") or 0)
            g = r.get("gender")
            if (g == "Female" and age >= 58) or age >= 60:
                r["seat"] = seat_code
                cnt += 1
        actions_taken.append(f"Set {seat_code} for {cnt} senior citizen(s)")
    # 6. Bulk Seat/Berth for ALL ("sabko lower berth", "berth clear karo")
    elif re.search(r"\b(?:sabko|sabka|all|everyone|everybody)\b", lower) and re.search(
        r"\b(?:lb|mb|up|ub|sl|su|ws|lower|upper|middle|side\s*lower|side\s*upper|window|berth|seat)\b", lower
    ):
        if re.search(r"\b(?:clear|hata|remove|none)\b", lower):
            for r in rows:
                r["seat"] = None
            actions_taken.append(f"Cleared seat preference for all {len(rows)} rows")
        else:
            seat_code = _seat_in_cmd(lower)
            if seat_code:
                for r in rows:
                    r["seat"] = seat_code
                actions_taken.append(f"Set seat={seat_code} for all {len(rows)} passengers")

    # 7. Bulk Meal for ALL ("sabko veg kar do", "sabka food hata do", "no food")
    if re.search(
        r"\b(?:veg|non[\s\-]?veg|jain|no\s*food|no\s*meal|food\s*hata|khana\s*hata|meal\s*clear|bina\s*khana)\b",
        lower,
    ) and not re.search(r"\badd\b", lower):
        if re.search(r"\b(?:meal\s*clear|food\s*clear)\b", lower):
            for r in rows:
                r["meal"] = None
            actions_taken.append(f"Cleared meal for all {len(rows)} rows")
        else:
            meal_code = _meal_in_cmd(lower)
            if meal_code:
                for r in rows:
                    r["meal"] = meal_code
                actions_taken.append(f"Set meal={meal_code} for all {len(rows)} passengers")

    # 8. Add passenger inline ("Neha Verma 26 F SL add karo")
    is_bulk_verb = bool(
        re.search(r"\b(?:sabko|sabka|all|everyone|duplicates?|infants?|clear|hata|delete|remove|auto\s*fix)\b", lower)
    )
    if (not actions_taken and not is_bulk_verb) or re.search(r"\b(?:add|jodo|daal|shamil)\b", lower):
        clean_add = re.sub(r"\b(?:add|jodo|daal\s*do|shamil\s*karo|karo|kro|krdo|please)\b", " ", cmd, flags=re.IGNORECASE)
        added = 0
        for ln in clean_add.splitlines():
            p = _parse_single_text_line(ln)
            if p:
                rows.append(p)
                added += 1
        if added > 0:
            actions_taken.append(f"Added {added} new passenger(s)")

    enriched = _enrich_extraction_response(rows, source_summary="AI Bulk Command")
    reply = (
        f"Done! {', '.join(actions_taken)}."
        if actions_taken
        else "Ye command clearly samajh nahi aayi — try karein: `60+ sabko LB de do`, `sabko veg kar do`, `duplicates hata do`, ya `Neha Verma 26 F SL add karo`."
    )
    return {
        **enriched,
        "reply": reply,
        "applied": bool(actions_taken),
    }
