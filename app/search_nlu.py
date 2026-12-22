from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from app.messy_normalizer import (
    extract_bare_sms_station_pair,
    extract_fallback_train_numbers,
    extract_flexible_date_plan,
    extract_gst_details,
    extract_return_date_from_prompt,
    extract_story_reversed_route,
    extract_story_senior_hint,
    normalize_messy_rail_prompt,
)
from app.portable_nlp import (
    PortableDictVectorizer,
    PortableLinearClassifier,
    PortableWordCharVectorizer,
)
from app.station_geo import StationGeoIndex, normalize_text
from app.train_index import (
    TrainNameIndex,
    normalize_train_text,
    strip_train_suffixes,
)


try:
    _IST: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    _IST = timezone(timedelta(hours=5, minutes=30))

VALID_CLASSES = ("1A", "2A", "3A", "3E", "SL", "CC", "EC", "2S", "FC", "EA")
VALID_QUOTAS = ("GN", "TQ", "PT", "LD", "SS", "HP", "DP")
VALID_TIMES = ("ANY", "MORNING", "AFTERNOON", "EVENING", "NIGHT")
VALID_SORTS = ("AVAILABILITY", "FASTEST", "EARLIEST", "CHEAPEST")

_FROM_MARKERS = frozenset({"from", "frm", "se", "से", "पासून", "pasun", "thi", "थी"})
_TO_MARKERS = frozenset({"to", "tak", "tk", "for", "->", "→", "तक", "को", "जाना", "jana", "jaana", "ke", "liye", "ते", "पर्यंत", "te"})
_ROUTE_CONNECTORS = frozenset({"se", "to", "->", "→", "से", "तक", "ते", "पासून", "te"})
_STOP_WORDS = frozenset(
    {
        "train", "trains", "trn", "gadi", "gaadi", "rail", "ticket", "tickets", "tkt",
        "seat", "seats", "class", "classes", "cls", "quota", "book", "booking", "karo", "karna",
        "show", "find", "search", "check", "give", "need", "want", "please", "plz", "pls",
        "dikhao", "dikha", "btao", "batao", "bata", "chahiye", "chaiye", "chahie", "mil", "milegi", "milne",
        "only", "sirf", "bas", "just", "and", "or", "ya", "aur", "with", "in", "on", "at", "of",
        "ki", "ke", "ka", "ko", "me", "mein", "mai", "par", "pe", "wali", "wala", "wale", "hai", "hain", "ho",
        "raha", "rahi", "rahe", "rha", "rhi", "rhe", "bolu", "bolo", "karu", "krdo", "kardo", "kro", "kya", "bhai", "yaar", "sir", "bahut", "customer",
        "ट्रेन", "गाड़ी", "टिकट", "सीट", "चाहिए", "दिखाओ", "बताओ", "सिर्फ", "केवल", "और", "या",
        "की", "के", "का", "को", "में", "पर", "वाली", "वाला", "है", "हैं", "लिए", "जाने", "जाना",
        "from", "frm", "se", "to", "tak", "for", "से", "तक",
        "available", "avail", "avl", "cnf", "confirm", "confirmed", "confiremed", "cnfrm", "confrm",
        "khali", "pakka", "paka", "कन्फर्म", "कन्फ़र्म", "पक्का", "खाली", "उपलब्ध",
        "all", "sab", "sabhi", "waitlist", "wl", "rac",
        "sleeper", "sliper", "sleper", "slpr", "sl", "स्लीपर",
        "ac", "3a", "3ac", "third", "3rd", "3e", "economy", "2a", "2ac", "second", "2nd",
        "1a", "1ac", "first", "1st", "cc", "chair", "car", "ec", "executive", "2s", "sitting", "एसी",
        "tatkal", "tatkl", "tq", "premium", "pt", "ladies", "ld", "senior", "ss", "general", "gn", "तत्काल", "लेडीज",
        "today", "aaj", "aj", "आज",
        "tomorrow", "towmrow", "tommorow", "tomorow", "tommrow", "tmrw", "tmr", "kal", "kl", "कल", "उद्या", "udya",
        "parso", "parson", "prso", "परसों", "परसो", "परवा", "parva", "narso", "tarso", "नरसों",
        "ते", "पासून", "पर्यंत", "गाडी", "तिकीट", "फक्त", "स्लिपर", "कन्फर्म",
        "day", "after", "next", "agla", "agle", "prev", "previous", "pichla", "din", "date", "tarikh", "तारीख",
        "morning", "mrng", "subah", "subha", "savere", "सुबह",
        "afternoon", "dopahar", "dopehar", "दोपहर",
        "evening", "evng", "shaam", "sham", "शाम",
        "night", "nght", "raat", "rat", "overnight", "रात",
        "fast", "fastest", "tez", "tej", "jaldi", "तेज", "जल्दी",
        "cheap", "cheapest", "sasta", "sasti", "lowest", "fare", "kam", "price", "kiraya", "सस्ता", "सस्ती",
        "earliest", "pehle", "pahle", "sabse", "सबसे", "पहले",
        "nearby", "near", "paas", "pas", "alternate", "alternative", "connecting", "connect", "jugaad", "jugad", "split", "change", "pass",
        "नजदीकी", "पास", "कनेक्टिंग",
        "rajdhani", "shatabdi", "vande", "bharat", "duronto", "garib", "rath", "tejas", "humsafar", "sampark", "kranti", "superfast", "express", "mail", "passenger",
        "jan", "january", "feb", "february", "mar", "march", "apr", "april", "may", "jun", "june",
        "jul", "july", "aug", "august", "sep", "sept", "september", "oct", "october", "nov", "november", "dec", "december",
        "mon", "monday", "tue", "tuesday", "wed", "wednesday", "thu", "thursday", "fri", "friday", "sat", "saturday", "sun", "sunday",
        "somwar", "mangalwar", "budhwar", "guruwar", "shukrawar", "shaniwar", "raviwar",
        "सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार",
    }
)

_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "जनवरी": 1, "जानेवारी": 1,
    "feb": 2, "february": 2, "फरवरी": 2, "फेब्रुवारी": 2,
    "mar": 3, "march": 3, "मार्च": 3,
    "apr": 4, "april": 4, "अप्रैल": 4, "एप्रिल": 4,
    "may": 5, "मई": 5, "मे": 5,
    "jun": 6, "june": 6, "जून": 6,
    "jul": 7, "july": 7, "जुलाई": 7, "जुलै": 7,
    "aug": 8, "august": 8, "अगस्त": 8, "ऑगस्ट": 8,
    "sep": 9, "sept": 9, "september": 9, "सितंबर": 9, "सप्टेंबर": 9,
    "oct": 10, "october": 10, "अक्टूबर": 10, "ऑक्टोबर": 10,
    "nov": 11, "november": 11, "नवंबर": 11, "नोव्हेंबर": 11,
    "dec": 12, "december": 12, "दिसंबर": 12, "डिसेंबर": 12,
}

_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0, "mon": 0, "somwar": 0, "somvar": 0, "सोमवार": 0,
    "tuesday": 1, "tue": 1, "mangalwar": 1, "mangalvar": 1, "मंगलवार": 1,
    "wednesday": 2, "wed": 2, "budhwar": 2, "budhvar": 2, "बुधवार": 2,
    "thursday": 3, "thu": 3, "guruwar": 3, "veerwar": 3, "गुरुवार": 3,
    "friday": 4, "fri": 4, "shukrawar": 4, "shukravar": 4, "शुक्रवार": 4,
    "saturday": 5, "sat": 5, "shaniwar": 5, "shanivar": 5, "शनिवार": 5,
    "sunday": 6, "sun": 6, "raviwar": 6, "itwar": 6, "रविवार": 6,
}

_TRAIN_HINTS: tuple[str, ...] = (
    "vande bharat",
    "garib rath",
    "sampark kranti",
    "jan shatabdi",
    "rajdhani",
    "shatabdi",
    "duronto",
    "tejas",
    "humsafar",
    "superfast",
    "double decker",
    "intercity",
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TOKEN_RE = re.compile(r"->|→|[A-Za-z0-9\u0900-\u097F]+(?:[-/][A-Za-z0-9\u0900-\u097F]+)*")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MOBILE_RE = re.compile(r"(?:\+91[\s-]?|0)?\b([6-9]\d{9})\b")
_PASSENGER_RE = re.compile(
    r"\b([A-Za-z]{2,20}(?:[ \t]+[A-Za-z]{2,20}){0,3})[ \t]*[,/\-]?[ \t]*(?:(?:age|umar|umra)[ \t]*[:=-]?[ \t]*)?(\d{1,2})[ \t]*(?:yrs?|yr|years?|saal|y)?[ \t]*[,/\-]?[ \t]*(?:(?:gender|sex)[ \t]*[:=-]?[ \t]*)?(m|f|t|male|female|transgender)\b(?:[ \t]*[,/\-]?[ \t]*(?:(?:berth|seat)[ \t]*[:=-]?[ \t]*)?(side[ \t]*lower|side[ \t]*upper|lower|middle|upper|window|lb|mb|ub|sl|su|ws|nc)\b)?",
    re.IGNORECASE,
)
_NAME_PREFIX_STRIP = frozenset(
    {
        "for", "and", "or", "with", "name", "naam", "nam", "pax", "passenger", "passengers",
        "mr", "mrs", "ms", "miss", "shri", "smt", "ke", "liye", "aur", "ya", "add", "edit",
    }
)
_NAME_SUFFIX_STRIP = frozenset(
    {
        "age", "umar", "umra", "saal", "yr", "yrs", "years", "gender", "sex", "berth", "seat",
        "ka", "ki", "ke", "is", "hai",
    }
)

_BERTH_MAP: dict[str, str] = {
    "lb": "LB", "lower": "LB",
    "mb": "MB", "middle": "MB",
    "ub": "UB", "upper": "UB",
    "sl": "SL", "side lower": "SL", "sidelower": "SL",
    "su": "SU", "side upper": "SU", "sideupper": "SU",
    "ws": "WS", "window": "WS",
    "nc": "NC",
}

_HINGLISH_WORDS = frozenset(
    {
        "se", "kal", "kl", "parso", "parson", "aaj", "aj", "dikhao", "chahiye", "chaiye",
        "ki", "ke", "ka", "me", "mein", "sirf", "raat", "subah", "savere", "dopahar", "shaam", "sham",
        "sasta", "sasti", "tez", "tej", "jaldi", "wapsi", "btao", "batao", "sab", "sabhi", "khali",
        "pakka", "jana", "jaana", "gadi", "gaadi", "wali", "wala", "paas", "jugaad", "jugad", "dilli",
    }
)


_DEVANAGARI_DIGITS_MAP = str.maketrans("०१२३४५६७८९", "0123456789")


def tokenize_prompt(prompt: str) -> list[str]:
    cleaned = prompt.translate(_DEVANAGARI_DIGITS_MAP)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _MOBILE_RE.sub(" ", cleaned)
    return _TOKEN_RE.findall(cleaned)


def detect_prompt_language(prompt: str) -> str:
    if _DEVANAGARI_RE.search(prompt):
        return "hi"
    tokens = {t.lower() for t in tokenize_prompt(prompt)}
    if tokens & _HINGLISH_WORDS:
        return "hinglish"
    return "en"


def _fuzzy_in_set(token: str, vocab: tuple[str, ...], threshold: float = 0.78) -> bool:
    if token in vocab:
        return True
    if len(token) < 4 or _DEVANAGARI_RE.search(token):
        return False
    for word in vocab:
        if abs(len(token) - len(word)) > 2:
            continue
        if SequenceMatcher(None, token, word).ratio() >= threshold:
            return True
    return False


def _token_looks_like_date(tok: str) -> bool:
    low = tok.lower()
    if low in _MONTH_MAP or low in _WEEKDAY_MAP:
        return True
    if low in {"aaj", "today", "kal", "kl", "tomorrow", "tmrw", "tmr", "parso", "parson", "narso", "tarso", "आज", "कल", "परसों", "परसो", "नरसों"}:
        return True
    if re.fullmatch(r"20\d{2}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?", low):
        return True
    return _fuzzy_in_set(low, ("tomorrow", "tommorow", "today", "parso"), 0.72)


def _token_looks_like_class(tok: str) -> bool:
    low = tok.lower()
    if low in {"sl", "sleeper", "3a", "3ac", "3e", "2a", "2ac", "1a", "1ac", "cc", "ec", "2s", "ac", "fc", "ea", "स्लीपर", "एसी"}:
        return True
    return _fuzzy_in_set(low, ("sleeper", "economy", "executive", "sitting"), 0.74)


def _token_looks_like_confirm(tok: str) -> bool:
    low = tok.lower()
    if low in {"available", "avail", "avl", "cnf", "confirm", "confirmed", "khali", "pakka", "कन्फर्म", "कन्फ़र्म", "पक्का", "उपलब्ध", "खाली"}:
        return True
    return _fuzzy_in_set(low, ("available", "confirmed", "confirm"), 0.74)


_TRAIN_SUFFIX_WORDS = frozenset(
    {
        "express", "exp", "ex", "mail", "superfast", "sf", "sup",
        "passenger", "special", "spl", "एक्सप्रेस", "मेल", "सुपरफास्ट",
    }
)


def _token_features(
    tokens: list[str],
    idx: int,
    known_station_tokens: frozenset[str],
    station_codes: frozenset[str],
    known_train_words: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    tok = tokens[idx]
    low = tok.lower()
    n = len(tokens)

    feats: dict[str, Any] = {
        "bias": 1.0,
        "pos_rel": round(idx / max(1, n - 1), 2),
        "is_first": idx == 0,
        "is_last": idx == n - 1,
        "len": min(len(tok), 15),
        "is_digit": tok.isdigit(),
        "is_hi": bool(_DEVANAGARI_RE.search(tok)),
        "is_upper_code": bool(re.fullmatch(r"[A-Z]{2,5}", tok) and tok in station_codes),
        "in_station_vocab": low in known_station_tokens or tok.upper() in station_codes,
        "in_train_vocab": low in known_train_words or normalize_train_text(tok) in known_train_words,
        "is_train_suffix": low in _TRAIN_SUFFIX_WORDS,
        "in_stop_words": low in _STOP_WORDS,
        "is_from_marker": low in _FROM_MARKERS,
        "is_to_marker": low in _TO_MARKERS,
        "is_connector": low in _ROUTE_CONNECTORS,
        "is_date_tok": _token_looks_like_date(tok),
        "is_class_tok": _token_looks_like_class(tok),
        "is_confirm_tok": _token_looks_like_confirm(tok),
        "prefix2": low[:2],
        "suffix2": low[-2:],
    }
    if low in _STOP_WORDS or low in _ROUTE_CONNECTORS or low in _TRAIN_SUFFIX_WORDS:
        feats["word"] = low

    # Check if there is a connector (se/to/->) before or after this token
    conn_positions = [i for i, t in enumerate(tokens) if t.lower() in _ROUTE_CONNECTORS]
    if conn_positions:
        first_conn = conn_positions[0]
        feats["rel_to_first_conn"] = max(-4, min(4, idx - first_conn))
        feats["before_first_conn"] = idx < first_conn
        feats["after_first_conn"] = idx > first_conn
    else:
        feats["no_conn"] = True

    for offset in (-2, -1, 1, 2):
        j = idx + offset
        key = f"o{offset:+d}"
        if 0 <= j < n:
            nt = tokens[j]
            nlow = nt.lower()
            feats[f"{key}_from_m"] = nlow in _FROM_MARKERS
            feats[f"{key}_to_m"] = nlow in _TO_MARKERS
            feats[f"{key}_conn"] = nlow in _ROUTE_CONNECTORS
            feats[f"{key}_stn"] = nlow in known_station_tokens or nt.upper() in station_codes
            feats[f"{key}_trn"] = nlow in known_train_words or nlow in _TRAIN_SUFFIX_WORDS
            feats[f"{key}_trnsuf"] = nlow in _TRAIN_SUFFIX_WORDS
            feats[f"{key}_stop"] = nlow in _STOP_WORDS
            if nlow in _ROUTE_CONNECTORS or nlow in _FROM_MARKERS or nlow in _TO_MARKERS or nlow in _TRAIN_SUFFIX_WORDS or nlow in {"train", "trains", "wali", "wala", "ki", "ke", "ka", "for", "only", "sirf"}:
                feats[f"{key}_word"] = nlow
        else:
            feats[f"{key}_bos_eos"] = True

    return feats


_FULL_ENGLISH_MONTHS: tuple[tuple[str, int], ...] = (
    ("january", 1),
    ("february", 2),
    ("march", 3),
    ("april", 4),
    ("may", 5),
    ("june", 6),
    ("july", 7),
    ("august", 8),
    ("september", 9),
    ("october", 10),
    ("november", 11),
    ("december", 12),
)
_DAY_NUM_RE = re.compile(r"^(\d{1,2})(?:st|nd|rd|th)?$", re.IGNORECASE)


def _extract_day_number(tok: str) -> int | None:
    m = _DAY_NUM_RE.fullmatch(tok)
    if not m:
        return None
    val = int(m.group(1))
    return val if 1 <= val <= 31 else None


def _resolve_month_token(tok: str, *, allow_fuzzy: bool) -> int | None:
    if tok in _MONTH_MAP:
        return _MONTH_MAP[tok]
    if not allow_fuzzy or len(tok) < 4:
        return None
    if _DEVANAGARI_RE.search(tok):
        best_mon: int | None = None
        best_sim = 0.0
        for m_name, m_num in _MONTH_MAP.items():
            if not _DEVANAGARI_RE.search(m_name):
                continue
            sim = SequenceMatcher(None, tok, m_name).ratio()
            if sim > best_sim and sim >= 0.75:
                best_sim = sim
                best_mon = m_num
        return best_mon
    if not tok.isalpha():
        return None
    best_mon = None
    best_sim = 0.0
    for m_name, m_num in _FULL_ENGLISH_MONTHS:
        if len(m_name) < 4:
            continue
        if abs(len(tok) - len(m_name)) > 3:
            continue
        sim = SequenceMatcher(None, tok, m_name).ratio()
        if sim > best_sim and sim >= 0.72:
            best_sim = sim
            best_mon = m_num
    return best_mon


def extract_max_fare(prompt: str) -> int | None:
    """Extract optional budget/max-fare constraint ('under 1500', '₹2000 se kam', 'budget 1200', '1800 tak')."""
    patterns = [
        r"(?:under|below|less\s+than|max(?:\s+fare|\s+price|\s+budget)?|budget|within|upto|up\s+to)\s*(?:₹|rs\.?|inr)?\s*(\d{3,5})\b",
        r"(?:₹|rs\.?|inr)\s*(\d{3,5})\s*(?:se\s+kam|ke\s+(?:andar|neeche|niche)|tak|or\s+less|max)\b",
        r"\b(\d{3,5})\s*(?:rupaye|rupees|rs\.?|₹)?\s*(?:se\s+kam|ke\s+(?:andar|neeche|niche)|tak\s+(?:fare|price|kiraya|budget)|tak\s+ka)\b",
        r"(?:fare|price|kiraya)\s*(?:<=|<|under|below|max)?\s*(?:₹|rs\.?)?\s*(\d{3,5})\b",
    ]
    for pat in patterns:
        m = re.search(pat, prompt, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if 100 <= val <= 25000:
                return val
    return None


def _parse_clock_to_minutes(hour_s: str, min_s: str | None, meridiem: str | None, period_hint: str = "") -> int | None:
    try:
        h = int(hour_s)
        mi = int(min_s) if min_s else 0
    except ValueError:
        return None
    if not (0 <= h <= 24 and 0 <= mi <= 59):
        return None
    mer = (meridiem or "").strip().lower()
    ph = (period_hint or "").strip().lower()
    if mer == "pm" and h < 12:
        h += 12
    elif mer == "am" and h == 12:
        h = 0
    elif not mer and h <= 12:
        if ph in {"raat", "rat", "night", "shaam", "sham", "evening"} and h < 12:
            h += 12
        elif ph in {"dopahar", "afternoon"} and h < 12 and h <= 5:
            h += 12
        elif ph in {"subah", "morning"} and h == 12:
            h = 0
    if h == 24 and mi == 0:
        return 1440
    return h * 60 + mi if 0 <= h <= 23 else None


def extract_departure_time_window(prompt: str) -> tuple[int | None, int | None]:
    """Extract exact departure time constraints in minutes from midnight (0..1440).
    Supports:
      - 'raat 8 baje ke baad', 'after 8 pm', 'after 20:00', '8 pm ke baad'
      - 'before 10 pm', '10 baje se pehle', 'subah 11 se pehle'
      - 'subah 6 se 11 ke beech', 'between 6 am and 11 am', '6pm to 10pm', 'shaam 5 se raat 10'
    """
    after_min: int | None = None
    before_min: int | None = None

    # 1. Range: "between 6 am and 11 am", "subah 6 se 11 ke beech", "6pm to 10pm", "shaam 5 se raat 10"
    m_range = re.search(
        r"(?:between\s+)?(?:(subah|morning|dopahar|afternoon|shaam|sham|evening|raat|rat|night)\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)?\s*(?:se|to|-|and)\s*(?:(subah|morning|dopahar|afternoon|shaam|sham|evening|raat|rat|night)\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)?(?:\s*ke\s*beech|\s*ke\s*bich)?\b",
        prompt,
        re.IGNORECASE,
    )
    if m_range:
        p1, h1, mi1, mer1, p2, h2, mi2, mer2 = m_range.groups()
        # Require at least one explicit time cue (am/pm/baje/period) so we don't confuse "2 to 5" or dates
        if any([p1, p2, mer1, mer2]):
            m1_val = _parse_clock_to_minutes(
                h1, mi1, mer1 if (mer1 or "").lower() in {"am", "pm"} else None, p1 or ""
            )
            m2_val = _parse_clock_to_minutes(
                h2, mi2, mer2 if (mer2 or "").lower() in {"am", "pm"} else None, p2 or p1 or ""
            )
            if m1_val is not None and m2_val is not None:
                return m1_val, m2_val

    # 2. After: "raat 8 baje ke baad", "after 8 pm", "after 20:00", "8pm ke baad"
    m_after_en = re.search(
        r"\bafter\s+(?:(subah|morning|shaam|sham|evening|raat|rat|night)\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)?\b",
        prompt,
        re.IGNORECASE,
    )
    m_after_hi = re.search(
        r"\b(?:(subah|morning|dopahar|afternoon|shaam|sham|evening|raat|rat|night)\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)\s*(?:ke\s+baad|k\s+baad|baad)\b",
        prompt,
        re.IGNORECASE,
    )
    m_a = m_after_en or m_after_hi
    if m_a:
        ph, h_s, mi_s, mer = m_a.groups()
        if ph or mi_s or mer:
            after_min = _parse_clock_to_minutes(h_s, mi_s, mer if mer and mer.lower() in {"am", "pm"} else None, ph or "")

    # 3. Before: "before 10 pm", "10 baje se pehle", "subah 11 se pehle"
    m_before_en = re.search(
        r"\bbefore\s+(?:(subah|morning|shaam|sham|evening|raat|rat|night)\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)?\b",
        prompt,
        re.IGNORECASE,
    )
    m_before_hi = re.search(
        r"\b(?:(subah|morning|dopahar|afternoon|shaam|sham|evening|raat|rat|night)\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)?\s*(?:se\s+(?:pehle|pahle)|tak\s+(?:nikalne|chhootne|departure))\b",
        prompt,
        re.IGNORECASE,
    )
    m_b = m_before_en or m_before_hi
    if m_b:
        ph, h_s, mi_s, mer = m_b.groups()
        if ph or mi_s or mer:
            before_min = _parse_clock_to_minutes(h_s, mi_s, mer if mer and mer.lower() in {"am", "pm"} else None, ph or "")

    return after_min, before_min


def extract_exclude_train_hints(prompt: str) -> list[str]:
    """Extract trains/categories user explicitly wants to EXCLUDE ('rajdhani chhod kar', 'without duronto', 'no shatabdi')."""
    known_cats = (
        "vande bharat", "garib rath", "humsafar", "tejas", "rajdhani",
        "shatabdi", "duronto", "jan shatabdi", "superfast", "special", "sampark kranti",
    )
    excluded: list[str] = []
    low = prompt.lower()
    for cat in known_cats:
        if re.search(
            rf"(?:\b(?:without|except|no|avoid|skip|not|bina)\s+(?:[a-z]+\s+){{0,2}}{re.escape(cat)}\b|\b{re.escape(cat)}(?:\s+(?:aur|and|ya)\s+[a-z]+)?\s+(?:chhod\s*kar|chod\s*kar|chhodke|chodke|mat\s+dikha\w*|nahi\s+chahiye|nhi\s+chahiye|hata\s*kar)\b)",
            low,
        ):
            if cat not in excluded:
                excluded.append(cat)
    # Also support excluding explicit 5-digit train numbers ("without 12952", "12952 chhod kar", "12952 nahi chahiye")
    # Never match conditional availability phrases like "12952 nahi mili to 12954"!
    for m_ex in re.finditer(
        r"(?:\b(?:without|except|no|avoid|skip)\s+(\d{5})\b|\b(\d{5})\s+(?:chhod\s*kar|chod\s*kar|chhodke|mat\s+dikha\w*|nahi\s+(?:chahiye|dikha\w*|lena|book))\b)",
        low,
    ):
        tno = m_ex.group(1) or m_ex.group(2)
        if tno and tno not in excluded:
            excluded.append(tno)
    return excluded


def extract_date_from_prompt(
    prompt: str,
    now_ist: datetime,
    base_date: date | None = None,
) -> tuple[str | None, bool]:
    """Return (YYYY-MM-DD, explicitly_found) with typo & Hindi/Hinglish/Marathi support."""
    today = now_ist.date()
    base = base_date or today
    lower = normalize_text(prompt)
    tokens = tokenize_prompt(prompt)
    low_tokens = [t.lower() for t in tokens]

    # 1. Explicit ISO date YYYY-MM-DD
    iso_m = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", prompt)
    if iso_m:
        try:
            d = date.fromisoformat(iso_m.group(1))
            return (today if d < today else d).isoformat(), True
        except ValueError:
            pass

    # 2. Explicit DD/MM(/YYYY) or DD-MM(-YYYY)
    dm_slash = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](20\d{2}|\d{2}))?\b", prompt)
    if dm_slash:
        day_i = int(dm_slash.group(1))
        mon_i = int(dm_slash.group(2))
        yr_raw = dm_slash.group(3)
        yr_i = int(yr_raw) if yr_raw else today.year
        if yr_i < 100:
            yr_i += 2000
        if 1 <= mon_i <= 12 and 1 <= day_i <= 31:
            try:
                d = date(yr_i, mon_i, day_i)
                if not yr_raw and d < today:
                    d = date(yr_i + 1, mon_i, day_i)
                return (today if d < today else d).isoformat(), True
            except ValueError:
                pass

    # 3. Day + Month ("20 dec", "12 feburay", "12th february", "20 दिसंबर", "dec 20")
    for idx, tok in enumerate(low_tokens):
        prev_day = _extract_day_number(low_tokens[idx - 1]) if idx > 0 else None
        next_day = (
            _extract_day_number(low_tokens[idx + 1])
            if idx + 1 < len(low_tokens)
            else None
        )
        day_i = prev_day or next_day
        if day_i is None:
            continue
        mon_i = _resolve_month_token(tok, allow_fuzzy=True)
        if mon_i is not None:
            try:
                d = date(today.year, mon_i, day_i)
                if d < today:
                    d = date(today.year + 1, mon_i, day_i)
                return d.isoformat(), True
            except ValueError:
                pass

    # 4. Relative Hindi/Marathi/Hinglish/English words (including typos like towmrow, tommorow, tmrw)
    if "day after tomorrow" in lower or any(
        t in {"parso", "parson", "prso", "परसों", "परसो", "परवा", "parva"} for t in low_tokens
    ):
        return (today + timedelta(days=2)).isoformat(), True
    if any(t in {"narso", "tarso", "नरसों"} for t in low_tokens):
        return (today + timedelta(days=3)).isoformat(), True
    if any(t in {"aaj", "aj", "today", "आज"} for t in low_tokens) or any(
        _fuzzy_in_set(t, ("today",), 0.80) for t in low_tokens
    ):
        return today.isoformat(), True
    if (
        any(t in {"kal", "kl", "tomorrow", "tmrw", "tmr", "tomo", "कल", "उद्या", "udya"} for t in low_tokens)
        or any(_fuzzy_in_set(t, ("tomorrow", "tommorow", "tomorow"), 0.70) for t in low_tokens)
    ):
        return (today + timedelta(days=1)).isoformat(), True

    if any(p in lower for p in ("next day", "agla din", "agle din", "+1 day")):
        return (base + timedelta(days=1)).isoformat(), True
    if any(p in lower for p in ("prev day", "previous day", "pichla din", "-1 day")):
        cand = base - timedelta(days=1)
        return (today if cand < today else cand).isoformat(), True

    # 5. "in N days" / "N din baad"
    in_days = re.search(r"\b(?:after|in)\s+(\d{1,2})\s+days?\b|\b(\d{1,2})\s+din\s+baad\b", lower)
    if in_days:
        delta = int(in_days.group(1) or in_days.group(2))
        if 0 <= delta <= 120:
            return (today + timedelta(days=delta)).isoformat(), True

    # 6. Weekday ("monday", "next friday", "agla somwar", "सोमवार")
    for tok in low_tokens:
        if tok in _WEEKDAY_MAP:
            target_wd = _WEEKDAY_MAP[tok]
            diff = (target_wd - today.weekday()) % 7
            if diff == 0:
                diff = 7
            return (today + timedelta(days=diff)).isoformat(), True

    # 7. Day-only phrasing ("30 tarikh", "25 tareekh", "25 ko", "30 तारीख") -> resolve to upcoming day of current/next month
    m_tarikh = re.search(r"\b(\d{1,2})\s*(?:tarikh|tareekh|ko|तारीख)\b", lower)
    if m_tarikh:
        day_i = int(m_tarikh.group(1))
        if 1 <= day_i <= 31:
            yr_i, mon_i = base.year, base.month
            for _ in range(3):
                try:
                    cand = date(yr_i, mon_i, day_i)
                    if cand >= today:
                        return cand.isoformat(), True
                except ValueError:
                    pass
                mon_i += 1
                if mon_i > 12:
                    mon_i = 1
                    yr_i += 1

    return None, False


def extract_classes_from_prompt(prompt: str) -> list[str]:
    lower = normalize_text(prompt)
    tokens = [t.lower() for t in tokenize_prompt(prompt)]

    if any(p in lower for p in ("all class", "all classes", "sab class", "sabhi class")):
        return ["SL", "3E", "3A", "2A", "1A", "CC", "2S"]

    classes: list[str] = []
    if (
        any(t in {"sleeper", "sliper", "sleper", "slpr", "sl", "स्लीपर", "स्लिपर"} for t in tokens)
        or any(_fuzzy_in_set(t, ("sleeper",), 0.74) for t in tokens)
    ):
        classes.append("SL")
    if re.search(r"\b(3a|3ac|third\s*ac|3rd\s*ac|3\s*tier|3\s*ac|थर्ड\s*एसी)\b", lower):
        classes.append("3A")
    if re.search(r"\b(3e|3ac\s*economy|economy|इकोनॉमी)\b", lower) or any(
        _fuzzy_in_set(t, ("economy",), 0.78) for t in tokens
    ):
        classes.append("3E")
    if re.search(r"\b(2a|2ac|second\s*ac|2nd\s*ac|2\s*tier|2\s*ac|सेकंड\s*एसी)\b", lower):
        classes.append("2A")
    if re.search(r"\b(1a|1ac|first\s*ac|1st\s*ac|1\s*ac|फर्स्ट\s*एसी)\b", lower):
        classes.append("1A")
    if re.search(r"\b(cc|chair\s*car|चेयर\s*कार)\b", lower):
        classes.append("CC")
    if re.search(r"\b(ec|executive|एग्जीक्यूटिव)\b", lower):
        classes.append("EC")
    if re.search(r"\b(2s|second\s*sitting|sitting|सिटिंग)\b", lower):
        classes.append("2S")

    if not classes and ("ac" in tokens or "एसी" in tokens):
        classes.extend(["3A", "3E", "2A"])

    # Deduplicate preserving order
    return list(dict.fromkeys(classes))


def _enforce_irctc_name_cap(name: str, max_len: int = 16) -> str:
    clean = re.sub(r"\s+", " ", (name or "").strip())
    if len(clean) <= max_len:
        return clean
    parts = clean.split()
    kept: list[str] = []
    for w in parts:
        cand = " ".join(kept + [w])
        if len(cand) <= max_len:
            kept.append(w)
        else:
            break
    return " ".join(kept) if kept and len(" ".join(kept)) >= 3 else clean[:max_len].strip()


_WA_BULLET_PREFIX_RE = re.compile(
    r"^\s*(?:(?:pax|passenger|psgn|person|sr\.?\s*no\.?)\s*#?\s*\d{1,2}\s*[:.)\-]?\s*|\d{1,2}\s*[.)\-:]\s*|[•▪●◦\-\*\+👉➡️]+\s*)",
    re.IGNORECASE,
)
_WA_HEADER_FROM_RE = re.compile(r"^\s*(?:from|origin|source|boarding|stn\s*from)\s*[:=\-]\s*(.+)$", re.IGNORECASE)
_WA_HEADER_TO_RE = re.compile(r"^\s*(?:to|dest(?:ination)?|upto|stn\s*to)\s*[:=\-]\s*(.+)$", re.IGNORECASE)
_WA_HEADER_DATE_RE = re.compile(r"^\s*(?:date|doj|journey\s*date|travel\s*date|on)\s*[:=\-]\s*(.+)$", re.IGNORECASE)
_WA_HEADER_CLASS_RE = re.compile(r"^\s*(?:class|coach|tier)\s*[:=\-]\s*(.+)$", re.IGNORECASE)
_WA_HEADER_QUOTA_RE = re.compile(r"^\s*(?:quota)\s*[:=\-]\s*(.+)$", re.IGNORECASE)
_WA_HEADER_TRAIN_RE = re.compile(r"^\s*(?:train(?:\s*no\.?|\s*number|\s*name)?)\s*[:=\-]\s*(.+)$", re.IGNORECASE)
_WA_CONTACT_ONLY_RE = re.compile(
    r"^\s*(?:(?:customer\s*)?(?:mob(?:ile)?|phone|contact|ph|whatsapp|wa|call|email|mail|id)\s*(?:no\.?|number)?\s*[:=\-]?\s*)*(?:\+91[\s\-]?|0)?[6-9]\d{9}\s*$"
    r"|^\s*(?:email|mail)\s*[:=\-]?\s*[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\s*$",
    re.IGNORECASE,
)
_WA_ROUTE_HINT_RE = re.compile(
    r"\b(?:to|se|from|->|→|ते|से)\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|kal|parso|today|tomorrow|aaj|tatkal|split|confirmed|available|train|express|rajdhani|shatabdi|duronto)\b",
    re.IGNORECASE,
)
_WA_BERTH_IN_LINE_RE = re.compile(
    r"\b(side\s*lower|side\s*upper|lower\s*berth|upper\s*berth|middle\s*berth|window\s*seat|"
    r"lower|upper|middle|window|lb|mb|ub|su|ws|niche|neeche|upar|oopar)\b"
    r"|(?<=[\s,/(\-])(sl)(?=$|[\s,/)\-])",
    re.IGNORECASE,
)
_WA_GENDER_IN_LINE_RE = re.compile(
    r"\b(?:gender|sex)?\s*[:=\-]?\s*(male|female|transgender|ladka|ladki)\b"
    r"|(?<=[\s,/(\-\d])(m|f|t)(?=$|[\s,/)\-])",
    re.IGNORECASE,
)
_WA_AGE_IN_LINE_RE = re.compile(
    r"\b(?:age|umar|umra)\s*[:=\-]?\s*(\d{1,2})\b"
    r"|\b(\d{1,2})\s*(?:yrs?|years?|saal|sal|y/o|yo)\b"
    r"|(?<=[\s,/(\-])(\d{1,2})(?=$|[\s,/)\-])",
    re.IGNORECASE,
)


def _parse_whatsapp_passenger_line(line: str) -> dict[str, Any] | None:
    """Parse one messy WhatsApp passenger line such as:
    - '1. Ramesh Kumar - 62 M (Lower)'
    - '2) Sunita Devi / 58 / F / LB'
    - '• Name: Rajesh Verma, Age: 45 yrs, Gender: Male, Berth: Side Lower'
    - 'Mr. Rohit Verma 28 M'
    """
    raw = (line or "").strip()
    if not raw or len(raw) < 4:
        return None
    # Skip route / date / train header lines unless explicitly prefixed with passenger bullet "1." / "Pax 1:"
    has_pax_bullet = bool(_WA_BULLET_PREFIX_RE.match(raw))
    if not has_pax_bullet and _WA_ROUTE_HINT_RE.search(raw) and not re.search(
        r"\b(?:name|naam|age|umar|gender|male|female)\b", raw, re.IGNORECASE
    ):
        return None

    work = _WA_BULLET_PREFIX_RE.sub("", raw).strip()
    # Strip any inline mobile / email / 5-digit train no
    work = _EMAIL_RE.sub(" ", work)
    work = _MOBILE_RE.sub(" ", work)
    work = re.sub(r"\b\d{5}\b", " ", work)
    # Unwrap parentheses/brackets and normalize dashes/slashes/pipes to spaces
    work = re.sub(r"[()\[\]{}|/]", " ", work)
    work = re.sub(r"\s+-\s+|\s*–\s*|\s*—\s*", " ", work)

    # 1. Extract Berth
    berth = ""
    bm = _WA_BERTH_IN_LINE_RE.search(work)
    if bm:
        b_tok = normalize_text(bm.group(1) or bm.group(2) or "")
        berth = _BERTH_MAP.get(b_tok, "")
        work = work[: bm.start()] + " " + work[bm.end() :]

    # 2. Extract Gender
    gender = ""
    gm = _WA_GENDER_IN_LINE_RE.search(work)
    if gm:
        g_tok = (gm.group(1) or gm.group(2) or "").strip().lower()
        gender = (
            "F"
            if g_tok in {"f", "female", "ladki"}
            else "M"
            if g_tok in {"m", "male", "ladka"}
            else "T"
            if g_tok in {"t", "transgender"}
            else ""
        )
        work = work[: gm.start()] + " " + work[gm.end() :]

    # 3. Extract Age
    age: int | None = None
    am = _WA_AGE_IN_LINE_RE.search(work)
    if am:
        a_tok = am.group(1) or am.group(2) or am.group(3)
        if a_tok and a_tok.isdigit():
            val = int(a_tok)
            if 1 <= val <= 120:
                age = val
                work = work[: am.start()] + " " + work[am.end() :]

    # Require age AND (gender OR berth OR explicit bullet) so we never misparse a date/header as a passenger
    if age is None or (not gender and not berth and not has_pax_bullet):
        return None

    # 4. Clean remaining alphabetic tokens into IRCTC-safe passenger name
    work = re.sub(
        r"\b(?:full\s*)?(?:name|naam|nam|age|umar|umra|gender|sex|berth|seat|pref(?:erence)?|choice|yrs?|years?|saal|sal|mr|mrs|ms|miss|shri|smt|dr|md|pax|passenger)\b[:=\-]?",
        " ",
        work,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[^A-Za-z\s]", " ", work)
    words = [w for w in cleaned.split() if w]
    while words and (words[0].lower() in _NAME_PREFIX_STRIP or words[0].lower() in _STOP_WORDS):
        words.pop(0)
    while words and (words[-1].lower() in _NAME_SUFFIX_STRIP or words[-1].lower() in _NAME_PREFIX_STRIP):
        words.pop()
    if not words or len("".join(words)) < 2 or all(w.lower() in _STOP_WORDS for w in words):
        return None

    clean_name = _enforce_irctc_name_cap(" ".join(w.capitalize() for w in words[:3]))
    return {
        "name": clean_name,
        "age": age,
        "gender": gender or "",
        "berthPreference": berth,
    }


def extract_passengers_and_contact(
    prompt: str,
) -> tuple[list[dict[str, Any]], str | None, str | None, str]:
    email_m = _EMAIL_RE.search(prompt)
    mobile_m = _MOBILE_RE.search(prompt)
    email = email_m.group(0).strip() if email_m else None
    mobile = mobile_m.group(1) if mobile_m else None

    passengers: list[dict[str, Any]] = []

    # 1. Multi-line WhatsApp Forward Parser (handles numbered lists, dashes, parentheses, From:/To:/DOJ:/Mob:)
    if "\n" in prompt:
        non_pax_lines: list[str] = []
        hdr_from: str | None = None
        hdr_to: str | None = None
        hdr_extras: list[str] = []

        for raw_line in prompt.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if _WA_CONTACT_ONLY_RE.match(line):
                continue
            # Check explicit WhatsApp structured headers (From:, To:, Date:/DOJ:, Class:, Quota:, Train:)
            m_from = _WA_HEADER_FROM_RE.match(line)
            if m_from:
                hdr_from = m_from.group(1).strip()
                continue
            m_to = _WA_HEADER_TO_RE.match(line)
            if m_to:
                hdr_to = m_to.group(1).strip()
                continue
            m_date = _WA_HEADER_DATE_RE.match(line)
            if m_date:
                hdr_extras.append(m_date.group(1).strip())
                continue
            m_cls = _WA_HEADER_CLASS_RE.match(line)
            if m_cls:
                hdr_extras.append(m_cls.group(1).strip())
                continue
            m_q = _WA_HEADER_QUOTA_RE.match(line)
            if m_q:
                hdr_extras.append(m_q.group(1).strip())
                continue
            m_tr = _WA_HEADER_TRAIN_RE.match(line)
            if m_tr:
                hdr_extras.append(m_tr.group(1).strip())
                continue

            # Try parsing line as a passenger row
            if len(passengers) < 6:
                wa_pax = _parse_whatsapp_passenger_line(line)
                if wa_pax:
                    passengers.append(wa_pax)
                    continue

            # Strip trailing inline mobile label from route line if present
            cleaned_line = re.sub(
                r"(?:mob(?:ile)?|phone|contact|ph|whatsapp)\s*(?:no\.?|number)?\s*[:=\-]?\s*(?:\+91[\s\-]?|0)?[6-9]\d{9}",
                " ",
                line,
                flags=re.IGNORECASE,
            ).strip()
            if cleaned_line:
                non_pax_lines.append(cleaned_line)

        if hdr_from and hdr_to:
            rebuilt = [f"{hdr_from} to {hdr_to}"] + hdr_extras + non_pax_lines
            prompt_without_pax = " ".join(rebuilt).strip()
        elif hdr_extras or passengers:
            prompt_without_pax = " ".join(non_pax_lines + hdr_extras).strip()
        else:
            prompt_without_pax = " ".join(non_pax_lines).strip()

        if passengers:
            return passengers[:6], mobile, email, prompt_without_pax
        # Fall through to single-line regex on the normalized text if multi-line had inline passengers
        work_prompt = prompt_without_pax or prompt
    else:
        work_prompt = prompt

    # 2. Single-line Passenger Regex Extractor
    matched_spans: list[tuple[int, int]] = []
    for m in _PASSENGER_RE.finditer(work_prompt):
        orig_name = m.group(1)
        words = orig_name.strip().split()
        while words and (words[0].lower() in _NAME_PREFIX_STRIP or words[0].lower() in _STOP_WORDS):
            words.pop(0)
        while words and (words[-1].lower() in _NAME_SUFFIX_STRIP or words[-1].lower() in _NAME_PREFIX_STRIP):
            words.pop()
        if not words:
            continue
        raw_name = _enforce_irctc_name_cap(" ".join(w.capitalize() for w in words))
        if all(w.lower() in _STOP_WORDS for w in words):
            continue
        age = int(m.group(2))
        if not (1 <= age <= 120):
            continue
        g_raw = m.group(3).upper()
        gender = "M" if g_raw.startswith("M") else "F" if g_raw.startswith("F") else "T"
        b_raw = normalize_text(m.group(4) or "")
        berth = _BERTH_MAP.get(b_raw, "")
        passengers.append(
            {
                "name": raw_name,
                "age": age,
                "gender": gender,
                "berthPreference": berth,
            }
        )
        # Start span at the actual passenger name (not stripped leading class/preposition words like "CC for ")
        name_offset = orig_name.find(words[0])
        clean_start = m.start(1) + max(0, name_offset)
        matched_spans.append((clean_start, m.end()))
        if len(passengers) >= 6:
            break

    # Remove matched passenger spans so berth codes like "SL" (Side Lower) don't pollute class extraction
    if matched_spans:
        pieces: list[str] = []
        cursor = 0
        for s_idx, e_idx in matched_spans:
            pieces.append(work_prompt[cursor:s_idx])
            pieces.append(" ")
            cursor = e_idx
        pieces.append(work_prompt[cursor:])
        prompt_without_pax = "".join(pieces)
    else:
        prompt_without_pax = work_prompt

    return passengers, mobile, email, prompt_without_pax


def _build_shared_text_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=4000,
                    sublinear_tf=True,
                    dtype=np.float32,
                    token_pattern=r"(?u)\b[\w\u0900-\u097F]+\b",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=6000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )


def _make_fast_logreg(c_val: float = 2.5) -> LogisticRegression:
    return LogisticRegression(
        solver="lbfgs",
        max_iter=120,
        tol=1e-3,
        C=c_val,
        random_state=42,
    )


class RailSearchNLUModel:
    """CPU-trainable multilingual (Hindi/Hinglish/English + typos) railway prompt parser."""

    def __init__(
        self,
        station_index: StationGeoIndex,
        train_index: TrainNameIndex | None = None,
    ) -> None:
        self.station_index = station_index
        self.train_index: TrainNameIndex | None = train_index
        self.station_codes_: frozenset[str] = frozenset(
            st.code for st in station_index.stations if st.tier > 0
        )
        self.known_train_words_: frozenset[str] = (
            train_index.known_train_words if train_index is not None else frozenset()
        )
        self.slot_vectorizer_: PortableDictVectorizer | None = None
        self.slot_clf_: PortableLinearClassifier | None = None
        self.intent_vectorizer_: PortableWordCharVectorizer | None = None
        self.only_available_clf_: PortableLinearClassifier | None = None
        self.time_of_day_clf_: PortableLinearClassifier | None = None
        self.sort_by_clf_: PortableLinearClassifier | None = None
        self.quota_clf_: PortableLinearClassifier | None = None
        self.want_alt_clf_: PortableLinearClassifier | None = None

    def fit_slot_tagger(
        self,
        tokenized_prompts: list[list[str]],
        token_labels: list[list[str]],
    ) -> None:
        X_dicts: list[dict[str, Any]] = []
        y_tags: list[str] = []
        known_tokens = self.station_index.known_tokens
        train_words = getattr(self, "known_train_words_", frozenset())
        for toks, labels in zip(tokenized_prompts, token_labels):
            for idx, label in enumerate(labels):
                X_dicts.append(
                    _token_features(toks, idx, known_tokens, self.station_codes_, train_words)
                )
                y_tags.append(label)

        dv = DictVectorizer(sparse=True, dtype=np.float32)
        X_mat = dv.fit_transform(X_dicts)
        clf = LogisticRegression(
            solver="lbfgs",
            max_iter=120,
            tol=1e-3,
            C=2.0,
            random_state=42,
        )
        clf.fit(X_mat, y_tags)
        self.slot_vectorizer_ = PortableDictVectorizer.from_sklearn(dv)
        self.slot_clf_ = PortableLinearClassifier.from_sklearn(clf)

    def predict_token_slots(self, tokens: list[str]) -> tuple[list[str], list[float]]:
        if not tokens or self.slot_vectorizer_ is None or self.slot_clf_ is None:
            return ["O"] * len(tokens), [0.0] * len(tokens)
        train_words = getattr(self, "known_train_words_", frozenset())
        tags: list[str] = []
        confs: list[float] = []
        classes = self.slot_clf_.classes_
        for idx in range(len(tokens)):
            fdict = _token_features(
                tokens, idx, self.station_index.known_tokens, self.station_codes_, train_words
            )
            cols, vals = self.slot_vectorizer_.transform_one(fdict)
            probs = self.slot_clf_.predict_proba_sparse_one(cols, vals)
            best_i = int(np.argmax(probs))
            tags.append(str(classes[best_i]))
            confs.append(float(probs[best_i]))
        return tags, confs

    def fit_intent_classifiers(
        self,
        prompts: list[str],
        *,
        y_only_available: list[int],
        y_time_of_day: list[str],
        y_sort_by: list[str],
        y_quota: list[str],
        y_want_alt: list[int],
    ) -> None:
        norm_prompts = [normalize_text(p) for p in prompts]
        union = _build_shared_text_vectorizer()
        X_text = union.fit_transform(norm_prompts)
        self.intent_vectorizer_ = PortableWordCharVectorizer.from_sklearn_feature_union(union)

        oa_clf = _make_fast_logreg(2.5).fit(X_text, y_only_available)
        td_clf = _make_fast_logreg(2.5).fit(X_text, y_time_of_day)
        sb_clf = _make_fast_logreg(2.5).fit(X_text, y_sort_by)
        q_clf = _make_fast_logreg(2.5).fit(X_text, y_quota)
        wa_clf = _make_fast_logreg(2.5).fit(X_text, y_want_alt)

        self.only_available_clf_ = PortableLinearClassifier.from_sklearn(oa_clf)
        self.time_of_day_clf_ = PortableLinearClassifier.from_sklearn(td_clf)
        self.sort_by_clf_ = PortableLinearClassifier.from_sklearn(sb_clf)
        self.quota_clf_ = PortableLinearClassifier.from_sklearn(q_clf)
        self.want_alt_clf_ = PortableLinearClassifier.from_sklearn(wa_clf)

    def predict_intent_batch(
        self,
        prompts: list[str],
    ) -> dict[str, list[Any]]:
        if self.intent_vectorizer_ is None:
            raise RuntimeError("Intent vectorizer is not fitted")
        oa_out: list[int] = []
        td_out: list[str] = []
        sb_out: list[str] = []
        q_out: list[str] = []
        wa_out: list[int] = []
        for p in prompts:
            cols, vals = self.intent_vectorizer_.transform_one(normalize_text(p))
            p_oa = self.only_available_clf_.predict_proba_sparse_one(cols, vals)  # type: ignore[union-attr]
            oa_out.append(int(self.only_available_clf_.classes_[int(np.argmax(p_oa))]))  # type: ignore[union-attr]
            p_td = self.time_of_day_clf_.predict_proba_sparse_one(cols, vals)  # type: ignore[union-attr]
            td_out.append(str(self.time_of_day_clf_.classes_[int(np.argmax(p_td))]))  # type: ignore[union-attr]
            p_sb = self.sort_by_clf_.predict_proba_sparse_one(cols, vals)  # type: ignore[union-attr]
            sb_out.append(str(self.sort_by_clf_.classes_[int(np.argmax(p_sb))]))  # type: ignore[union-attr]
            p_q = self.quota_clf_.predict_proba_sparse_one(cols, vals)  # type: ignore[union-attr]
            q_out.append(str(self.quota_clf_.classes_[int(np.argmax(p_q))]))  # type: ignore[union-attr]
            p_wa = self.want_alt_clf_.predict_proba_sparse_one(cols, vals)  # type: ignore[union-attr]
            wa_out.append(int(self.want_alt_clf_.classes_[int(np.argmax(p_wa))]))  # type: ignore[union-attr]
        return {
            "only_available": oa_out,
            "time_of_day": td_out,
            "sort_by": sb_out,
            "quota": q_out,
            "want_alt": wa_out,
        }

    def _extract_from_to_spans(
        self,
        tokens: list[str],
        tags: list[str],
        tag_confs: list[float],
    ) -> tuple[str, str, float]:
        """Combine trained slot tagger predictions with structural fallback for FROM/TO spans."""
        from_tokens: list[str] = []
        to_tokens: list[str] = []
        from_confs: list[float] = []
        to_confs: list[float] = []

        for tok, tag, conf in zip(tokens, tags, tag_confs):
            if tag == "FROM" and tok.lower() not in _STOP_WORDS:
                from_tokens.append(tok)
                from_confs.append(conf)
            elif tag == "TO" and tok.lower() not in _STOP_WORDS:
                to_tokens.append(tok)
                to_confs.append(conf)

        # Fallback: if slot tagger missed one side (or mis-tagged both sides to same slot around an explicit connector like "से" / "ते" / "se" / "to")
        if not from_tokens or not to_tokens:
            conn_idx = next(
                (i for i, t in enumerate(tokens) if t.lower() in _ROUTE_CONNECTORS),
                None,
            )
            if conn_idx is not None:
                # Re-split cleanly around connector when one side is missing
                left_cand: list[str] = []
                for j in range(conn_idx - 1, max(-1, conn_idx - 4), -1):
                    if tokens[j].lower() in _STOP_WORDS or _token_looks_like_date(tokens[j]) or _token_looks_like_class(tokens[j]):
                        if left_cand:
                            break
                        continue
                    left_cand.insert(0, tokens[j])
                    if len(left_cand) >= 2:
                        break
                right_cand: list[str] = []
                for j in range(conn_idx + 1, min(len(tokens), conn_idx + 4)):
                    if tokens[j].lower() in _STOP_WORDS or _token_looks_like_date(tokens[j]) or _token_looks_like_class(tokens[j]):
                        if right_cand:
                            break
                        continue
                    right_cand.append(tokens[j])
                    if len(right_cand) >= 2:
                        break
                if left_cand and right_cand:
                    from_tokens = left_cand
                    to_tokens = right_cand
                    from_confs = [0.85] * len(left_cand)
                    to_confs = [0.85] * len(right_cand)

        from_query = " ".join(from_tokens).strip()
        to_query = " ".join(to_tokens).strip()
        avg_conf = (
            float(np.mean(from_confs + to_confs))
            if (from_confs and to_confs)
            else 0.35
        )
        return from_query, to_query, avg_conf

    # Everyday lowercase English words that collide with 2-4 letter Indian railway station codes
    # (e.g. "can" -> CAN Kannur, "time" -> TIM Timmanacherla, "usd" -> USD, "hindi" -> HIND, "how" -> MHOW).
    # Only reject when NOT typed in ALL-CAPS (so intentional "CAN to MAS" still resolves!).
    _NON_STATION_LOWERCASE_WORDS = frozenset({
        "can", "could", "would", "should", "will", "shall", "may", "might", "must",
        "time", "times", "zone", "zones", "convert", "translate", "change", "compare",
        "ist", "utc", "gmt", "est", "pst", "cst", "mst", "usd", "inr", "eur", "gbp",
        "hindi", "english", "marathi", "indian", "india", "world", "local", "global",
        "how", "what", "why", "who", "where", "when", "which", "whom", "whose",
        "you", "your", "yours", "are", "was", "were", "been", "being", "have", "has", "had",
        "did", "does", "done", "doing", "make", "made", "take", "took", "give", "gave",
        "get", "got", "let", "put", "set", "try", "use", "used", "using", "way", "ways",
        "new", "now", "out", "off", "too", "yes", "not", "but", "any", "man", "men",
        "one", "two", "six", "ten", "run", "ran", "car", "bus", "bar", "bad", "big",
        "bit", "box", "buy", "cat", "cup", "cut", "dad", "dog", "eat", "end", "far",
        "fit", "fly", "fun", "gas", "god", "gun", "guy", "hat", "her", "hey", "him",
        "his", "hit", "hot", "ice", "job", "joy", "key", "kid", "law", "lay", "leg",
        "lie", "log", "lot", "low", "mad", "map", "met", "mix", "mom", "net", "odd",
        "oil", "old", "own", "pay", "pen", "per", "pet", "pin", "pop", "pot", "pro",
        "pub", "rat", "raw", "red", "rid", "row", "sad", "sat", "saw", "say", "sea",
        "see", "she", "sit", "sky", "son", "sum", "sun", "tab", "tag", "tax", "tea",
        "the", "tie", "tip", "top", "toy", "van", "war", "wax", "web", "wet", "win",
        "wit", "won", "wow", "yet", "zip", "zoo", "pdf", "jpg", "png", "word", "excel",
        "code", "text", "file", "link", "email", "handle", "angry", "stress", "office",
        "weekend", "enjoy", "plan", "idea", "tips", "life", "monsoon", "winter", "summer",
        "weather", "client", "clients", "sleep", "work", "music", "movie", "cricket",
    })

    def _resolve_span_smart(self, span: str) -> tuple[Any, float, str]:
        """Resolve a possibly multi-word station span (trimming stray trailing/leading words if needed)."""
        if not span:
            return None, 0.0, ""
        stripped = span.strip()
        if (
            " " not in stripped
            and not stripped.isupper()
            and stripped.lower() in self._NON_STATION_LOWERCASE_WORDS
        ):
            return None, 0.0, ""
        st, score = self.station_index.resolve_station(stripped)
        if st and score >= 0.78:
            return st, score, stripped
        parts = stripped.split()
        if len(parts) > 1:
            # Try sub-phrases (longest first, preferring non-stop words)
            best = (st, score, stripped)
            for length in range(len(parts) - 1, 0, -1):
                for start in range(0, len(parts) - length + 1):
                    sub = " ".join(parts[start : start + length])
                    if all(w.lower() in _STOP_WORDS for w in sub.split()):
                        continue
                    if (
                        " " not in sub
                        and not sub.isupper()
                        and sub.lower() in self._NON_STATION_LOWERCASE_WORDS
                    ):
                        continue
                    cand_st, cand_score = self.station_index.resolve_station(sub)
                    if cand_st and cand_score > best[1]:
                        best = (cand_st, cand_score, sub)
            return best
        return st, score, stripped

    def parse(
        self,
        prompt: str,
        *,
        previous_context: dict[str, Any] | None = None,
        now_ist: datetime | None = None,
        nearby_radius_km: float = 65.0,
        nearby_limit: int = 5,
        corridor_hub_limit: int = 3,
    ) -> dict[str, Any]:
        now = now_ist or datetime.now(_IST)
        today_iso = now.date().isoformat()
        tomorrow_iso = (now.date() + timedelta(days=1)).isoformat()

        trimmed = prompt.strip()
        # 0. Extract any pasted GST block first so GSTIN/pincode/address never pollute station or passenger parsing!
        gst_details, prompt_no_gst = extract_gst_details(trimmed)
        # 0.1. Pre-normalize ultra-messy Indian SMS shorthand, vowel-dropped cities/trains & glued tokens
        clean_prompt = normalize_messy_rail_prompt(prompt_no_gst or trimmed)
        # Extract passengers & contact PII first so names/berths (e.g. "Sharma", "SL") never pollute route/train/class parsing
        passengers, customer_mobile, customer_email, prompt_without_pax = (
            extract_passengers_and_contact(clean_prompt)
        )
        norm_prompt = normalize_text(prompt_without_pax)
        language = detect_prompt_language(trimmed)
        tokens = tokenize_prompt(prompt_without_pax)
        low_tokens = [t.lower() for t in tokens]

        # 1. Token slot tagging for FROM / TO
        tags, tag_confs = self.predict_token_slots(tokens)
        from_query, to_query, slot_conf = self._extract_from_to_spans(tokens, tags, tag_confs)
        from_st, from_score, from_clean = self._resolve_span_smart(from_query)
        to_st, to_score, to_clean = self._resolve_span_smart(to_query)

        # 1.1. Story-style reversed Hindi route ("mere mama ... unhe varanasi bhejna h patna se", "jaipur jana hai delhi se")
        rev_from, rev_to = extract_story_reversed_route(prompt_without_pax, self.station_index)
        if rev_from and rev_to:
            from_st, from_score, from_clean = rev_from, 0.96, rev_from.code
            to_st, to_score, to_clean = rev_to, 0.96, rev_to.code
            from_query, to_query, slot_conf = rev_from.full_name, rev_to.full_name, 0.95

        # 1.15. Bare 2-station SMS pair without connector ("dli jpr 3ac kl", "NDLS MMCT kal")
        if not (from_st and to_st):
            bare_from, bare_to = extract_bare_sms_station_pair(prompt_without_pax, self.station_index)
            if bare_from and bare_to:
                from_st, from_score, from_clean = bare_from, 0.95, bare_from.code
                to_st, to_score, to_clean = bare_to, 0.95, bare_to.code
                from_query, to_query, slot_conf = bare_from.full_name, bare_to.full_name, 0.92

        # 1.2. Explicit single-side station switch ("from DLI", "to CSMT", "switch to NZM")
        if previous_context and not (from_st and to_st):
            m_sw_from = re.search(r"\b(?:from|frm)\s+([a-z]{2,5})\b", prompt_without_pax, re.IGNORECASE)
            m_sw_to = re.search(r"\b(?:to|switch\s+to)\s+([a-z]{2,5})\b", prompt_without_pax, re.IGNORECASE)
            if m_sw_from and not from_st:
                st_f, sc_f = self.station_index.resolve_station(m_sw_from.group(1))
                if st_f and sc_f >= 0.85:
                    from_st, from_score, from_clean = st_f, sc_f, st_f.code
            if m_sw_to and not to_st:
                st_t, sc_t = self.station_index.resolve_station(m_sw_to.group(1))
                if st_t and sc_t >= 0.85:
                    to_st, to_score, to_clean = st_t, sc_t, st_t.code

        # 1.5. Strict Positive-Proof Check before inheriting previous_context route!
        # NEVER blindly copy old NDLS->JP route on unrelated chat ("hy", "hy hello", "wait 1 min", "ok")!
        prev_date_obj: date | None = None
        if previous_context and previous_context.get("journeyDate"):
            try:
                prev_date_obj = date.fromisoformat(str(previous_context["journeyDate"]))
            except ValueError:
                prev_date_obj = None
        parsed_date, date_explicit = extract_date_from_prompt(clean_prompt, now, prev_date_obj)
        classes_explicit = extract_classes_from_prompt(prompt_without_pax)
        known_train_words = getattr(self, "known_train_words_", frozenset())
        has_train_no_or_name = bool(re.search(r"\b\d{5}\b", prompt_without_pax)) or (
            bool(known_train_words) and any(t in known_train_words for t in low_tokens)
        )
        has_explicit_refinement_signal = bool(
            date_explicit
            or classes_explicit
            or has_train_no_or_name
            or bool(passengers)
            or bool(from_st)
            or bool(to_st)
            or re.search(
                r"\b(tatkal|tq|ss|ld|ladies|senior\s*citizen|general|gn|split|2\s*pnr|break\s*journey|jugaad|jugad|connecting|nearby|"
                r"only\s*(?:confirmed|available|cnf)|sirf\s*(?:confirm|available|cnf)|all\s*trains?|sabhi\s*trains?|"
                r"morning|subah|afternoon|dopahar|evening|shaam|sham|night|raat|overnight|"
                r"fastest|cheapest|earliest|sabse\s*(?:fast|tez|sasta)|agla\s*din|next\s*day|previous\s*day|pichla\s*din|"
                r"return|wapsi|vaapsi|reverse|swap|ulta|वापसी|तत्काल|स्प्लिट|कल|परसों|आज)\b",
                prompt_without_pax,
                re.IGNORECASE,
            )
        )

        # Guard: if prompt has an explicit round-trip ("Delhi se Jaipur 25 Dec aur wapsi 28 Dec"),
        # do NOT swap origin/destination into a reverse-only search — keep onward as primary & extract returnDate!
        has_round_trip_clause = bool(
            from_st
            and to_st
            and re.search(r"\b(?:aur\s+|and\s+)?(?:wapsi|vaapsi|return)\b", prompt_without_pax, re.IGNORECASE)
        )
        # Handle conversational follow-up ONLY when positive refinement proof exists
        is_swap = (not has_round_trip_clause) and any(
            t in {"return", "wapsi", "vaapsi", "reverse", "swap", "ulta", "वापसी"}
            for t in low_tokens
        )
        if (not from_st or not to_st) and previous_context and (is_swap or has_explicit_refinement_signal):
            prev_from = str(previous_context.get("fromStation") or "").strip().upper()
            prev_to = str(previous_context.get("toStation") or "").strip().upper()
            if prev_from and prev_to:
                if is_swap:
                    from_st = self.station_index.by_code.get(self.station_index.canonical_code(prev_to) or prev_to)
                    to_st = self.station_index.by_code.get(self.station_index.canonical_code(prev_from) or prev_from)
                    from_clean = from_st.code if from_st else prev_to
                    to_clean = to_st.code if to_st else prev_from
                    from_score = to_score = 0.98
                    slot_conf = 0.95
                elif not from_st and not to_st:
                    from_st = self.station_index.by_code.get(self.station_index.canonical_code(prev_from) or prev_from)
                    to_st = self.station_index.by_code.get(self.station_index.canonical_code(prev_to) or prev_to)
                    from_clean = from_st.code if from_st else prev_from
                    to_clean = to_st.code if to_st else prev_to
                    from_score = to_score = 0.95
                    slot_conf = 0.92
                elif from_st and not to_st:
                    to_st = self.station_index.by_code.get(self.station_index.canonical_code(prev_to) or prev_to)
                    to_clean = to_st.code if to_st else prev_to
                    to_score = 0.95
                    slot_conf = max(slot_conf, 0.90)
                elif to_st and not from_st:
                    from_st = self.station_index.by_code.get(self.station_index.canonical_code(prev_from) or prev_from)
                    from_clean = from_st.code if from_st else prev_from
                    from_score = 0.95
                    slot_conf = max(slot_conf, 0.90)

        # 2. Date extraction + Multi-Date Flexible Window Planner ("next week kisi bhi din", "is weekend", "kal ya parso", "25 se 29 dec")
        journey_date = parsed_date or (
            str(previous_context["journeyDate"])
            if previous_context and previous_context.get("journeyDate") and not from_query and not to_query
            else tomorrow_iso
        )
        if journey_date < today_iso:
            journey_date = today_iso
        date_mode, candidate_dates = extract_flexible_date_plan(prompt_without_pax, now.date(), journey_date)
        if date_mode != "EXACT" and candidate_dates:
            journey_date = candidate_dates[0]
            date_explicit = True
        elif not candidate_dates:
            candidate_dates = [journey_date]
        return_date = extract_return_date_from_prompt(prompt_without_pax, now.date(), journey_date)

        # 3. Classes (using prompt_without_pax so Side Lower berth "SL" isn't mistaken for Sleeper class)
        classes = classes_explicit
        if not classes:
            if previous_context and previous_context.get("travelClasses") and not from_query and not to_query:
                classes = [str(c).upper() for c in previous_context["travelClasses"] if str(c).upper() in VALID_CLASSES]
            if not classes:
                classes = ["SL", "3A", "2A"]

        # 4. Trained ML intent classifiers (single portable TF-IDF transform) + deterministic guardrails
        prompt_sparse = (
            self.intent_vectorizer_.transform_one(norm_prompt)
            if self.intent_vectorizer_ is not None
            else None
        )
        only_avail_ml = False
        only_avail_prob = 0.5
        if prompt_sparse is not None and self.only_available_clf_ is not None:
            proba = self.only_available_clf_.predict_proba_sparse_one(*prompt_sparse)
            pos_idx = self.only_available_clf_.classes_.index(1)
            only_avail_prob = float(proba[pos_idx])
            only_avail_ml = only_avail_prob >= 0.55

        explicit_all = bool(
            re.search(r"\b(all trains?|sab dikhao|sabhi|show all|including wl|wl bhi|waitlist bhi)\b", norm_prompt)
        )
        explicit_confirm = any(_token_looks_like_confirm(t) for t in low_tokens)
        if explicit_all:
            only_available = False
        elif explicit_confirm:
            only_available = True
        else:
            only_available = only_avail_ml

        # Quota
        quota = "GN"
        if re.search(r"\b(premium\s*tatkal|pt)\b", norm_prompt):
            quota = "PT"
        elif re.search(r"\b(tatkal|tatkl|tq|तत्काल)\b", norm_prompt):
            quota = "TQ"
        elif re.search(r"\b(ladies|ld|लेडीज)\b", norm_prompt):
            quota = "LD"
        elif re.search(r"\b(senior|lower\s*berth\s*quota|ss)\b", norm_prompt):
            quota = "SS"
        elif prompt_sparse is not None and self.quota_clf_ is not None:
            q_probs = self.quota_clf_.predict_proba_sparse_one(*prompt_sparse)
            q_best_idx = int(np.argmax(q_probs))
            if float(q_probs[q_best_idx]) >= 0.65:
                quota = str(self.quota_clf_.classes_[q_best_idx])

        # Time of Day
        time_of_day = "ANY"
        if prompt_sparse is not None and self.time_of_day_clf_ is not None:
            td_probs = self.time_of_day_clf_.predict_proba_sparse_one(*prompt_sparse)
            td_idx = int(np.argmax(td_probs))
            if float(td_probs[td_idx]) >= 0.58:
                time_of_day = str(self.time_of_day_clf_.classes_[td_idx])

        # Sort By
        sort_by = "AVAILABILITY"
        if prompt_sparse is not None and self.sort_by_clf_ is not None:
            sb_probs = self.sort_by_clf_.predict_proba_sparse_one(*prompt_sparse)
            sb_idx = int(np.argmax(sb_probs))
            if float(sb_probs[sb_idx]) >= 0.60:
                sort_by = str(self.sort_by_clf_.classes_[sb_idx])

        # Wants nearby/connecting/split alternatives explicitly
        wants_alternatives = bool(
            re.search(
                r"\b(nearby|near\s*by|paas|alternate|alternative|connecting|connect|jugaad|jugad|split|2\s*pnr|break\s*journey|tod\s*ke|change\s*train|via|नजदीकी|कनेक्टिंग|स्प्लिट|जुगाड़)\b",
                norm_prompt,
            )
        )
        if not wants_alternatives and prompt_sparse is not None and self.want_alt_clf_ is not None:
            wa_probs = self.want_alt_clf_.predict_proba_sparse_one(*prompt_sparse)
            pos_i = self.want_alt_clf_.classes_.index(1)
            wants_alternatives = float(wa_probs[pos_i]) >= 0.65

        # Train number & named-train resolution (using trained TRAIN slot + 5,159-train TrainNameIndex)
        train_no_m = re.search(r"\b(\d{5})\b", prompt_without_pax)
        train_number = train_no_m.group(1) if train_no_m else None
        train_name_hint: str | None = None
        matched_train_name: str | None = None
        matched_train_numbers: list[str] = []

        t_index: TrainNameIndex | None = getattr(self, "train_index", None)
        if train_number and t_index is not None and train_number in t_index.by_number:
            trec = t_index.by_number[train_number]
            matched_train_name = trec.name
            matched_train_numbers = [train_number]
            train_name_hint = trec.core_name or trec.name.lower()
        else:
            # Exclude tokens already consumed as FROM / TO station names so e.g.
            # "delhi se jodhpur ranikhet express" produces "ranikhet", not "jodhpur ranikhet"
            route_words = {
                w.lower()
                for w in (from_clean or from_query or "").split() + (to_clean or to_query or "").split()
                if w.strip()
            }
            train_slot_tokens = [
                tok
                for tok, tag in zip(tokens, tags)
                if tag == "TRAIN"
                and tok.lower() not in _ROUTE_CONNECTORS
                and tok.lower() not in route_words
            ]
            candidate_phrases: list[tuple[str, bool]] = []
            if train_slot_tokens:
                has_suf = any(t.lower() in _TRAIN_SUFFIX_WORDS for t in train_slot_tokens)
                candidate_phrases.append((" ".join(train_slot_tokens), has_suf))

            # Explicit "<phrase> express/exp/mail/superfast/sf/एक्सप्रेस" pattern
            non_route_tokens = [
                tok
                for tok, tag in zip(tokens, tags)
                if tag not in {"FROM", "TO"} and tok.lower() not in route_words
            ]
            for idx, tok in enumerate(non_route_tokens):
                if tok.lower() in _TRAIN_SUFFIX_WORDS and idx > 0:
                    phrase_parts: list[str] = []
                    for j in range(idx - 1, max(-1, idx - 4), -1):
                        prev_low = non_route_tokens[j].lower()
                        if (
                            prev_low in _STOP_WORDS
                            or _token_looks_like_date(non_route_tokens[j])
                            or _token_looks_like_class(non_route_tokens[j])
                        ):
                            break
                        phrase_parts.insert(0, non_route_tokens[j])
                    if phrase_parts:
                        candidate_phrases.append((" ".join(phrase_parts), True))

            # Generic known categories ("rajdhani", "shatabdi", "vande bharat", etc.)
            cat_hint = next((h for h in _TRAIN_HINTS if h in norm_prompt), None)

            resolved_train = None
            for cand_phrase, has_explicit_suffix in candidate_phrases:
                if t_index is not None:
                    resolved = t_index.resolve_train_query(cand_phrase)
                    if resolved:
                        resolved_train = resolved
                        break
                # Only fall back to an unindexed train name if user explicitly typed a train suffix ("express"/"exp"/"mail")
                if has_explicit_suffix and not resolved_train:
                    cleaned_core = strip_train_suffixes(normalize_train_text(cand_phrase))
                    if cleaned_core and len(cleaned_core) >= 3:
                        resolved_train = {
                            "trainNameHint": cleaned_core,
                            "matchedTrainName": cleaned_core.title(),
                            "matchedTrainNumbers": [],
                        }

            if resolved_train:
                train_name_hint = str(resolved_train["trainNameHint"])
                matched_train_name = resolved_train.get("matchedTrainName")
                matched_train_numbers = list(resolved_train.get("matchedTrainNumbers") or [])
            elif cat_hint:
                train_name_hint = cat_hint
                matched_train_name = cat_hint.title()

        # 4.5. Multi-Parameter Advanced Constraints (maxFare, exact departure clock window, excludeTrainHints, fallback trains, senior story cue)
        max_fare = extract_max_fare(prompt_without_pax)
        dep_after_min, dep_before_min = extract_departure_time_window(prompt_without_pax)
        if dep_after_min is None and re.search(r"\b(?:sham|shaam|evening)\s+ke\s+baad\b", norm_prompt):
            dep_after_min = 16 * 60
            if time_of_day == "ANY":
                time_of_day = "EVENING"
        exclude_train_hints = extract_exclude_train_hints(prompt_without_pax)
        if train_name_hint and any(ex in train_name_hint.lower() for ex in exclude_train_hints):
            train_name_hint = None
            matched_train_name = None
            matched_train_numbers = []
        if train_number and train_number in exclude_train_hints:
            train_number = None
        fallback_train_numbers = [
            tn for tn in extract_fallback_train_numbers(prompt_without_pax, train_number)
            if tn not in exclude_train_hints
        ]
        is_senior_story, senior_age, senior_gender = extract_story_senior_hint(prompt_without_pax)
        senior_story_hint: dict[str, Any] | None = None
        if is_senior_story and senior_age is not None:
            senior_story_hint = {
                "isSenior": True,
                "age": senior_age,
                "gender": senior_gender,
                "preferLowerBerth": bool(re.search(r"\b(?:lb|lower|neeche|niche)\b", prompt_without_pax, re.IGNORECASE)),
            }

        # 5. Geo Nearby Stations & Corridor Connecting Hubs
        nearby_from: list[dict[str, Any]] = []
        nearby_to: list[dict[str, Any]] = []
        corridor_hubs: list[dict[str, Any]] = []

        from_code = from_st.code if from_st else None
        to_code = to_st.code if to_st else None
        if from_code and to_code and from_code == to_code:
            # Guard against resolving both sides to the exact same station
            to_code = None
            to_st = None
            to_score = 0.0

        if from_code:
            nearby_from = self.station_index.find_nearby_stations(
                from_code,
                radius_km=nearby_radius_km,
                limit=nearby_limit,
                exclude_codes={to_code} if to_code else None,
            )
        if to_code:
            nearby_to = self.station_index.find_nearby_stations(
                to_code,
                radius_km=nearby_radius_km,
                limit=nearby_limit,
                exclude_codes={from_code} if from_code else None,
            )
        if from_code and to_code:
            corridor_hubs = self.station_index.find_corridor_hubs(
                from_code,
                to_code,
                limit=corridor_hub_limit,
            )

        # 6. Overall calibrated confidence score
        if from_code and to_code:
            confidence = round(
                min(0.99, 0.35 * from_score + 0.35 * to_score + 0.30 * slot_conf),
                4,
            )
            # Lower confidence if multiline WhatsApp passenger prose has unparsed names
            if "\n" in trimmed and not passengers:
                confidence = min(confidence, 0.55)
        else:
            confidence = round(0.25 * max(from_score, to_score), 4)

        missing_info: str | None = None
        if not from_code and not from_clean:
            missing_info = 'Please mention both origin and destination cities or station codes (e.g. "Delhi se Mumbai kal 3A").'
        elif not to_code and not to_clean:
            missing_info = "Please mention destination city or station code."

        assistant_summary = (
            f"Searching {'/'.join(classes)} trains from {from_code or from_clean or '?'} "
            f"to {to_code or to_clean or '?'} on {journey_date}."
        )

        return {
            "fromQuery": from_clean or from_query,
            "fromStationCode": from_code,
            "fromStationName": from_st.full_name if from_st else None,
            "toQuery": to_clean or to_query,
            "toStationCode": to_code,
            "toStationName": to_st.full_name if to_st else None,
            "journeyDate": journey_date,
            "dateExplicit": date_explicit,
            "dateMode": date_mode,
            "candidateDates": candidate_dates,
            "returnDate": return_date,
            "gstDetails": gst_details,
            "travelClasses": classes,
            "quota": quota,
            "onlyAvailable": only_available,
            "timeOfDay": time_of_day,
            "sortBy": sort_by,
            "maxFare": max_fare,
            "departureAfterMinutes": dep_after_min,
            "departureBeforeMinutes": dep_before_min,
            "excludeTrainHints": exclude_train_hints,
            "trainNumber": train_number,
            "fallbackTrainNumbers": fallback_train_numbers,
            "trainNameHint": train_name_hint,
            "matchedTrainName": matched_train_name,
            "matchedTrainNumbers": matched_train_numbers,
            "seniorStoryHint": senior_story_hint,
            "normalizedPrompt": clean_prompt if clean_prompt != trimmed else None,
            "passengers": passengers,
            "customerMobile": customer_mobile,
            "customerEmail": customer_email,
            "assistantSummary": assistant_summary,
            "missingInfo": missing_info,
            "wantsAlternatives": wants_alternatives,
            "language": language,
            "confidence": confidence,
            "nearbyFromStations": nearby_from,
            "nearbyToStations": nearby_to,
            "corridorHubs": corridor_hubs,
        }
