"""Human-accurate, Context-Aware Booking Form Editor & Passenger Parser.

Cleanly parses messy Hinglish/Hindi/English edits while an Inline Expert Booking
Form is open:
- Splits multi-passenger phrases on 'and'/'aur'/'&'/'+'/','/newline/semicolon so
  "Amit Sharma and Rohit 28 M" ALWAYS becomes 2 separate passengers, NEVER one
  merged name like "Amit Sharma And Rohit".
- Enforces IRCTC's strict 16-character passenger name rule cleanly.
- Uses LIVE `activeBookingContext` (passengers, mobile, boardingStation, lastError)
  so the AI always knows WHICH passengers are currently in the form, targets edits
  or removals by name or index, catches duplicates/errors BEFORE saying "Opening
  Review Modal", and shows the live form summary when the user asks to edit.
"""
from __future__ import annotations

import re
from typing import Any

from app.messy_normalizer import extract_gst_details

IRCTC_MAX_NAME_LEN = 16

_CLASS_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:1a|first\s*ac|1st\s*ac|फर्स्ट\s*एसी)\b", "1A"),
    (r"\b(?:2a|second\s*ac|2nd\s*ac|सेकंड\s*एसी)\b", "2A"),
    (r"\b(?:3e|3\s*ac\s*economy|3ac\s*economy)\b", "3E"),
    (r"\b(?:3a|third\s*ac|3rd\s*ac|3\s*tier|थर्ड\s*एसी|3एसी)\b", "3A"),
    (r"\b(?:sl|sleeper|sliper|स्लीपर)\b", "SL"),
    (r"\b(?:ec|exec(?:utive)?\s*chair)\b", "EC"),
    (r"\b(?:cc|chair\s*car|चेयर\s*कार)\b", "CC"),
    (r"\b(?:2s|second\s*sitting|2nd\s*sitting)\b", "2S"),
]

_BERTH_MAP: dict[str, str] = {
    "lb": "LB", "lower": "LB", "lower berth": "LB", "niche": "LB", "neeche": "LB",
    "mb": "MB", "middle": "MB", "middle berth": "MB", "beech": "MB",
    "ub": "UB", "upper": "UB", "upper berth": "UB", "upar": "UB", "oopar": "UB",
    "sl": "SL", "side lower": "SL",
    "su": "SU", "side upper": "SU",
    "ws": "WS", "window": "WS", "window seat": "WS",
    "nc": "NC", "no choice": "NC",
}

_NAME_NOISE_WORDS = frozenset({
    "name", "naam", "nam", "full", "fullname", "passenger", "passengers", "pax", "psgn", "person",
    "add", "edit", "update", "change", "set", "fill", "bharo", "bhar", "daal", "daalo", "dal", "dalo",
    "rakh", "rakho", "only", "sirf", "just", "replace", "fix", "thik", "theek", "sahi", "correct",
    "krdo", "kardo", "karo", "kro", "kar", "do", "de", "dena", "kijiye", "please", "pls", "plz",
    "bhai", "yaar", "sir", "ji", "ek", "aur", "and", "or", "with", "plus", "for", "of", "to", "is",
    "hai", "he", "h", "ka", "ki", "ke", "ko", "me", "mein", "pe", "par", "se", "from", "in", "on",
    "form", "details", "detail", "info", "list", "row", "line", "wali", "wala", "wale",
    "mr", "mrs", "ms", "miss", "shri", "smt", "dr", "md", "first", "second", "third", "fourth",
    "fifth", "sixth", "1st", "2nd", "3rd", "4th", "5th", "6th",
    "pehla", "pehli", "pehle", "dusra", "dusri", "dusre", "teesra", "teesri", "teesre",
    "chautha", "chauthi", "panchwa", "chhatha",
    "age", "umar", "umra", "yr", "yrs", "year", "years", "saal", "sal", "old",
    "gender", "sex", "berth", "seat", "preference", "pref", "choice",
    "male", "female", "man", "woman", "boy", "girl", "ladka", "ladki", "transgender",
    "lower", "upper", "middle", "side", "window", "lb", "mb", "ub", "su", "ws",
    "mobile", "mob", "phone", "number", "no", "boarding", "station", "class", "quota",
    "food", "meal", "khana", "insurance", "coach", "remove", "delete", "hata", "hatao", "drop",
    "duplicate", "duplicates", "extra", "clear", "reset", "all", "sab", "sabhi", "saare", "sare", "sara", "sari",
    "dono", "both", "galat", "wrong", "error", "mistake",
    "split", "option", "options", "train", "trains", "check", "search", "dikhao", "show",
    "tatkal", "nearby", "pnr", "chart", "kal", "parso", "aaj", "agla", "din", "next", "day",
})

# Words that should NEVER appear even in the MIDDLE of a cleaned passenger name
_INNER_FORBIDDEN_NAME_WORDS = frozenset({
    "and", "aur", "plus", "with", "name", "naam", "nam", "age", "umar", "umra",
    "gender", "sex", "berth", "seat", "male", "female", "passenger", "passengers",
    "pax", "krdo", "kardo", "karo", "kro", "change", "update", "edit", "set", "add",
    "remove", "delete", "hatao", "hata", "mobile", "phone", "boarding", "class", "quota",
    "sare", "saare", "sab", "sabhi", "split", "option", "check", "train", "trains",
})

_BERTH_EXTRACT_RE = re.compile(
    r"\b(?:berth(?:\s+pref(?:erence)?)?|seat(?:\s+pref(?:erence)?)?)?\s*[:=-]?\s*"
    r"(side\s*lower|side\s*upper|lower\s*berth|upper\s*berth|middle\s*berth|window\s*seat|no\s*choice|"
    r"lower|upper|middle|window|lb|mb|ub|su|ws|niche|neeche|upar|oopar)\b",
    re.IGNORECASE,
)

_GENDER_EXTRACT_RE = re.compile(
    r"\b(?:gender|sex)?\s*[:=-]?\s*(male|female|transgender|ladka|ladki|man|woman|boy|girl)\b"
    r"|(?<=[\s,/\-\d])(m|f|t)(?=$|[\s,/\-])",
    re.IGNORECASE,
)

_AGE_LABELED_RE = re.compile(
    r"\b(?:age|umar|umra)\s*(?:is|hai|he|h|:|=|-)?\s*(\d{1,2})\b"
    r"|\b(\d{1,2})\s*(?:yrs?|years?|saal|sal|y/o|yo)\b",
    re.IGNORECASE,
)

_NAME_LABELED_RE = re.compile(
    r"\b(?:full\s*)?(?:name|naam|nam)\s*(?:is|hai|he|h|:|=|-)?\s*"
    r"([A-Za-z][A-Za-z.\s]{1,36}?)(?=\s*(?:,|;|&|\+|\band\b|\baur\b|\bage\b|\bumar\b|\bumra\b|\bgender\b|\bsex\b|\bberth\b|\bseat\b|\bmobile\b|\bmob\b|\bphone\b|\bclass\b|\bquota\b|\bboarding\b|\bmale\b|\bfemale\b|\blower\b|\bupper\b|\bmiddle\b|\bside\b|\bkrdo\b|\bkardo\b|\bkaro\b|\bkro\b|\bset\b|\bupdate\b|\brakho\b|\b\d{1,2}\b|$))",
    re.IGNORECASE,
)

_ORDINAL_WORD_TO_IDX: dict[str, int] = {
    "1": 0, "1st": 0, "first": 0, "pehla": 0, "pehli": 0, "pehle": 0,
    "2": 1, "2nd": 1, "second": 1, "dusra": 1, "dusri": 1, "dusre": 1,
    "3": 2, "3rd": 2, "third": 2, "teesra": 2, "teesri": 2, "teesre": 2,
    "4": 3, "4th": 3, "fourth": 3, "chautha": 3, "chauthi": 3,
    "5": 4, "5th": 4, "fifth": 4, "panchwa": 4,
    "6": 5, "6th": 5, "sixth": 5, "chhatha": 5,
}


def enforce_irctc_name_limit(name: str, max_len: int = IRCTC_MAX_NAME_LEN) -> str:
    """Ensure passenger name strictly obeys IRCTC's 16-char max length cleanly."""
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
    if kept and len(" ".join(kept)) >= 3:
        return " ".join(kept)
    return clean[:max_len].strip()


def _clean_person_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z\s]", " ", raw_name or "")
    words = [w for w in cleaned.split() if w]
    # Strip noise labels from BOTH start AND end
    while words and words[0].lower() in _NAME_NOISE_WORDS:
        words.pop(0)
    while words and words[-1].lower() in _NAME_NOISE_WORDS:
        words.pop()
    # Drop any inner forbidden connector/field words that somehow survived
    words = [w for w in words if w.lower() not in _INNER_FORBIDDEN_NAME_WORDS]
    # Re-trim edges after inner filtering
    while words and words[0].lower() in _NAME_NOISE_WORDS:
        words.pop(0)
    while words and words[-1].lower() in _NAME_NOISE_WORDS:
        words.pop()
    # Drop stray single-letter noise tokens like "m"/"f" at end
    while words and len(words[-1]) == 1 and words[-1].lower() in {"m", "f", "t", "h"}:
        words.pop()
    if not words:
        return ""
    if len("".join(words)) < 2:
        return ""
    candidate = " ".join(w.capitalize() for w in words[:3])
    return enforce_irctc_name_limit(candidate)


def _normalize_gender(raw: str | None) -> str:
    if not raw:
        return ""
    g = raw.strip().lower()
    if g in {"f", "female", "woman", "girl", "ladki"}:
        return "F"
    if g in {"m", "male", "man", "boy", "ladka"}:
        return "M"
    if g in {"t", "transgender"}:
        return "T"
    return ""


def _parse_single_passenger_segment(segment: str) -> dict[str, Any] | None:
    """Parse one passenger chunk in ANY natural human order (including WhatsApp bullets/dashes/parens)."""
    text = (segment or "").strip()
    if not text:
        return None

    # Strip WhatsApp numbering/bullets ("1. ", "2) ", "• ", "- ", "* ") and unwrap parens "(Lower)"
    text = re.sub(
        r"^\s*(?:(?:pax|passenger|psgn|person|sr\.?\s*no\.?)\s*#?\s*\d{1,2}\s*[:.)\-]?\s*|\d{1,2}\s*[.)\-:]\s*|[•▪●◦\-\*\+👉➡️]+\s*)",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    work = re.sub(r"[()\[\]{}|/]", " ", text)
    work = re.sub(r"\s+-\s+|\s*–\s*|\s*—\s*", " ", work)
    work = re.sub(r"(?:\+91[\s-]?|0)?\b[6-9]\d{9}\b", " ", work)
    work = re.sub(r"\b\d{5}\b", " ", work)

    # 1. Extract Berth
    berth = ""
    b_m = _BERTH_EXTRACT_RE.search(work)
    if b_m:
        b_key = re.sub(r"\s+", " ", b_m.group(1).strip().lower())
        berth = _BERTH_MAP.get(b_key, "")
        work = work[: b_m.start()] + " " + work[b_m.end() :]

    # 2. Extract Labeled Name FIRST (e.g. "name rohit verma age 28")
    name = ""
    n_m = _NAME_LABELED_RE.search(work)
    if n_m:
        name = _clean_person_name(n_m.group(1))
        work = work[: n_m.start()] + " " + work[n_m.end() :]

    # 3. Extract Labeled Age (e.g. "age 21", "21 yrs", "21 saal")
    age: int | None = None
    a_m = _AGE_LABELED_RE.search(work)
    if a_m:
        age_str = a_m.group(1) or a_m.group(2)
        if age_str:
            val = int(age_str)
            if 1 <= val <= 120:
                age = val
                work = work[: a_m.start()] + " " + work[a_m.end() :]

    # 4. Extract Gender (e.g. "male", "female", "M", "F")
    gender = ""
    g_m = _GENDER_EXTRACT_RE.search(work)
    if g_m:
        gender = _normalize_gender(g_m.group(1) or g_m.group(2))
        work = work[: g_m.start()] + " " + work[g_m.end() :]

    # 5. If age wasn't labeled, check standalone 1-2 digit age (ignoring ordinal/pax index)
    if age is None:
        bare_work = re.sub(
            r"\b(?:passenger|pax|psgn|person)\s*#?\s*[1-6]\b|\b[1-6](?:st|nd|rd|th)\b",
            " ",
            work,
            flags=re.IGNORECASE,
        )
        bare_age_m = re.search(r"\b(\d{1,2})\b", bare_work)
        if bare_age_m:
            val = int(bare_age_m.group(1))
            if 1 <= val <= 120:
                age = val
                work = re.sub(rf"\b{val}\b", " ", work, count=1)

    # 6. If name wasn't labeled, extract clean name from remaining alphabetic words
    if not name:
        rem = re.sub(
            r"\b(?:passenger|pax|psgn|person)\s*#?\s*[1-6]\b|\b[1-6](?:st|nd|rd|th)\b",
            " ",
            work,
            flags=re.IGNORECASE,
        )
        rem = re.sub(
            r"\b(?:class|quota|boarding|mobile|mob|phone|food|insurance)\s+[A-Za-z0-9]+\b",
            " ",
            rem,
            flags=re.IGNORECASE,
        )
        name = _clean_person_name(rem)

    if not name and age is None and not gender and not berth:
        return None

    return {
        "name": name,
        "age": age,
        "gender": gender,
        "berthPreference": berth,
    }


def _split_multi_passenger_chunks(work_for_pax: str) -> list[str]:
    """Split text into individual passenger chunks cleanly.

    Handles:
    - Newlines / semicolons
    - Conjunctions ("Amit Sharma and Rohit 28 M", "Rahul 28 M aur Priya 25 F", "Amit & Rohit")
    - Commas between people ("Rahul 28 M, Priya 25 F") WITHOUT breaking key-value single
      person ("name: Rohit Verma, age: 28, male")!
    """
    text = (work_for_pax or "").strip()
    if not text:
        return []

    # 1. Always split on newlines or semicolons first
    base_parts = [c.strip() for c in re.split(r"[\n;]+", text) if c.strip()]

    # 2. Split each part on 'and' / 'aur' / '&' / '+' ONLY when BOTH sides carry a person name
    #    (Never split "name Rohit Verma and age 28" or "mobile ... and lower berth")
    expanded: list[str] = []
    conj_re = re.compile(r"\s+(?:and|aur)\s+|\s*[&+]\s*", re.IGNORECASE)
    for part in base_parts:
        sub_parts = [s.strip() for s in conj_re.split(part) if s.strip()]
        if len(sub_parts) >= 2:
            # Verify at least 2 sub-parts actually have alphabetic person-name words (not just "age 21" / "lower berth")
            name_like_count = sum(
                1 for sp in sub_parts if _clean_person_name(
                    re.sub(
                        r"\b(?:age|umar|umra|gender|sex|berth|seat|male|female|lower|upper|middle|side|window|mobile|phone|boarding|class|quota|food|insurance)\b",
                        " ",
                        sp,
                        flags=re.IGNORECASE,
                    )
                )
            )
            if name_like_count >= 2:
                expanded.extend(sub_parts)
                continue
        expanded.append(part)

    # 3. Split on comma if parts look like distinct people (not key-value attributes of one person)
    final_chunks: list[str] = []
    for part in expanded:
        looks_like_kv_single = bool(
            re.search(r"\b(?:name|naam)\b", part, re.IGNORECASE)
            and re.search(
                r",\s*(?:age|umar|gender|berth|male|female|m|f|lower|upper|middle)\b",
                part,
                re.IGNORECASE,
            )
        )
        if looks_like_kv_single or "," not in part:
            final_chunks.append(part)
            continue
        comma_parts = [c.strip() for c in part.split(",") if c.strip()]
        if len(comma_parts) >= 2:
            # Split by comma if at least 2 parts have person-name words
            name_parts = sum(
                1 for cp in comma_parts if _clean_person_name(
                    re.sub(
                        r"\b(?:age|umar|umra|gender|sex|berth|seat|male|female|lower|upper|middle|side|window)\b",
                        " ",
                        cp,
                        flags=re.IGNORECASE,
                    )
                )
            )
            if name_parts >= 2:
                final_chunks.extend(comma_parts)
                continue
        final_chunks.append(part)

    return final_chunks


def _extract_target_pax_index(lower: str) -> int | None:
    m = re.search(r"\b(?:passenger|pax|psgn|person|row|number|no\.?)\s*#?\s*([1-6])\b", lower)
    if m:
        return int(m.group(1)) - 1
    m_ord = re.search(
        r"\b(first|1st|pehla|pehli|pehle|second|2nd|dusra|dusri|dusre|third|3rd|teesra|teesri|teesre|fourth|4th|chautha|chauthi|fifth|5th|sixth|6th)\b",
        lower,
    )
    if m_ord:
        return _ORDINAL_WORD_TO_IDX.get(m_ord.group(1))
    return None


def _extract_multiple_remove_indices(lower: str, live_pax: list[dict[str, Any]]) -> list[int]:
    """Extract 1 or more 0-based passenger indices to remove:
    - 'remove passenger 2 and 3' / '2nd aur 3rd hata do' / 'pax 2, 3 delete karo'
    - 'third passenger hata do' / 'last passenger remove karo'
    - 'Rohit ko hata do' / 'remove Amit' (matched against live_pax!)
    """
    if not re.search(r"\b(remove|delete|hata|hatao|hatado|drop|nikal|nikalo)\b", lower):
        return []

    indices: list[int] = []

    if re.search(r"\b(last|aakhri|akhri)\b", lower) and live_pax:
        indices.append(len(live_pax) - 1)

    # Match explicit numbers after passenger/pax or ordinal tokens anywhere in remove command
    for m in re.finditer(
        r"\b(?:passenger|pax|psgn|person|row|no\.?)?\s*#?\s*(1st|2nd|3rd|4th|5th|6th|first|second|third|fourth|fifth|sixth|pehla|pehli|dusra|dusri|teesra|teesri|chautha|chauthi|[1-6])\b",
        lower,
    ):
        tok = m.group(1)
        idx = _ORDINAL_WORD_TO_IDX.get(tok)
        if idx is not None and idx not in indices:
            indices.append(idx)

    # Also match by passenger name against live form context ("Amit ko hata do", "remove Rohit")
    if not indices and live_pax:
        for i, p in enumerate(live_pax):
            pname = str(p.get("name") or "").strip().lower()
            if not pname:
                continue
            first_word = pname.split()[0]
            if (len(pname) >= 3 and re.search(rf"\b{re.escape(pname)}\b", lower)) or (
                len(first_word) >= 3 and re.search(rf"\b{re.escape(first_word)}\b", lower)
            ):
                if i not in indices:
                    indices.append(i)

    return sorted(indices)


def _match_existing_passenger_by_name(
    lower: str,
    live_pax: list[dict[str, Any]],
) -> int | None:
    """If user refers to an existing passenger by name (e.g. 'Rohit ka berth lower krdo',
    'Vivek ki age 25 krdo'), return that passenger's 0-based index."""
    if not live_pax:
        return None
    # Prefer full-name match first, then unique first-name match
    for i, p in enumerate(live_pax):
        pname = str(p.get("name") or "").strip().lower()
        if len(pname) >= 3 and re.search(rf"\b{re.escape(pname)}\b", lower):
            return i
    for i, p in enumerate(live_pax):
        pname = str(p.get("name") or "").strip().lower()
        if not pname:
            continue
        first_word = pname.split()[0]
        if len(first_word) >= 3 and re.search(rf"\b{re.escape(first_word)}\b", lower):
            return i
    return None


def _get_live_passengers(active_ctx: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not active_ctx or not isinstance(active_ctx.get("passengers"), list):
        return []
    out: list[dict[str, Any]] = []
    for p in active_ctx["passengers"]:
        if not isinstance(p, dict):
            continue
        name = str(p.get("name") or "").strip()
        age_raw = p.get("age")
        age: int | None = None
        if isinstance(age_raw, (int, float)) and int(age_raw) > 0:
            age = int(age_raw)
        elif isinstance(age_raw, str) and age_raw.strip().isdigit() and int(age_raw.strip()) > 0:
            age = int(age_raw.strip())
        gender = str(p.get("gender") or "").strip().upper()
        berth = str(p.get("berthPreference") or "").strip().upper()
        if name or age is not None or gender or berth:
            out.append({
                "name": name,
                "age": age,
                "gender": gender,
                "berthPreference": berth,
            })
    return out


def inspect_active_booking_issues(active_ctx: dict[str, Any] | None) -> list[str]:
    """Inspect live booking form state and list blocking IRCTC validation issues."""
    if not active_ctx:
        return []
    issues: list[str] = []
    pax = _get_live_passengers(active_ctx)
    mobile = re.sub(r"\D", "", str(active_ctx.get("mobile") or ""))

    if not pax:
        issues.append("Kam se kam 1 passenger add karna zaroori hai (e.g. `Rohit Verma 28 M lower`).")
    else:
        seen_keys: dict[str, int] = {}
        for idx, p in enumerate(pax, start=1):
            nm = p["name"]
            if not nm or len(nm) < 3:
                issues.append(f"Passenger {idx} ka valid naam (min 3 letters) missing hai.")
            elif len(nm) > IRCTC_MAX_NAME_LEN:
                issues.append(
                    f"Passenger {idx} (`{nm}`, {len(nm)} chars) IRCTC ke **16-character limit** se zyada hai — "
                    f"chhota naam dein ya `passenger {idx} hata do` likhein."
                )
            if p["age"] is None or p["age"] < 1 or p["age"] > 120:
                issues.append(f"Passenger {idx} (`{nm or 'unnamed'}`) ki valid age missing hai.")
            if p["gender"] not in {"M", "F", "T"}:
                issues.append(f"Passenger {idx} (`{nm or 'unnamed'}`) ka gender (Male/Female) select nahi hai.")
            key = f"{nm.lower()}|{p['age'] or ''}"
            if nm and key in seen_keys:
                issues.append(
                    f"Passenger {seen_keys[key]} aur Passenger {idx} (`{nm}`) **duplicate** hain — "
                    f"`duplicate hatao` ya `passenger {idx} hata do` likhein."
                )
            elif nm:
                seen_keys[key] = idx

    if len(mobile) != 10:
        issues.append("Valid **10-digit Customer Mobile** required hai (likhein: `mobile 9876543210`).")

    return issues


def format_live_booking_snapshot(active_ctx: dict[str, Any] | None, lang: str = "hinglish") -> str:
    """Format a compact, accurate summary of what is CURRENTLY inside the open booking form."""
    if not active_ctx:
        return ""
    t_no = active_ctx.get("trainNumber") or ""
    t_cls = active_ctx.get("travelClass") or ""
    t_quota = active_ctx.get("quota") or "GN"
    mobile = str(active_ctx.get("mobile") or "").strip()
    boarding = str(active_ctx.get("boardingStation") or active_ctx.get("fromStation") or "").strip()
    pax = _get_live_passengers(active_ctx)

    header = f"**Active Form:** Train `{t_no}` ({t_cls} · {t_quota})"
    if boarding:
        header += f" · Boarding `{boarding}`"
    header += f" · Mobile `{mobile}`" if mobile else " · Mobile `Missing`"

    lines = [header]
    if pax:
        for i, p in enumerate(pax, start=1):
            nm = p["name"] or "(No Name)"
            len_warn = f" ⚠️ {len(nm)} chars (>16 IRCTC max!)" if len(nm) > IRCTC_MAX_NAME_LEN else ""
            meta = ", ".join(
                bit for bit in [
                    f"Age {p['age']}" if p["age"] is not None else "Age?",
                    p["gender"] or "Gender?",
                    p["berthPreference"] or "",
                ] if bit
            )
            lines.append(f"{i}. **{nm}** ({meta}){len_warn}")
    else:
        lines.append("• Abhi koi passenger filled nahi hai." if lang != "en" else "• No passengers added yet.")

    last_err = str(active_ctx.get("lastError") or "").strip()
    if last_err:
        lines.append(f"⚠️ **Form Error:** {last_err}")

    return "\n".join(lines)


def _lookup_saved_passenger(
    name_query: str,
    saved_passengers: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match a short or full name against the user's MongoDB savedPassengers."""
    q = (name_query or "").strip().lower()
    if len(q) < 3 or not saved_passengers:
        return None
    # Exact full-name match first
    for sp in saved_passengers:
        sn = str(sp.get("name") or "").strip().lower()
        if sn == q:
            return sp
    # First-name or prefix match next
    for sp in saved_passengers:
        sn = str(sp.get("name") or "").strip().lower()
        if not sn:
            continue
        if sn.startswith(q) or sn.split()[0] == q:
            return sp
    return None


def extract_active_booking_form_action(
    prompt: str,
    active_ctx: dict[str, Any] | None,
    session_state: dict[str, Any] | None = None,
    user_behavior: dict[str, Any] | None = None,
    user_memory: dict[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Context-aware intent & slot extractor when an inline Expert Booking Form is active.

    Uses Option-2 dialogue sessionState (`focusedPassengerIndex`, `pendingSlot`,
    `pendingPassengerIndex`) AND persisted user_behavior (`savedPassengers`,
    `lastBookingPassengers`, `lastCustomerMobile`) so follow-ups like "age 25",
    "male", "undo", "pichle booking wale passengers bhar do", or "Ramesh add karo"
    all resolve with human-grade accuracy!
    """
    if not active_ctx:
        return None, None

    raw = (prompt or "").strip()
    lower = raw.lower()
    if not raw:
        return None, None

    live_pax = _get_live_passengers(active_ctx)
    state = session_state if isinstance(session_state, dict) else {}
    behavior = user_behavior if isinstance(user_behavior, dict) else {}
    saved_pax: list[dict[str, Any]] = [
        p for p in (behavior.get("savedPassengers") or []) if isinstance(p, dict) and p.get("name")
    ]
    last_booking_pax: list[dict[str, Any]] = [
        p for p in (behavior.get("lastBookingPassengers") or []) if isinstance(p, dict) and p.get("name")
    ]
    focused_pax_idx: int | None = (
        int(state["focusedPassengerIndex"])
        if isinstance(state.get("focusedPassengerIndex"), (int, float))
        and 0 <= int(state["focusedPassengerIndex"]) < max(1, len(live_pax))
        else None
    )
    pending_slot = str(state.get("pendingSlot") or "NONE").upper()
    pending_pax_idx: int | None = (
        int(state["pendingPassengerIndex"])
        if isinstance(state.get("pendingPassengerIndex"), (int, float))
        and 0 <= int(state["pendingPassengerIndex"]) < max(1, len(live_pax))
        else focused_pax_idx
    )

    # 0.0. ESCAPE HATCH: Never hijack train search / split / nearby / next-day / return / chart / PNR queries!
    if re.search(
        r"\b(split|2\s*pnr|break\s*journey|jugaad|jugad|connecting|nearby|agla\s*din|next\s*day|parso|return\s*trip|wapsi|baaki\s*check|remaining\s*trains?|only\s*confirmed|sirf\s*confirm|sabhi\s*trains?|show\s*all\s*trains?|tatkal\s*me\s*dekho)\b"
        r"|\b[a-z\u0900-\u097F]{2,}\s+(?:to|se|->|→)\s+[a-z\u0900-\u097F]{2,}\b.*\b(kal|parso|aaj|today|tomorrow|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|train|3a|2a|1a|sl|sleeper|split|tatkal|confirm)\b"
        r"|\b\d{5}\s*(?:chart|चार्ट)\b",
        lower,
    ):
        return None, None

    # 0. 1-Step Form Undo ("undo", "undo karo", "pichla wala wapas lao", "galat ho gaya wapas karo")
    if re.fullmatch(
        r"(?:undo|undo\s*(?:karo|kro|krdo|kardo|please|pls)?|revert|wapas\s*(?:karo|kro|krdo|lao)|pichla\s*(?:wala\s*)?(?:wapas\s*)?(?:karo|kro|krdo|lao)|galat\s*ho\s*gaya\s*(?:undo|wapas)?(?:\s*karo|\s*kro)?)[\s!.]*",
        lower,
        re.IGNORECASE,
    ):
        return "BOOKING_FORM_EDIT", {"type": "UNDO_FORM"}

    # 0.2. Bare passenger number selection while editing form ("1", "2", "passenger 1", "row 2", "pehla")
    sel_m = re.fullmatch(
        r"(?:(?:passenger|pax|psgn|row|option|no\.?)\s*#?\s*)?(1st|2nd|3rd|4th|5th|6th|first|second|third|fourth|fifth|sixth|pehla|pehli|dusra|dusri|teesra|teesri|chautha|chauthi|[1-6])[\s!.]*",
        lower,
    )
    if sel_m:
        sel_idx = _ORDINAL_WORD_TO_IDX.get(sel_m.group(1))
        if sel_idx is not None and sel_idx < max(1, len(live_pax)):
            return "BOOKING_FORM_SELECT_PASSENGER", {
                "type": "SELECT_PASSENGER",
                "index": sel_idx,
            }

    # 0.3. Bare "remove" / "hata do" / "delete" when a passenger row is currently focused!
    if focused_pax_idx is not None and re.fullmatch(
        r"(?:remove|delete|hata|hatao|hata\s*do|drop|nikal\s*do|isko\s*(?:remove|delete|hata|hatao|hata\s*do)|ise\s*(?:remove|delete|hata|hatao|hata\s*do))[\s!.]*",
        lower,
    ):
        return "BOOKING_FORM_EDIT", {"type": "REMOVE_PASSENGER", "index": focused_pax_idx}

    # 0.5. Direct Pending Slot Resolution (e.g. bot asked for gender -> user just replies "male" / "m";
    #      or bot asked for age -> user just replies "25")
    if pending_slot == "PASSENGER_GENDER" and re.fullmatch(
        r"(?:male|female|transgender|m|f|t|ladka|ladki)[\s!.]*", lower
    ):
        g_norm = _normalize_gender(re.sub(r"[^a-z]", "", lower))
        if g_norm:
            return "BOOKING_FORM_EDIT", {
                "type": "PATCH_PASSENGER",
                "index": pending_pax_idx if pending_pax_idx is not None else 0,
                "passenger": {"name": "", "age": None, "gender": g_norm, "berthPreference": ""},
                "updates": {},
            }
    if pending_slot == "PASSENGER_AGE" and re.fullmatch(r"(\d{1,2})[\s!.]*", lower):
        age_val = int(re.sub(r"\D", "", lower))
        if 1 <= age_val <= 120:
            return "BOOKING_FORM_EDIT", {
                "type": "PATCH_PASSENGER",
                "index": pending_pax_idx if pending_pax_idx is not None else 0,
                "passenger": {"name": "", "age": age_val, "gender": "", "berthPreference": ""},
                "updates": {},
            }

    # Never hijack open identity/general questions while form is open
    if "?" in raw and not re.search(
        r"\b(confirm|confrim|proceed|review|mobile|boarding|class|quota|food|insurance|passenger|pax|edit|change|update|age|berth|form|bhara|kya\s+hai|status|check)\b",
        lower,
    ):
        return None, None
    if re.search(
        r"\b(what\s+is\s+my\s+name|mera\s+naam\s+kya|who\s+are\s+you|what\s+is\s+your\s+name|tumhara\s+naam|who\s+made\s+you|kisne\s+banaya)\b",
        lower,
    ):
        return None, None

    # 0.7. Repeat / Last Booking Passengers Auto-Fill
    #      ("pichle booking wale passengers bhar do", "repeat passengers", "last passengers fill karo", "same passengers")
    if re.search(
        r"\b(repeat|pichle|pichli|purane|purani|previous|last|same)\s+(?:booking\s+)?(?:wale\s+|wali\s+)?(?:passengers?|pax|log|naam|details?)\b"
        r"|\b(?:passengers?|pax)\s+(?:repeat|wahi|same|pichle\s+wale)\b",
        lower,
    ):
        source_pax = last_booking_pax or saved_pax[:4]
        if source_pax:
            fill_pax = [
                {
                    "name": enforce_irctc_name_limit(str(p.get("name") or "")),
                    "age": int(p["age"]) if isinstance(p.get("age"), (int, float)) else None,
                    "gender": str(p.get("gender") or "").upper(),
                    "berthPreference": str(p.get("berthPreference") or "").upper(),
                }
                for p in source_pax[:6]
                if p.get("name")
            ]
            repeat_updates: dict[str, Any] = {}
            cur_mob = re.sub(r"\D", "", str(active_ctx.get("mobile") or ""))
            saved_mob = re.sub(r"\D", "", str(behavior.get("lastCustomerMobile") or ""))
            if len(cur_mob) != 10 and len(saved_mob) == 10:
                repeat_updates["mobile"] = saved_mob
            return "BOOKING_FORM_EDIT", {
                "type": "REPLACE_PASSENGERS",
                "passengers": fill_pax,
                "updates": repeat_updates,
                "fromSavedRepeat": True,
            }
        return "BOOKING_FORM_EDIT_HELP", {"type": "NO_SAVED_PASSENGERS"}

    # 0.75. GST Paste / Apply Saved GST / Remove GST inside open booking form!
    mem_facts = user_memory if isinstance(user_memory, dict) else {}
    saved_gst = mem_facts.get("savedGst") if isinstance(mem_facts.get("savedGst"), dict) else None
    pasted_gst, _ = extract_gst_details(raw)
    if pasted_gst and pasted_gst.get("gstNumber"):
        wants_save_gst = bool(re.search(r"\b(?:yaad\s*rakh\w*|remember|save|store)\b", lower))
        return "BOOKING_FORM_EDIT", {
            "type": "UPDATE_FORM",
            "gstData": pasted_gst,
            **({"saveGstToMemory": True} if wants_save_gst else {}),
        }
    if re.search(r"\b(?:gst|gstin)\b.*\b(?:hata|remove|clear|delete|mat\s+laga)\b|\b(?:remove|clear|delete)\s+gst\b", lower):
        return "BOOKING_FORM_EDIT", {"type": "UPDATE_FORM", "clearGst": True}
    if re.search(r"\b(?:saved\s+|mera\s+|my\s+)?gst\s*(?:laga\s*do|lagao|add\s*kar|apply|fill|bhar\s*do|daal\s*do|use)\b|\b(?:apply|use|add)\s+(?:saved\s+|my\s+)?gst\b", lower):
        if saved_gst and saved_gst.get("gstNumber"):
            return "BOOKING_FORM_EDIT", {"type": "UPDATE_FORM", "gstData": saved_gst}
        return "BOOKING_FORM_EDIT_HELP", {"type": "NO_SAVED_GST"}

    # 1. Explicit Form Confirmation -> CHECK LIVE FORM ISSUES FIRST!
    if re.fullmatch(
        r"(?:confirm|confrim|confrm|confirm\s*(?:karo|kro|krdo|kardo|please|pls|hai)?|haan|ha|han|haan\s*confirm|haan\s*book\s*(?:karo|kro|krdo)?|yes|yes\s*confirm|proceed|review|review\s*(?:dikhao|open|karo|kro|modal)?|done|ok\s*(?:confirm|book|proceed|done)?|pay|book\s*confirm|aage\s*badho|final\s*karo|sab\s*sahi\s*hai|सब\s*सही\s*है|कन्फर्म|हाँ|आगे\s*बढ़ो)[\s!.]*",
        lower,
        re.IGNORECASE,
    ):
        # Only pre-validate if live form telemetry was sent by the frontend
        has_live_telemetry = "passengers" in active_ctx or "mobile" in active_ctx
        if has_live_telemetry:
            issues = inspect_active_booking_issues(active_ctx)
            if issues:
                return "BOOKING_FORM_VALIDATION_BLOCK", {
                    "type": "VALIDATION_BLOCK",
                    "issues": issues,
                }
        return "BOOKING_FORM_CONFIRM", {"type": "CONFIRM_FORM"}

    # 2. Extract ALL form-level fields FIRST so compound multi-action commands work atomically!
    #    (e.g. "train 12249 krdo, class 2A krdo, no food aur passenger 2 hata do")
    updates: dict[str, Any] = {}
    work_for_pax = raw

    mob_m = re.search(r"(?:\+91[\s-]?|0)?\b([6-9]\d{9})\b", raw)
    if mob_m:
        updates["mobile"] = mob_m.group(1)
        work_for_pax = re.sub(
            r"(?:(?:customer\s*)?(?:mobile|mob|phone|number|no\.?)\s*(?:change|update|set)?\s*[:=-]?\s*)?(?:\+91[\s-]?|0)?\b[6-9]\d{9}\b",
            " ",
            work_for_pax,
            flags=re.IGNORECASE,
        )

    brd_m = re.search(
        r"\bboarding(?:\s+station|\s+point)?\s*(?:change|update|set|to|:|=)?\s*([a-z]{2,5})\b",
        raw,
        re.IGNORECASE,
    )
    if brd_m and brd_m.group(1).lower() not in {"point", "station", "change", "karo", "krdo", "kardo", "update", "set"}:
        updates["boardingStation"] = brd_m.group(1).upper()
        work_for_pax = work_for_pax[: brd_m.start()] + " " + work_for_pax[brd_m.end() :]

    if re.search(r"\b(class|coach|badal|badlo|change|switch|krdo|kardo|karo|kro|set|lga|laga|me|mein)\b", lower):
        for pat, cls_code in _CLASS_PATTERNS:
            if cls_code == "SL" and not re.search(r"\b(class\s*sl|sl\s*class|sleeper|sliper|स्लीपर)\b", lower):
                continue
            cm = re.search(pat, lower, re.IGNORECASE)
            if cm:
                updates["travelClass"] = cls_code
                work_for_pax = re.sub(pat, " ", work_for_pax, count=1, flags=re.IGNORECASE)
                break

    if re.search(r"\b(quota|quata|qota|senior\s*citizen|ladies|tatkal|general|tq|gn|ss|ld)\b", lower) and not re.search(
        r"\b(kya|kitne|rule|timing|kab)\b", lower
    ):
        if re.search(r"\b(ss|senior\s*citizen)\b", lower):
            updates["quota"] = "SS"
        elif re.search(r"\b(ld|ladies)\b", lower):
            updates["quota"] = "LD"
        elif re.search(r"\b(tq|tatkal)\b", lower):
            updates["quota"] = "TQ"
        elif re.search(r"\b(gn|general)\b", lower):
            updates["quota"] = "GN"

    if re.search(
        r"\b(?:no\s*(?:food|meal)|dont\s*want\s*(?:food|meal)|don't\s*want\s*(?:food|meal)|without\s*(?:food|meal)|bina\s*(?:food|khane|khana)|(?:food|meal|khana)\s*(?:nahi|nhi|nai|mat|off|hata|hatao|remove|cancel|band)|(?:nahi|nhi|mat)\s*(?:lena|chahiye|chaiye)\s*(?:food|meal|khana)|(?:food|meal|khana)\s*(?:nahi|nhi|mat)\s*(?:lena|chahiye|chaiye))\b",
        lower,
    ):
        updates["dontWantFood"] = True
        updates["foodChoice"] = "D"
    elif re.search(r"\b(?:non[\s-]?veg)\b", lower):
        updates["dontWantFood"] = False
        updates["foodChoice"] = "N"
    elif re.search(r"\b(?:jain\s*(?:food|meal|khana)?)\b", lower):
        updates["dontWantFood"] = False
        updates["foodChoice"] = "J"
    elif re.search(r"\b(?:veg\s*(?:food|meal|khana)?|want\s*(?:food|meal)|(?:food|meal|khana)\s*(?:chahiye|lena|on|add|include|laga))\b", lower):
        updates["dontWantFood"] = False
        updates["foodChoice"] = "V"

    if re.search(r"\b(no\s*insurance|insurance\s*(?:off|nahi|nhi|hata|remove|mat|false|band))\b", lower):
        updates["travelInsurance"] = False
    elif re.search(r"\b(insurance\s*(?:on|chahiye|add|yes|true|laga|lena))\b", lower):
        updates["travelInsurance"] = True

    if re.search(r"\bauto[\s-]?upgrade\s*(?:off|nahi|nhi|hata|remove|mat|false|band)\b", lower):
        updates["autoUpgrade"] = False
    elif re.search(r"\bauto[\s-]?upgrade\b", lower):
        updates["autoUpgrade"] = True

    if re.search(r"\bbook\s*if\s*confirm\s*(?:off|nahi|nhi|hata|remove|mat|false|band)\b", lower):
        updates["bookIfConfirm"] = False
    elif re.search(r"\b(?:book\s*if\s*confirm|sirf\s*confirm\s*ho\s*(?:to|tabhi)\s*book)\b", lower):
        updates["bookIfConfirm"] = True

    # 2a. Detect Train Switch ("train 12958 krdo", "2nd train lga do", "train change kro")
    switch_train: dict[str, Any] | None = None
    ask_train = False
    if re.search(r"\b(?:train|gadi|gaadi)\b", lower) and re.search(
        r"\b(?:change|badal|badlo|switch|dusri|doosri|other|another|aur|select|lga|laga|krdo|kardo|karo|kro|choose|dikhao)\b",
        lower,
    ) and not re.search(r"\b(?:se\s+[a-z]{2,}|to\s+[a-z]{2,}|split|2\s*pnr|kal|parso|tomorrow)\b", lower):
        trn_num_m = re.search(r"\b(\d{5})\b", raw)
        if trn_num_m:
            switch_train = {"trainNumber": trn_num_m.group(1)}
        else:
            ord_train_map = [
                (r"\b(?:1st|first|pehli|pahli)\s+train\b", 0),
                (r"\b(?:2nd|second|dusri|doosri)\s+train\b", 1),
                (r"\b(?:3rd|third|teesri|tisri)\s+train\b", 2),
                (r"\b(?:4th|fourth|chauthi)\s+train\b", 3),
                (r"\b(?:5th|fifth|panchvi)\s+train\b", 4),
            ]
            if not re.search(r"\b(?:dusri\s+train\s+(?:dikhao|batao|change|chahiye|dekhni)|koi\s+aur\s+train)\b", lower):
                for op, oidx in ord_train_map:
                    if re.search(op, lower):
                        switch_train = {"trainIndex": oidx}
                        break
            if switch_train is None:
                ask_train = True

    # 2b. Detect Clear ALL passengers / Dedup / Remove specific passengers
    clear_all_pax = bool(
        re.search(
            r"\b(?:clear|reset|remove|delete|hata|hatao|khali)\s+(?:all|sab|sabhi|saare|sare|sabko)\s*(?:passengers?|pax|form)?\b"
            r"|\b(?:all|sab|sabhi|saare|sare|sabko)\s+(?:passengers?|pax)\s*(?:clear|reset|remove|delete|hata|hatao|khali)\b"
            r"|\b(?:clear|reset)\s+(?:passengers?|pax)\b|\bform\s+khali\b",
            lower,
        )
    )
    dedup_pax = bool(
        re.search(r"\b(duplicate|duplicates|double|same\s+passenger|same\s+name|same\s+naam)\b", lower)
        and re.search(r"\b(remove|delete|hata|hatao|fix|thik|theek|clean|clear|drop)\b", lower)
    )
    rem_indices = [] if clear_all_pax else _extract_multiple_remove_indices(lower, live_pax)

    # 2c. Compound MULTI_ACTION resolution (when 2+ distinct actions appear in one message!)
    compound_count = (
        (1 if switch_train else 0)
        + (1 if (clear_all_pax or dedup_pax or rem_indices) else 0)
        + (1 if updates else 0)
    )
    if compound_count >= 2:
        multi_payload: dict[str, Any] = {"type": "MULTI_ACTION"}
        if switch_train:
            multi_payload["switchTrain"] = switch_train
        if updates:
            multi_payload["updates"] = updates
        if clear_all_pax:
            multi_payload["clearAll"] = True
        if dedup_pax:
            multi_payload["dedup"] = True
        if rem_indices:
            multi_payload["removeIndices"] = rem_indices
        return "BOOKING_FORM_MULTI_ACTION", multi_payload

    # Single-action fast returns (100% backward compatible!)
    if switch_train:
        return "BOOKING_FORM_SWITCH_TRAIN", {"type": "SWITCH_TRAIN", **switch_train}
    if ask_train and not updates:
        return "BOOKING_FORM_ASK_TRAIN", {"type": "ASK_TRAIN"}
    if clear_all_pax:
        return "BOOKING_FORM_EDIT", {"type": "REPLACE_PASSENGERS", "passengers": [], "updates": {}, "clearedAll": True}
    if dedup_pax:
        return "BOOKING_FORM_EDIT", {"type": "DEDUP_PASSENGERS"}
    if rem_indices:
        if len(rem_indices) == 1:
            return "BOOKING_FORM_EDIT", {"type": "REMOVE_PASSENGER", "index": rem_indices[0]}
        return "BOOKING_FORM_EDIT", {"type": "REMOVE_PASSENGERS", "indices": rem_indices}

    # Generic "class change kro" / "quota change kro" (when user didn't name which class/quota!)
    if not updates.get("travelClass") and re.search(r"\b(?:class|coach)\b", lower) and re.search(
        r"\b(?:change|badal|badlo|switch|karo|kro|krdo|kardo|dikhao|option|options)\b", lower
    ):
        return "BOOKING_FORM_ASK_CLASS", {"type": "ASK_CLASS"}
    if not updates.get("quota") and re.search(r"\b(?:quota|quata|qota)\b", lower) and re.search(
        r"\b(?:change|badal|badlo|switch|karo|kro|krdo|kardo|dikhao|option|options)\b", lower
    ):
        return "BOOKING_FORM_ASK_QUOTA", {"type": "ASK_QUOTA"}

    # 4. Extract passenger add/update/replace intent!
    target_idx = _extract_target_pax_index(lower)
    is_explicit_replace = bool(
        re.search(r"\b(only|sirf|replace(?:\s+all|\s+passengers?)?|sirf\s+yahi|bas\s+yahi)\b", lower)
    )
    is_explicit_add = bool(
        re.search(r"\b(add\s+(?:a\s+|new\s+|ek\s+)?(?:passenger|pax)?|(?:passenger|pax)\s+add|ek\s+aur\s+(?:passenger|pax)|new\s+passenger|jodo|jod\s+do|add\s+(?:karo|kro|krdo|kardo)|(?:karo|kro|krdo|kardo)\s+add)\b", lower)
    )
    # Check if user explicitly mentions a saved repeat passenger by name (e.g. "Ramesh add karo", "Sunita bharo")
    mentions_saved_pax = bool(
        saved_pax
        and re.search(r"\b(add|bharo|bhar|daalo|dalo|dal|fill|jodo|rakho|le\s+lo|lo)\b", lower)
        and any(
            re.search(rf"\b{re.escape(str(sp.get('name') or '').split()[0].lower())}\b", lower)
            for sp in saved_pax
            if len(str(sp.get("name") or "").split()[0]) >= 3
        )
    )
    has_pax_signal = bool(
        is_explicit_add
        or is_explicit_replace
        or mentions_saved_pax
        or target_idx is not None
        or re.search(r"\b(name|naam|nam|age|umar|umra|gender|berth|passenger|pax|male|female|lower|upper|middle|side\s*lower|side\s*upper)\b", lower)
        or re.search(r"\b[A-Za-z]{2,20}(?:\s+[A-Za-z]{2,20}){0,2}\s+\d{1,2}\b", work_for_pax)
    )
    if re.search(r"\b(hi|hello|hey|namaste|thanks|bye|joke|shayari|weather|tatkal|split|chart|pnr|se\s+[a-z]{2,}\s+kal|to\s+[a-z]{2,}\s+tomorrow)\b", lower):
        has_pax_signal = False

    parsed_passengers: list[dict[str, Any]] = []
    if has_pax_signal:
        chunks = _split_multi_passenger_chunks(work_for_pax)
        for chunk in chunks[:6]:
            p = _parse_single_passenger_segment(chunk)
            if p and (p["name"] or p["age"] is not None or p["gender"] or p["berthPreference"]):
                if (
                    len(chunks) == 1
                    and p["name"]
                    and p["age"] is None
                    and not p["gender"]
                    and not p["berthPreference"]
                    and not re.search(r"\b(name|naam|nam|passenger|pax|add|edit|change|update|only|sirf|replace|first|second|third|1st|2nd|3rd|pehla|dusra|teesra)\b", lower)
                ):
                    continue
                parsed_passengers.append(p)

        # Shared trailing attributes inheritance for multi-person phrases like:
        # "Amit Sharma and Rohit 28 M" -> chunk 1 has name "Amit Sharma" (no age/gender),
        # chunk 2 has name "Rohit", age 28, gender M -> inherit shared age/gender ONLY when
        # earlier chunks have a name and zero age/gender!
        if len(parsed_passengers) >= 2:
            tail_age = next((p["age"] for p in reversed(parsed_passengers) if p["age"] is not None), None)
            tail_gender = next((p["gender"] for p in reversed(parsed_passengers) if p["gender"]), "")
            tail_berth = next((p["berthPreference"] for p in reversed(parsed_passengers) if p["berthPreference"]), "")
            any_missing_age = any(p["name"] and p["age"] is None for p in parsed_passengers)
            # Only share age if EXACTLY ONE chunk carried an age (e.g. "Amit and Rohit 28 M")
            ages_present = [p["age"] for p in parsed_passengers if p["age"] is not None]
            genders_present = [p["gender"] for p in parsed_passengers if p["gender"]]
            if any_missing_age and len(ages_present) == 1 and tail_age is not None:
                for p in parsed_passengers:
                    if p["name"] and p["age"] is None:
                        p["age"] = tail_age
            if len(genders_present) == 1 and tail_gender:
                for p in parsed_passengers:
                    if p["name"] and not p["gender"]:
                        p["gender"] = tail_gender
            if tail_berth and sum(1 for p in parsed_passengers if p["berthPreference"]) == 1:
                for p in parsed_passengers:
                    if p["name"] and not p["berthPreference"]:
                        p["berthPreference"] = tail_berth

        # Repeat Passenger Auto-Fill Enrichment:
        # If user wrote "Ramesh add karo" or "Ramesh aur Sunita add karo" (name only, missing age/gender),
        # auto-populate their saved full name, age, gender & berth from MongoDB savedPassengers!
        if saved_pax:
            for p in parsed_passengers:
                if p["name"] and (p["age"] is None or not p["gender"]):
                    sp = _lookup_saved_passenger(p["name"], saved_pax)
                    if sp:
                        if not re.search(r"\b(name|naam)\b", lower):
                            p["name"] = enforce_irctc_name_limit(str(sp.get("name") or p["name"]))
                        if p["age"] is None and isinstance(sp.get("age"), (int, float)):
                            p["age"] = int(sp["age"])
                        if not p["gender"] and sp.get("gender"):
                            p["gender"] = str(sp["gender"]).upper()
                        if not p["berthPreference"] and sp.get("berthPreference"):
                            p["berthPreference"] = str(sp["berthPreference"]).upper()

    # 5. Build crisp, context-aware structured bookingFormAction!
    if parsed_passengers:
        # 5a. Explicit full replace ("sirf Amit 30 M aur Rohit 28 M rakho", "only Rohit Verma 28 M")
        if is_explicit_replace and all(p["name"] for p in parsed_passengers):
            return "BOOKING_FORM_EDIT", {
                "type": "REPLACE_PASSENGERS",
                "passengers": parsed_passengers,
                "updates": updates,
            }

        # 5b. Context-aware target matching by existing passenger name ("Rohit ka berth lower krdo", "Amit ki age 26 krdo")
        if len(parsed_passengers) == 1 and target_idx is None and not is_explicit_add and live_pax:
            matched_idx = _match_existing_passenger_by_name(lower, live_pax)
            if matched_idx is not None:
                # If user wrote "Rohit ka berth lower krdo", don't overwrite full name "Rohit Verma" with short "Rohit"
                existing_name = str(live_pax[matched_idx].get("name") or "")
                cand_name = parsed_passengers[0]["name"]
                if (
                    cand_name
                    and existing_name
                    and existing_name.lower().startswith(cand_name.lower())
                    and len(existing_name) > len(cand_name)
                    and not re.search(r"\b(name|naam)\b", lower)
                ):
                    parsed_passengers[0]["name"] = existing_name
                target_idx = matched_idx

        # 5c. Targeted single-row patch (explicit index, matched existing name, or partial field)
        is_partial_patch = (
            len(parsed_passengers) == 1
            and not is_explicit_add
            and (
                target_idx is not None
                or not parsed_passengers[0]["name"]
                or (
                    parsed_passengers[0]["age"] is None
                    and not parsed_passengers[0]["gender"]
                    and not parsed_passengers[0]["berthPreference"]
                )
            )
        )
        if is_partial_patch:
            # Option-2 Focused Passenger Memory: if user didn't name/index a row (e.g. "age 26", "lower berth"),
            # default to the passenger row they MOST RECENTLY edited (`focused_pax_idx`) instead of blindly row 0!
            default_idx = focused_pax_idx if focused_pax_idx is not None else 0
            return "BOOKING_FORM_EDIT", {
                "type": "PATCH_PASSENGER",
                "index": target_idx if target_idx is not None else default_idx,
                "passenger": parsed_passengers[0],
                "updates": updates,
            }

        # 5d. Smart deduping upsert ("Amit Sharma and Rohit 28 M", "add passenger Rahul 28 M")
        return "BOOKING_FORM_EDIT", {
            "type": "UPSERT_PASSENGERS",
            "mode": "append" if is_explicit_add else "upsert_smart",
            "passengers": parsed_passengers,
            "updates": updates,
        }

    if updates:
        return "BOOKING_FORM_EDIT", {"type": "UPDATE_FORM", **updates}

    # 6. User explicitly asked to edit OR inspect the active booking form
    #    (Careful: NEVER hijack generic "split check kro" or "agla din check kro"!)
    if re.fullmatch(r"(?:edit|edit\s*form|form\s*edit|edit\s*(?:karo|kro|krdo|kardo))[\s!.]*", lower):
        return "BOOKING_FORM_EDIT_HELP", {"type": "EDIT_HELP"}
    if re.search(r"\b(edit|change|update|modify|badal|bhar|fill|dikhao|show|check|status|bhara)\b", lower) and re.search(
        r"\b(form|passenger|passengers|pax|booking\s*form|kya\s+bhara|details\s+dikhao|form\s+status)\b",
        lower,
    ):
        return "BOOKING_FORM_EDIT_HELP", {"type": "EDIT_HELP"}

    return None, None
