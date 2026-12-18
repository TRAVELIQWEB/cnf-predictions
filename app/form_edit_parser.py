"""Human-accurate natural-language Booking Form Editor & Passenger Parser.

Cleanly parses messy Hinglish/Hindi/English edits while an Inline Expert Booking
Form is open — stripping label words ("name", "naam", "age", "umar", "gender",
"berth", "passenger", "krdo", etc.) so they NEVER leak into passenger names!
"""
from __future__ import annotations

import re
from typing import Any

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
    "name", "naam", "nam", "full", "fullname", "passenger", "passengers", "pax", "psgn",
    "add", "edit", "update", "change", "set", "fill", "bharo", "bhar", "daal", "daalo", "dal", "dalo",
    "krdo", "kardo", "karo", "kro", "kar", "do", "de", "dena", "kijiye", "please", "pls", "plz",
    "bhai", "yaar", "sir", "ji", "ek", "aur", "and", "or", "with", "for", "of", "to", "is", "hai", "he",
    "ka", "ki", "ke", "ko", "me", "mein", "pe", "par", "form", "details", "detail", "info",
    "mr", "mrs", "ms", "miss", "shri", "smt", "dr", "md", "first", "second", "third", "fourth",
    "1st", "2nd", "3rd", "4th", "pehla", "pehli", "dusra", "dusri", "teesra", "teesri",
    "age", "umar", "umra", "yr", "yrs", "year", "years", "saal", "sal", "old",
    "gender", "sex", "berth", "seat", "preference", "pref", "choice",
    "male", "female", "man", "woman", "boy", "girl", "ladka", "ladki", "transgender",
    "lower", "upper", "middle", "side", "window", "lb", "mb", "ub", "su", "ws",
    "mobile", "mob", "phone", "number", "no", "boarding", "station", "class", "quota",
    "food", "meal", "khana", "insurance", "coach",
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
    r"([A-Za-z][A-Za-z.\s]{1,42}?)(?=\s*(?:,|;|\band\b|\baur\b|\bage\b|\bumar\b|\bumra\b|\bgender\b|\bsex\b|\bberth\b|\bseat\b|\bmobile\b|\bmob\b|\bphone\b|\bclass\b|\bquota\b|\bboarding\b|\bmale\b|\bfemale\b|\blower\b|\bupper\b|\bmiddle\b|\bside\b|\bkrdo\b|\bkardo\b|\bkaro\b|\bkro\b|\bset\b|\bupdate\b|\b\d{1,2}\b|$))",
    re.IGNORECASE,
)


def _clean_person_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z\s]", " ", raw_name or "")
    words = [w for w in cleaned.split() if w]
    # Strip noise labels from BOTH start AND end (never keep "Name", "Age", "Krdo", etc.)
    while words and words[0].lower() in _NAME_NOISE_WORDS:
        words.pop(0)
    while words and words[-1].lower() in _NAME_NOISE_WORDS:
        words.pop()
    # Also drop stray single-letter noise tokens like "m"/"f" at end
    while words and len(words[-1]) == 1 and words[-1].lower() in {"m", "f", "t", "h"}:
        words.pop()
    if not words:
        return ""
    # Reject if every remaining word is noise or too short
    if len("".join(words)) < 2:
        return ""
    return " ".join(w.capitalize() for w in words[:4])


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
    """Parse one passenger chunk in ANY natural human order:
    - 'name achal singh age 21'
    - 'name: Achal Singh, age: 21, gender: M, berth: lower'
    - 'Achal Singh 21 M lower'
    - 'Achal Singh 21'
    - 'age 21 name Achal Singh male'
    """
    text = (segment or "").strip()
    if not text:
        return None

    # Strip any 10-digit mobile numbers so they don't confuse age extraction
    work = re.sub(r"(?:\+91[\s-]?|0)?\b[6-9]\d{9}\b", " ", text)
    # Strip explicit 5-digit train numbers
    work = re.sub(r"\b\d{5}\b", " ", work)

    # 1. Extract Berth
    berth = ""
    b_m = _BERTH_EXTRACT_RE.search(work)
    if b_m:
        b_key = re.sub(r"\s+", " ", b_m.group(1).strip().lower())
        berth = _BERTH_MAP.get(b_key, "")
        work = work[: b_m.start()] + " " + work[b_m.end() :]

    # 2. Extract Labeled Name FIRST (e.g. "name achal singh age 21")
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

    # 5. If age wasn't labeled, check standalone 1-2 digit age (ignoring ordinal like "1st" or "pax 1")
    if age is None:
        # Remove ordinal passenger index tokens like "pax 1", "passenger 2" before scanning bare age
        bare_work = re.sub(r"\b(?:passenger|pax|psgn|person)\s*#?\s*[1-6]\b", " ", work, flags=re.IGNORECASE)
        bare_age_m = re.search(r"\b(\d{1,2})\b", bare_work)
        if bare_age_m:
            val = int(bare_age_m.group(1))
            if 1 <= val <= 120:
                age = val
                # Remove that exact number token from work
                work = re.sub(rf"\b{val}\b", " ", work, count=1)

    # 6. If name wasn't labeled, extract clean name from remaining alphabetic words
    if not name:
        # Remove passenger index & filler tokens
        rem = re.sub(r"\b(?:passenger|pax|psgn|person)\s*#?\s*[1-6]\b", " ", work, flags=re.IGNORECASE)
        rem = re.sub(r"\b(?:class|quota|boarding|mobile|mob|phone|food|insurance)\s+[A-Za-z0-9]+\b", " ", rem, flags=re.IGNORECASE)
        name = _clean_person_name(rem)

    if not name and age is None and not gender and not berth:
        return None

    return {
        "name": name,
        "age": age,
        "gender": gender,
        "berthPreference": berth,
    }


def _extract_target_pax_index(lower: str) -> int | None:
    m = re.search(r"\b(?:passenger|pax|psgn|person)\s*#?\s*([1-6])\b", lower)
    if m:
        return int(m.group(1)) - 1
    if re.search(r"\b(first|1st|pehla|pehli)\s+(?:passenger|pax)\b", lower):
        return 0
    if re.search(r"\b(second|2nd|dusra|dusri)\s+(?:passenger|pax)\b", lower):
        return 1
    if re.search(r"\b(third|3rd|teesra|teesri)\s+(?:passenger|pax)\b", lower):
        return 2
    if re.search(r"\b(fourth|4th|chautha|chauthi)\s+(?:passenger|pax)\b", lower):
        return 3
    return None


def extract_active_booking_form_action(
    prompt: str,
    active_ctx: dict[str, Any] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Backend-driven intent & slot extractor when an inline Expert Booking Form is active.

    Handles:
    - Confirming the form ("confirm", "haan confirm", "review dikhao", "proceed")
    - Vague edit help ("edit kro form", "form change krna h")
    - Removing a passenger ("remove passenger 2", "pax 2 hata do")
    - Natural passenger add/edit ("name achal singh age 21", "Achal Singh 21 M lower",
      "passenger 1 name Achal Singh krdo", "age 25 krdo", multi-passenger comma list)
    - Form fields (mobile, boarding, class, quota, food, travel insurance) — even combined!
    - Normal conversation/questions while form is open -> returns (None, None) so AI chats normally!
    """
    if not active_ctx:
        return None, None

    raw = (prompt or "").strip()
    lower = raw.lower()
    if not raw:
        return None, None

    # Never hijack open questions ("what is my name?", "who made you?", "3e vs 3a?")
    if "?" in raw and not re.search(
        r"\b(confirm|confrim|proceed|review|mobile|boarding|class|quota|food|insurance|passenger|pax|edit|change|update|age|berth)\b",
        lower,
    ):
        return None, None
    if re.search(
        r"\b(what\s+is\s+my\s+name|mera\s+naam\s+kya|who\s+are\s+you|what\s+is\s+your\s+name|tumhara\s+naam|who\s+made\s+you|kisne\s+banaya)\b",
        lower,
    ):
        return None, None

    # 1. Explicit Form Confirmation -> open Review Modal (and then IRCTC in New Tab)
    if re.fullmatch(
        r"(?:confirm|confrim|confrm|confirm\s*(?:karo|kro|krdo|kardo|please|pls|hai)?|haan|ha|han|haan\s*confirm|haan\s*book\s*(?:karo|kro|krdo)?|yes|yes\s*confirm|proceed|review|review\s*(?:dikhao|open|karo|kro|modal)?|done|ok\s*(?:confirm|book|proceed|done)?|pay|book\s*confirm|aage\s*badho|final\s*karo|sab\s*sahi\s*hai|सब\s*सही\s*है|कन्फर्म|हाँ|आगे\s*बढ़ो)[\s!.]*",
        lower,
        re.IGNORECASE,
    ):
        return "BOOKING_FORM_CONFIRM", {"type": "CONFIRM_FORM"}

    # 2. Remove / delete a passenger ("remove passenger 2", "pax 2 hata do")
    rem_m = re.search(
        r"\b(?:remove|delete|hata|hatao|drop)\s+(?:passenger|pax|psgn)?\s*#?([1-6])\b"
        r"|\b(?:passenger|pax|psgn)\s*#?([1-6])\s+(?:remove|delete|hata|hatao|hata\s*do)\b",
        lower,
    )
    if rem_m:
        idx_num = int(rem_m.group(1) or rem_m.group(2)) - 1
        return "BOOKING_FORM_EDIT", {"type": "REMOVE_PASSENGER", "index": max(0, idx_num)}

    # 3. Extract non-passenger form-level fields (mobile, boarding, class, quota, food, insurance)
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

    if re.search(r"\b(class|coach|badal|change|switch|krdo|kardo|karo|kro|set)\b", lower):
        # Avoid confusing "SL" berth ("side lower" / "sl") with Sleeper class unless "class" or "sleeper" is explicit
        for pat, cls_code in _CLASS_PATTERNS:
            if cls_code == "SL" and not re.search(r"\b(class\s*sl|sl\s*class|sleeper|sliper|स्लीपर)\b", lower):
                continue
            cm = re.search(pat, lower, re.IGNORECASE)
            if cm:
                updates["travelClass"] = cls_code
                work_for_pax = re.sub(pat, " ", work_for_pax, count=1, flags=re.IGNORECASE)
                break

    if re.search(r"\b(quota|senior\s*citizen|ladies|tatkal|general)\b", lower) and not re.search(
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
        r"\b(no\s*food|dont\s*want\s*food|don't\s*want\s*food|food\s*(?:nahi|nhi|mat|off|hata|remove)|khana\s*(?:nahi|nhi|mat))\b",
        lower,
    ):
        updates["dontWantFood"] = True
    elif re.search(r"\b(want\s*food|food\s*(?:chahiye|on|add|include)|khana\s*chahiye)\b", lower):
        updates["dontWantFood"] = False

    if re.search(r"\b(no\s*insurance|insurance\s*(?:off|nahi|nhi|hata|remove|mat|false))\b", lower):
        updates["travelInsurance"] = False
    elif re.search(r"\b(insurance\s*(?:on|chahiye|add|yes|true|laga))\b", lower):
        updates["travelInsurance"] = True

    # 4. Extract passenger add/update intent!
    target_idx = _extract_target_pax_index(lower)
    is_explicit_add = bool(
        re.search(r"\b(add\s+(?:a\s+|new\s+|ek\s+)?(?:passenger|pax)|(?:passenger|pax)\s+add|ek\s+aur\s+(?:passenger|pax)|new\s+passenger)\b", lower)
    )
    has_pax_signal = bool(
        is_explicit_add
        or target_idx is not None
        or re.search(r"\b(name|naam|nam|age|umar|umra|gender|berth|passenger|pax|male|female|lower|upper|middle|side\s*lower|side\s*upper)\b", lower)
        or re.search(r"\b[A-Za-z]{2,20}(?:\s+[A-Za-z]{2,20}){0,2}\s+\d{1,2}\b", work_for_pax)
    )
    # Guard: don't misinterpret greetings/chit-chat/route search as a passenger name
    if re.search(r"\b(hi|hello|hey|namaste|thanks|bye|joke|shayari|weather|tatkal|split|chart|pnr|se\s+[a-z]{2,}\s+kal|to\s+[a-z]{2,}\s+tomorrow)\b", lower):
        has_pax_signal = False

    parsed_passengers: list[dict[str, Any]] = []
    if has_pax_signal:
        # Support multi-passenger input split by newline, semicolon, or comma when comma separates distinct people
        # (Careful: "name: Achal Singh, age: 21, male" is ONE person, NOT 3 people!)
        looks_like_key_value_single = bool(
            re.search(r"\b(?:name|naam)\b", work_for_pax, re.IGNORECASE)
            and re.search(r",\s*(?:age|umar|gender|berth|male|female|m|f|lower|upper|middle)\b", work_for_pax, re.IGNORECASE)
        )
        if looks_like_key_value_single:
            chunks = [work_for_pax]
        elif "\n" in work_for_pax or ";" in work_for_pax:
            chunks = [c.strip() for c in re.split(r"[\n;]+", work_for_pax) if c.strip()]
        else:
            comma_parts = [c.strip() for c in work_for_pax.split(",") if c.strip()]
            # Split by comma only if at least 2 parts each look like a person with an age
            if len(comma_parts) >= 2 and sum(1 for c in comma_parts if re.search(r"\b\d{1,2}\b", c)) >= 2:
                chunks = comma_parts
            else:
                chunks = [work_for_pax]

        for chunk in chunks[:6]:
            p = _parse_single_passenger_segment(chunk)
            if p and (p["name"] or p["age"] is not None or p["gender"] or p["berthPreference"]):
                # If a chunk ONLY has a name (no age/gender/berth), require explicit name/edit/pax keyword
                if (
                    p["name"]
                    and p["age"] is None
                    and not p["gender"]
                    and not p["berthPreference"]
                    and not re.search(r"\b(name|naam|nam|passenger|pax|add|edit|change|update)\b", lower)
                ):
                    continue
                parsed_passengers.append(p)

    # 5. Build crisp structured bookingFormAction!
    if parsed_passengers:
        # Patch existing passenger when user explicitly targeted an index OR only gave partial field (e.g. "age 25 krdo", "name Achal Singh krdo")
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
            return "BOOKING_FORM_EDIT", {
                "type": "PATCH_PASSENGER",
                "index": target_idx if target_idx is not None else 0,
                "passenger": parsed_passengers[0],
                "updates": updates,
            }

        # Full passenger(s) given ("name achal singh age 21", "Achal Singh 21 M lower", "add passenger ...")
        return "BOOKING_FORM_EDIT", {
            "type": "UPSERT_PASSENGERS",
            "mode": "append" if is_explicit_add else "upsert_first_or_append",
            "passengers": parsed_passengers,
            "updates": updates,
        }

    if updates:
        return "BOOKING_FORM_EDIT", {"type": "UPDATE_FORM", **updates}

    # 6. User explicitly asked to edit the form without giving fields yet ("edit kro form", "form edit krna h")
    if re.search(r"\b(edit|change|update|modify|badal|bhar|fill)\b", lower) and re.search(
        r"\b(form|details?|passenger|pax|booking|isko|isse|ye|yeh|kro|karo|krdo|kardo|karna|krna)\b",
        lower,
    ):
        return "BOOKING_FORM_EDIT_HELP", {"type": "EDIT_HELP"}

    return None, None
