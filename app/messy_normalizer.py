"""Ultra-Messy Indian Agent SMS Shorthand, Story-Style Hindi & Multi-Date Flexible Planner.

Zero extra RAM, <1.5ms pure Python pre-normalization layer for `search_nlu.py`.
Handles:
1. Indian SMS shorthand ("kl sham k bad dli jpr 3ac 2tkt rahul 28m neha 26f lwr")
2. Vowel-dropped consonant skeletons ("ahmdbd", "gorkhpr", "lknw", "rajdhni", "shatbdi")
3. Story-style / reversed Hindi/Hinglish ("mere mama 65 saal ke hain unhe varanasi bhejna h patna se koi din chalega bas neeche ki seat pakki chahiye")
4. Flexible multi-date windows ("next week kisi bhi din", "is weekend", "kal ya parso", "25 se 29 dec ke beech", "agle 5 din me")
5. Conditional fallbacks ("12952 nahi mili to 12954", "full ho to parso ya split krdo")
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Any

# Vowel-dropped / SMS city & train expansions (word-boundary safe)
_SMS_CITY_TRAIN_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    # Cities / Stations (common agent SMS shortcuts)
    (re.compile(r"\b(?:ahmdbd|amdvd|ahmd|ahm)\b", re.IGNORECASE), "Ahmedabad"),
    (re.compile(r"\b(?:gorkhpr|grkhpr|gkpr)\b", re.IGNORECASE), "Gorakhpur"),
    (re.compile(r"\b(?:jpr|jaypr|jaepur|jaypoor)\b", re.IGNORECASE), "Jaipur"),
    (re.compile(r"\b(?:jdhpr|jdp|jodhpoor|jodpr)\b", re.IGNORECASE), "Jodhpur"),
    (re.compile(r"\b(?:lknw|lcknw|lucknw)\b", re.IGNORECASE), "Lucknow"),
    (re.compile(r"\b(?:bmb|bmbai|bambai|mumb|mumbi|mmbi)\b", re.IGNORECASE), "Mumbai"),
    (re.compile(r"\b(?:dilli|dlhi|new\s*dli)\b", re.IGNORECASE), "Delhi"),
    (re.compile(r"\b(?:ptna|patn)\b", re.IGNORECASE), "Patna"),
    (re.compile(r"\b(?:vrnsi|bnrs|banars)\b", re.IGNORECASE), "Varanasi"),
    (re.compile(r"\b(?:pryg|prygrj|allhbd|alhbd)\b", re.IGNORECASE), "Prayagraj"),
    (re.compile(r"\b(?:udpr|udaypr|udaypur)\b", re.IGNORECASE), "Udaipur"),
    (re.compile(r"\b(?:bhpl|bhopl)\b", re.IGNORECASE), "Bhopal"),
    (re.compile(r"\b(?:indr|indor)\b", re.IGNORECASE), "Indore"),
    (re.compile(r"\b(?:chndgrh|chdgrh)\b", re.IGNORECASE), "Chandigarh"),
    (re.compile(r"\b(?:hydr|hydbd|hydrabad)\b", re.IGNORECASE), "Hyderabad"),
    (re.compile(r"\b(?:bnglr|bglr|banglr|benglr)\b", re.IGNORECASE), "Bengaluru"),
    (re.compile(r"\b(?:klkta|kalkta|calcta)\b", re.IGNORECASE), "Kolkata"),
    (re.compile(r"\b(?:chni|chenai|mdrs)\b", re.IGNORECASE), "Chennai"),
    (re.compile(r"\b(?:knpr|kanpr)\b", re.IGNORECASE), "Kanpur"),
    (re.compile(r"\b(?:ngpr|nagpr)\b", re.IGNORECASE), "Nagpur"),
    (re.compile(r"\b(?:amrtsr|amritsr)\b", re.IGNORECASE), "Amritsar"),
    (re.compile(r"\b(?:hrdwr|haridwr)\b", re.IGNORECASE), "Haridwar"),
    (re.compile(r"\b(?:dhrdn|dehradn)\b", re.IGNORECASE), "Dehradun"),
    (re.compile(r"\b(?:jmu|jmmu)\b", re.IGNORECASE), "Jammu"),
    # Train names (vowel-dropped typos)
    (re.compile(r"\b(?:rajdhni|rjdhni|rjdhn)\b", re.IGNORECASE), "Rajdhani"),
    (re.compile(r"\b(?:shatbdi|shtbdi|satabdi)\b", re.IGNORECASE), "Shatabdi"),
    (re.compile(r"\b(?:drnto|durnto)\b", re.IGNORECASE), "Duronto"),
    (re.compile(r"\b(?:vnd\s*bhrt|vandebharat)\b", re.IGNORECASE), "Vande Bharat"),
    (re.compile(r"\b(?:garibrth|grb\s*rth)\b", re.IGNORECASE), "Garib Rath"),
    (re.compile(r"\b(?:rnkht|ranikht)\b", re.IGNORECASE), "Ranikhet"),
    (re.compile(r"\b(?:mndor|mandor)\b", re.IGNORECASE), "Mandore"),
)

# SMS Shorthand & Hindi Weekday / Story cue expansions
_SMS_SHORTHAND_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    # Glued route hyphens ("NDLS-MMCT" or "delhi-jaipur" -> "NDLS to MMCT")
    (re.compile(r"\b([A-Za-z]{2,14})-([A-Za-z]{2,14})\b"), lambda m: m.group(0) if m.group(1).lower() in {"non", "co", "pre", "sub", "re", "two", "one", "e", "x", "in"} else f"{m.group(1)} to {m.group(2)}"),  # type: ignore[arg-type]
    # Compact rupee budget ("2k" -> "2000", "1.5k" -> "1500", "2.5k" -> "2500")
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*k\b", re.IGNORECASE), lambda m: str(int(round(float(m.group(1)) * 1000))) if 0.2 <= float(m.group(1)) <= 25 else m.group(0)),  # type: ignore[arg-type]
    # Glued passenger age+gender ("28m" -> "28 M", "26f" -> "26 F")
    (re.compile(r"\b(\d{1,2})\s*([mf])\b", re.IGNORECASE), lambda m: f"{m.group(1)} {m.group(2).upper()}" if 1 <= int(m.group(1)) <= 120 else m.group(0)),  # type: ignore[arg-type]
    # Glued ticket count ("2tkt" -> "2 ticket", "3pax" -> "3 pax")
    (re.compile(r"\b(\d{1,2})\s*(?:tkt|tkts|pax)\b", re.IGNORECASE), r"\1 ticket"),
    # Day/time SMS abbreviations
    (re.compile(r"\bkl\b", re.IGNORECASE), "kal"),
    (re.compile(r"\bprso\b", re.IGNORECASE), "parso"),
    (re.compile(r"\baj\b", re.IGNORECASE), "aaj"),
    (re.compile(r"\btmrw\b|\btmr\b", re.IGNORECASE), "tomorrow"),
    (re.compile(r"\b(?:shukrvar|shukrawar|sukrvar)\b", re.IGNORECASE), "friday"),
    (re.compile(r"\b(?:shanivar|shaniwar|sanivar)\b", re.IGNORECASE), "saturday"),
    (re.compile(r"\b(?:raviwar|ravivar|itwar|itvar)\b", re.IGNORECASE), "sunday"),
    (re.compile(r"\b(?:somwar|somvar)\b", re.IGNORECASE), "monday"),
    (re.compile(r"\b(?:mangalwar|mangalvar)\b", re.IGNORECASE), "tuesday"),
    (re.compile(r"\b(?:budhwar|budhvar)\b", re.IGNORECASE), "wednesday"),
    (re.compile(r"\b(?:guruwar|guruvar|veerwar|brihaspatiwar)\b", re.IGNORECASE), "thursday"),
    (re.compile(r"\b(?:k\s+bad|ke\s+bad)\b", re.IGNORECASE), "ke baad"),
    (re.compile(r"\b(?:se\s+phle|se\s+pahle)\b", re.IGNORECASE), "se pehle"),
    (re.compile(r"\b(?:k\s+andr|k\s+andar|ke\s+andr)\b", re.IGNORECASE), "ke andar"),
    (re.compile(r"\b(?:chhod\s+k|chhod\s+kr|chhodkr|chod\s+k|chod\s+kr)\b", re.IGNORECASE), "chhod kar"),
    # Class / berth / confirmation shorthand
    (re.compile(r"\b3ac\b|\b3rd\s*ac\b", re.IGNORECASE), "3A"),
    (re.compile(r"\b2ac\b|\b2nd\s*ac\b", re.IGNORECASE), "2A"),
    (re.compile(r"\b1ac\b|\b1st\s*ac\b", re.IGNORECASE), "1A"),
    (re.compile(r"\b(?:slpr|sliper|sleper)\b", re.IGNORECASE), "SL"),
    (re.compile(r"\b(?:lwr|neeche\s+ki\s+seat|niche\s+ki\s+seat|niche\s+wali\s+seat)\b", re.IGNORECASE), "LB"),
    (re.compile(r"\b(?:upr|upar\s+ki\s+seat|upar\s+wali\s+seat)\b", re.IGNORECASE), "UB"),
    (re.compile(r"\b(?:mdl|beech\s+ki\s+seat)\b", re.IGNORECASE), "MB"),
    (re.compile(r"\b(?:cnfrm|confrm|confrim|pakki(?:\s+seat)?|pkki)\b", re.IGNORECASE), "confirm"),
    (re.compile(r"\btkt\b|\btkts\b", re.IGNORECASE), "ticket"),
    (re.compile(r"\b(?:agr|ager)\b", re.IGNORECASE), "agar"),
    (re.compile(r"\b(?:wrna|vrna)\b", re.IGNORECASE), "warna"),
)

_MONTH_NUMS: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def normalize_messy_rail_prompt(raw: str) -> str:
    """Expands Indian SMS shorthand, dropped-vowel cities/trains, and glued tokens
    while preserving newlines and authentic passenger/station tokens."""
    if not raw or not raw.strip():
        return raw
    lines = raw.split("\n")
    out_lines: list[str] = []
    for line in lines:
        s = line
        for rx, rep in _SMS_SHORTHAND_MAP:
            s = rx.sub(rep, s)  # type: ignore[arg-type]
        for rx, rep in _SMS_CITY_TRAIN_MAP:
            s = rx.sub(rep, s)
        out_lines.append(re.sub(r"[ \t]+", " ", s).strip())
    return "\n".join(out_lines)


def extract_story_reversed_route(
    normalized_prompt: str,
    station_index: Any,
) -> tuple[Any | None, Any | None]:
    """Handles story-style / reversed Hindi/Hinglish sentences where TO appears BEFORE FROM!
    Example:
      - 'mere mama 65 saal ke hain unhe varanasi bhejna h patna se koi din chalega'
        -> FROM = Patna (PNBE), TO = Varanasi (BSB)
      - 'jaipur jana hai delhi se agle hafte'
        -> FROM = Delhi (NDLS), TO = Jaipur (JP)
      - 'dilli jana h mumbai se friday ko'
        -> FROM = Mumbai (MMCT), TO = Delhi (NDLS)
    """
    if station_index is None:
        return None, None
    low = normalized_prompt.lower()

    # Pattern: "<TO_CITY> (jana|jaana|bhejna|pahunchana|pahunchna) [h/hai] ... <FROM_CITY> se"
    m_rev = re.search(
        r"\b([a-z]{3,16}(?:\s+[a-z]{3,14})?)\s+(?:jana|jaana|bhejna|pahunchana|pahunchna|janna)\b.{0,45}?\b([a-z]{3,16}(?:\s+[a-z]{3,14})?)\s+se\b",
        low,
    )
    if not m_rev:
        # Also catch "from <FROM>" after "<TO> jana"
        m_rev = re.search(
            r"\b([a-z]{3,16})\s+(?:jana|jaana|bhejna)\b.{0,40}?\bfrom\s+([a-z]{3,16})\b",
            low,
        )
    if not m_rev:
        return None, None

    to_cand = m_rev.group(1).strip()
    from_cand = m_rev.group(2).strip()
    # Strip trailing/leading helper words ("unhe varanasi" -> "varanasi", "mujhe jaipur" -> "jaipur")
    _helper_prefix = re.compile(
        r"^(?:unhe|unhein|unko|mujhe|mjhe|hume|humein|hame|hamein|ko|me|mein|kal|aaj|parso|bhai|yaar|sir|please|bas|sirf)\s+",
        re.IGNORECASE,
    )
    for _ in range(3):
        to_cand = _helper_prefix.sub("", to_cand).strip()
        from_cand = _helper_prefix.sub("", from_cand).strip()

    from_st, from_sc = station_index.resolve_station(from_cand)
    to_st, to_sc = station_index.resolve_station(to_cand)
    if from_st and to_st and from_sc >= 0.80 and to_sc >= 0.80 and from_st.code != to_st.code:
        return from_st, to_st
    return None, None


def extract_story_senior_hint(normalized_prompt: str) -> tuple[bool, int | None, str]:
    """Detects indirect senior-citizen story cues ('mere mama 65 saal ke hain', 'dadi 70', 'papa 62')."""
    low = normalized_prompt.lower()
    m_rel = re.search(
        r"\b(mama|papa|pitaji|father|dada|dadaji|nana|nanaji|chacha|tau|uncle|mummy|mataji|mother|dadi|dadiji|nani|naniji|mausi|bua|aunty)\b.{0,24}?\b(\d{2})\s*(?:saal|sal|yr|yrs|years?)?\b",
        low,
    )
    if not m_rel:
        return False, None, ""
    rel = m_rel.group(1)
    age = int(m_rel.group(2))
    is_female = rel in {"mummy", "mataji", "mother", "dadi", "dadiji", "nani", "naniji", "mausi", "bua", "aunty"}
    gender = "F" if is_female else "M"
    is_senior = (is_female and age >= 45) or (not is_female and age >= 60)
    return is_senior, age, gender


def extract_flexible_date_plan(
    normalized_prompt: str,
    today: date,
    primary_date_iso: str,
) -> tuple[str, list[str]]:
    """Extracts multi-date / flexible date windows (max 5 dates, capped within 60-day ARP).

    Returns `(dateMode, candidateDates)` where:
      - `dateMode`: 'EXACT' | 'MULTI_DATE' | 'WEEKEND' | 'FLEXIBLE_RANGE'
      - `candidateDates`: ordered list of YYYY-MM-DD strings (always includes primary first)
    """
    low = normalized_prompt.lower()
    max_arp = today + timedelta(days=60)

    def _clamp(dates: list[date]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for d in dates:
            if today <= d <= max_arp:
                iso = d.isoformat()
                if iso not in seen:
                    seen.add(iso)
                    out.append(iso)
            if len(out) >= 5:
                break
        return out

    # 1. Explicit date range: "25 se 29 dec ke beech", "25 to 29 dec", "25-29 dec"
    m_range = re.search(
        r"\b(\d{1,2})\s*(?:se|to|-)\s*(\d{1,2})\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
        low,
    )
    if m_range:
        d1, d2 = int(m_range.group(1)), int(m_range.group(2))
        mon = _MONTH_NUMS.get(m_range.group(3))
        if mon and 1 <= d1 <= d2 <= 31:
            yr = today.year
            max_d = calendar.monthrange(yr, mon)[1]
            if d1 <= max_d:
                start_d = date(yr, mon, d1)
                if start_d < today:
                    yr += 1
                    max_d = calendar.monthrange(yr, mon)[1]
                end_day = min(d2, max_d)
                span = [date(yr, mon, dd) for dd in range(d1, min(end_day + 1, d1 + 5))]
                clamped = _clamp(span)
                if len(clamped) >= 2:
                    return "FLEXIBLE_RANGE", clamped

    # 2. "aaj ya kal" / "today or tomorrow"
    if re.search(r"\b(?:aaj\s*(?:ya|or|/)\s*kal|today\s*(?:or|/)\s*tomorrow)\b", low):
        return "MULTI_DATE", _clamp([today, today + timedelta(days=1)])

    # 3. "kal ya parso" / "tomorrow or day after" / "full ho to parso"
    if re.search(
        r"\b(?:kal\s*(?:ya|or|/)\s*parso|tomorrow\s*(?:or|/)\s*day\s*after|full\s*(?:ho|hai|h)\s*to\s*parso|nahi\s*mili\s*to\s*parso)\b",
        low,
    ):
        return "MULTI_DATE", _clamp([today + timedelta(days=1), today + timedelta(days=2)])

    # 4. "is weekend" / "this weekend" / "next weekend" / "fri sat sun"
    if re.search(r"\b(?:is|this)\s+weekend\b|\bfri(?:day)?\s*[,/&]?\s*sat(?:urday)?(?:\s*[,/&]?\s*sun(?:day)?)?\b", low):
        # Find upcoming Fri (4), Sat (5), Sun (6)
        days_to_fri = (4 - today.weekday()) % 7
        fri = today + timedelta(days=days_to_fri)
        return "WEEKEND", _clamp([fri, fri + timedelta(days=1), fri + timedelta(days=2)])
    if re.search(r"\b(?:next|agle)\s+weekend\b", low):
        days_to_fri = (4 - today.weekday()) % 7
        if days_to_fri <= 2:
            days_to_fri += 7
        fri = today + timedelta(days=days_to_fri)
        return "WEEKEND", _clamp([fri, fri + timedelta(days=1), fri + timedelta(days=2)])

    # 5. "next week" / "agle hafte" / "agle week"
    if re.search(r"\b(?:next\s+week|agle\s+(?:hafte|week|saptah))\b", low):
        days_to_mon = (7 - today.weekday()) % 7 or 7
        mon = today + timedelta(days=days_to_mon)
        return "FLEXIBLE_RANGE", _clamp([mon + timedelta(days=i) for i in range(5)])

    # 6. "agle N din me" / "next N days" / "is hafte kisi bhi din" / "koi din chalega" / "kisi bhi din"
    m_ndays = re.search(r"\b(?:agle|next)\s+(\d{1,2})\s*(?:din|days?)\b", low)
    if m_ndays:
        n = max(2, min(5, int(m_ndays.group(1))))
        return "FLEXIBLE_RANGE", _clamp([today + timedelta(days=i) for i in range(1, n + 1)])

    if re.search(
        r"\b(?:kisi\s*bhi\s*din|koi\s*(?:bhi\s*)?din\s*(?:chalega|chlega|dekh|bata|dikha|confirm)?|any\s*day|flexible\s*date|is\s+hafte\s*(?:me|mein|kab|koi))\b",
        low,
    ):
        return "FLEXIBLE_RANGE", _clamp([today + timedelta(days=i) for i in range(1, 6)])

    # 6.5. Explicit "kal" / "parso" / "aaj" + "full ho to ..." where primary date is explicit
    # 7. Conditional "warna 26 ko" / "else 26 dec" / "nahi to 26 ko" appended after primary date
    m_else_day = re.search(r"\b(?:warna|varana|else|nahi\s+to)\s+(\d{1,2})\s*(?:ko|tarikh)?\b", low)
    if m_else_day:
        alt_day = int(m_else_day.group(1))
        try:
            prim_d = date.fromisoformat(primary_date_iso)
            max_d = calendar.monthrange(prim_d.year, prim_d.month)[1]
            if 1 <= alt_day <= max_d:
                alt_d = date(prim_d.year, prim_d.month, alt_day)
                if alt_d >= today and alt_d != prim_d:
                    return "MULTI_DATE", _clamp([prim_d, alt_d])
        except ValueError:
            pass

    return "EXACT", [primary_date_iso]


def extract_fallback_train_numbers(normalized_prompt: str, primary_train: str | None) -> list[str]:
    """Extracts secondary fallback train numbers ('12952 nahi mili to 12954 dekhna')."""
    nums = list(dict.fromkeys(re.findall(r"\b(\d{5})\b", normalized_prompt)))
    if len(nums) <= 1:
        return []
    return [n for n in nums if n != primary_train][:3]


_BARE_PAIR_SKIP_WORDS = frozenset({
    "kal", "parso", "aaj", "today", "tomorrow", "sham", "shaam", "subah", "raat", "dopahar",
    "morning", "evening", "night", "afternoon", "ke", "baad", "pehle", "se", "to", "from",
    "bhaiya", "bhai", "yaar", "sir", "please", "plz", "ticket", "tickets", "seat", "seats",
    "train", "trains", "confirm", "available", "only", "sirf", "bas", "agar", "full", "hai",
    "ho", "ya", "aur", "and", "or", "split", "krdo", "kardo", "karo", "dekho", "dikhao",
    "under", "andar", "chhod", "kar", "next", "week", "weekend", "is", "this", "din", "koi",
    "kisi", "bhi", "chalega", "chahiye", "mama", "papa", "saal", "hain", "unhe", "bhejna",
    "jana", "jaana", "warna", "nahi", "mili", "dekhna", "book", "tatkal", "general", "quota",
    "3a", "2a", "1a", "3e", "sl", "cc", "ec", "2s", "lb", "ub", "mb", "su", "ws", "gn", "tq",
    "ss", "ld", "ac", "sleeper", "rajdhani", "shatabdi", "duronto", "vande", "bharat", "express",
    "can", "you", "convert", "time", "ist", "indian", "zone", "what", "how", "who", "why",
    "hi", "hello", "hey", "ok", "okay", "thanks", "good", "bad", "yes", "no", "not", "for",
    "me", "my", "mera", "mere", "meri", "aap", "tum", "ka", "ki", "ko", "mein", "par", "pe",
})


def extract_bare_sms_station_pair(
    normalized_prompt: str,
    station_index: Any,
) -> tuple[Any | None, Any | None]:
    """Detects connectorless 2-station SMS pairs like 'dli Jaipur 3A', 'NDLS MMCT kal', 'ahmdbd gorkhpr 3A'.
    Strictly requires BOTH tokens to resolve strongly (>=0.88) to major Tier-3/4 hubs or canonical cities,
    so casual prose NEVER false-positives.
    """
    if station_index is None:
        return None, None
    from app.station_geo import _PRIMARY_CITY_STATION, normalize_text

    raw_tokens = re.findall(r"[A-Za-z]{2,16}", normalized_prompt)
    if len(raw_tokens) < 2:
        return None, None

    def _resolve_strict_major(tok: str) -> Any | None:
        low = tok.lower()
        if low in _BARE_PAIR_SKIP_WORDS or len(low) < 2:
            return None
        norm = normalize_text(tok)
        if norm in _PRIMARY_CITY_STATION:
            st, sc = station_index.resolve_station(tok)
            return st if (st and sc >= 0.85) else None
        # Exact station code match (only Tier >= 3 hubs like DLI, NDLS, JP, MMCT, PNBE, BSB, ADI, GKP, LKO)
        up = tok.upper()
        st_code = station_index.by_code.get(up)
        if st_code is not None and (st_code.tier >= 3 or (tok.isupper() and len(tok) >= 3)):
            return st_code
        # Exact full city/station name for major Tier >= 3 hubs
        st, sc = station_index.resolve_station(tok)
        if st is not None and sc >= 0.90 and st.tier >= 3 and len(low) >= 4:
            return st
        return None

    for i in range(len(raw_tokens) - 1):
        st1 = _resolve_strict_major(raw_tokens[i])
        if st1 is None:
            continue
        st2 = _resolve_strict_major(raw_tokens[i + 1])
        if st2 is not None and st2.code != st1.code:
            return st1, st2
    return None, None


def has_messy_route_signal(raw: str, station_index: Any = None) -> bool:
    """Fast check for conversation_model Gate 2: returns True if prompt has a genuine
    story-style reversed route ('varanasi bhejna h patna se') or bare SMS station pair + rail cue ('dli jpr 3ac kl').
    """
    norm = normalize_messy_rail_prompt(raw)
    if re.search(
        r"\b[a-z]{3,16}\s+(?:jana|jaana|bhejna|pahunchana|pahunchna)\b.{0,45}?\b[a-z]{3,16}\s+se\b",
        norm,
        re.IGNORECASE,
    ):
        return True
    if station_index is not None:
        st1, st2 = extract_bare_sms_station_pair(norm, station_index)
        if st1 and st2:
            if re.search(
                r"\b(?:3a|2a|1a|3e|sl|cc|ec|2s|kal|parso|aaj|tomorrow|today|ticket|seat|train|confirm|tatkal|split|weekend|next\s+week|morning|evening|night|sham|shaam|subah|raat)\b|\b\d{1,2}\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b",
                norm,
                re.IGNORECASE,
            ):
                return True
    return False


_GST_STATE_CODE_MAP: dict[str, str] = {
    "01": "JAMMU AND KASHMIR", "02": "HIMACHAL PRADESH", "03": "PUNJAB", "04": "CHANDIGARH",
    "05": "UTTARAKHAND", "06": "HARYANA", "07": "DELHI", "08": "RAJASTHAN",
    "09": "UTTAR PRADESH", "10": "BIHAR", "11": "SIKKIM", "12": "ARUNACHAL PRADESH",
    "13": "NAGALAND", "14": "MANIPUR", "15": "MIZORAM", "16": "TRIPURA",
    "17": "MEGHALAYA", "18": "ASSAM", "19": "WEST BENGAL", "20": "JHARKHAND",
    "21": "ODISHA", "22": "CHHATTISGARH", "23": "MADHYA PRADESH", "24": "GUJARAT",
    "26": "DADRA AND NAGAR HAVELI", "27": "MAHARASHTRA", "29": "KARNATAKA",
    "30": "GOA", "31": "LAKSHADWEEP", "32": "KERALA", "33": "TAMIL NADU",
    "34": "PUDUCHERRY", "35": "ANDAMAN AND NICOBAR", "36": "TELANGANA",
    "37": "ANDHRA PRADESH", "38": "LADAKH",
}

_GSTIN_RE = re.compile(
    r"\b((?:0[1-9]|1[0-9]|2[0-7]|29|3[0-8]|96|97|99)[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9])\b",
    re.IGNORECASE,
)


def extract_gst_details(raw_prompt: str) -> tuple[dict[str, str] | None, str]:
    """Extracts Indian GSTIN + Company Name + Address + Pincode + State (auto-derived from GST state code!)
    from pasted WhatsApp/invoice text or chat messages.
    Returns `(gst_dict_or_none, prompt_with_gst_lines_cleaned)`.
    """
    text = (raw_prompt or "").strip()
    if not text:
        return None, raw_prompt
    m_gst = _GSTIN_RE.search(text)
    if not m_gst:
        return None, raw_prompt

    gst_num = m_gst.group(1).upper()
    state_code = gst_num[:2]
    derived_state = _GST_STATE_CODE_MAP.get(state_code, "")

    # Extract 6-digit Indian pincode (avoid matching 10-digit mobile or 5-digit train numbers)
    m_pin = re.search(
        r"(?:pin(?:code)?\s*[:=\-]?\s*)?(?<!\d)([1-9]\d{5})(?!\d)",
        text,
        re.IGNORECASE,
    )
    pincode = m_pin.group(1) if m_pin else ""

    # Structured label extraction (works great on pasted GST slips / WhatsApp forwards)
    def _field(pat: str) -> str:
        mf = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if not mf:
            return ""
        val = re.sub(r"\s+", " ", mf.group(1)).strip(" ,;:-")
        return val[:80]

    legal_name = _field(
        r"(?:gst\s*(?:legal\s*)?name|company(?:\s*name)?|firm(?:\s*name)?|business(?:\s*name)?|trade\s*name|entity)\s*[:=\-]\s*([^\n,|]{2,65})"
    )
    address = _field(
        r"(?:gst\s*address|address|addr|flat|building|office\s*addr)\s*[:=\-]\s*([^\n|]{3,90})"
    )
    street = _field(r"(?:street|road|marg|lane)\s*[:=\-]\s*([^\n,|]{2,50})")
    area = _field(r"(?:area|locality|sector|nagar|colony)\s*[:=\-]\s*([^\n,|]{2,50})")
    city = _field(r"(?:city|dist(?:rict)?|town)\s*[:=\-]\s*([A-Za-z\s]{2,30})")
    explicit_state = _field(r"(?:state)\s*[:=\-]\s*([A-Za-z\s]{2,30})")

    # Fallback: if no explicit Company Name label, infer text right after GSTIN on same line
    if not legal_name:
        after_gst = text[m_gst.end() :].split("\n", 1)[0]
        after_gst = re.sub(r"\b(?:pin(?:code)?|mob(?:ile)?|phone)\b.*$", "", after_gst, flags=re.IGNORECASE)
        after_gst = re.sub(r"(?<!\d)[1-9]\d{5}(?!\d)", " ", after_gst)
        after_gst = re.sub(r"(?<!\d)[6-9]\d{9}(?!\d)", " ", after_gst)
        after_gst = re.sub(
            r"\b(?:yaad\s*rakh\w*|remember|save|karo|krdo|kardo|laga\s*do|lagao|add|apply|gst|gstin|number|no\.?|hai|h|please|mera|my)\b",
            " ",
            after_gst,
            flags=re.IGNORECASE,
        )
        parts = [p.strip(" ,;:-") for p in re.split(r"[,/|]", after_gst) if p.strip(" ,;:-")]
        if parts:
            cand_name = re.sub(r"[^A-Za-z0-9\s.&()\-]", " ", parts[0])
            cand_name = re.sub(r"\s+", " ", cand_name).strip()
            if len(cand_name) >= 3:
                legal_name = cand_name[:60]
            if len(parts) >= 2 and not address:
                address = ", ".join(parts[1:])[:80]

    # Clean GST lines/token from prompt so search NLU doesn't confuse GST text with stations/passengers
    cleaned_lines: list[str] = []
    for ln in text.splitlines():
        if _GSTIN_RE.search(ln) or re.match(
            r"^\s*(?:gst(?:in)?|gst\s*(?:legal\s*)?name|company(?:\s*name)?|firm(?:\s*name)?|gst\s*address|address|pincode|pin|state|city)\s*[:=\-]",
            ln,
            re.IGNORECASE,
        ):
            # Keep non-GST prefix if GST was inline at the end of a search sentence
            if _GSTIN_RE.search(ln) and re.search(r"\b(?:se|to|from)\b", ln[: ln.upper().find(gst_num)], re.IGNORECASE):
                prefix = re.sub(
                    r"(?:\bwith\s+)?\bgst(?:in)?\b.*$",
                    "",
                    ln,
                    flags=re.IGNORECASE,
                ).strip(" ,;-")
                if prefix:
                    cleaned_lines.append(prefix)
            continue
        cleaned_lines.append(ln)

    cleaned_prompt = "\n".join(cleaned_lines).strip()
    gst_obj = {
        "gstNumber": gst_num,
        "gstLegalName": legal_name,
        "gstAddress": address,
        "street": street,
        "area": area,
        "pincode": pincode,
        "city": city.upper() if city else "",
        "state": (explicit_state or derived_state).upper(),
    }
    return gst_obj, cleaned_prompt


def extract_return_date_from_prompt(
    normalized_prompt: str,
    today: date,
    onward_date_iso: str,
) -> str | None:
    """Detects a secondary return-trip date in a round-trip prompt, e.g.:
      - 'Delhi se Jaipur 25 Dec aur wapsi 28 Dec 3A' -> '2026-12-28'
      - 'Mumbai to Goa tomorrow return 29 dec' -> '2026-12-29'
      - 'NDLS to JP kal aur return parso' -> day after tomorrow
    """
    low = (normalized_prompt or "").lower()
    m_ret = re.search(
        r"\b(?:aur\s+|and\s+)?(?:wapsi|vaapsi|return(?:\s+trip|\s+on|\s+date)?|lotna|lautna)\s+(?:on\s+|ko\s+)?([^\n,;]{2,26})",
        low,
    )
    if not m_ret:
        return None
    tail = m_ret.group(1).strip()
    try:
        onward_d = date.fromisoformat(onward_date_iso)
    except ValueError:
        onward_d = today

    max_arp = today + timedelta(days=60)
    cand: date | None = None

    if re.search(r"\b(?:parso|parson|day\s+after)\b", tail):
        cand = today + timedelta(days=2)
    elif re.search(r"\b(?:kal|tomorrow)\b", tail):
        cand = today + timedelta(days=1)
    elif re.search(r"\b(?:agla\s+din|next\s+day)\b", tail):
        cand = onward_d + timedelta(days=1)
    else:
        m_dm = re.search(
            r"\b(\d{1,2})\s*(?:st|nd|rd|th)?\s*(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
            tail,
        )
        m_sl = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](20\d{2}))?\b", tail)
        m_day_only = re.search(r"^(\d{1,2})\s*(?:ko|tarikh)?\b", tail)
        if m_dm:
            dd = int(m_dm.group(1))
            mm = _MONTH_NUMS.get(m_dm.group(2))
            if mm:
                yr = onward_d.year
                max_d = calendar.monthrange(yr, mm)[1]
                if 1 <= dd <= max_d:
                    c = date(yr, mm, dd)
                    if c < onward_d:
                        yr2 = yr + 1
                        if dd <= calendar.monthrange(yr2, mm)[1]:
                            c = date(yr2, mm, dd)
                    cand = c
        elif m_sl:
            dd, mm = int(m_sl.group(1)), int(m_sl.group(2))
            yr = int(m_sl.group(3)) if m_sl.group(3) else onward_d.year
            if 1 <= mm <= 12 and 1 <= dd <= calendar.monthrange(yr, mm)[1]:
                c = date(yr, mm, dd)
                if not m_sl.group(3) and c < onward_d:
                    if dd <= calendar.monthrange(yr + 1, mm)[1]:
                        c = date(yr + 1, mm, dd)
                cand = c
        elif m_day_only:
            dd = int(m_day_only.group(1))
            if 1 <= dd <= calendar.monthrange(onward_d.year, onward_d.month)[1]:
                c = date(onward_d.year, onward_d.month, dd)
                if c >= onward_d:
                    cand = c

    if cand and onward_d <= cand <= max_arp:
        return cand.isoformat()
    return None
