"""Smart Prompt Doctor — 100% Self-Hosted, Zero-LLM (~5ms) Failed-Prompt Diagnostic Coach.

Diagnoses incomplete, mistyped, invalid, or out-of-context prompts BEFORE they fall back to
generic "Samajh nahi aaya" or risk small-LLM hallucination. Explains clearly:
  - What the user wrote correctly (✓)
  - What is missing or invalid in their prompt (✗)
  - Exact corrected format + 1-click clickable Fix Chips (`quickSuggestions`)!
"""
from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

try:
    from zoneinfo import ZoneInfo

    _IST: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    _IST = timezone(timedelta(hours=5, minutes=30))

_MONTH_NUM_MAP: dict[str, tuple[int, str]] = {
    "jan": (1, "January"),
    "january": (1, "January"),
    "janury": (1, "January"),
    "feb": (2, "February"),
    "february": (2, "February"),
    "feburary": (2, "February"),
    "febuary": (2, "February"),
    "mar": (3, "March"),
    "march": (3, "March"),
    "apr": (4, "April"),
    "april": (4, "April"),
    "may": (5, "May"),
    "jun": (6, "June"),
    "june": (6, "June"),
    "jul": (7, "July"),
    "july": (7, "July"),
    "aug": (8, "August"),
    "august": (8, "August"),
    "sep": (9, "September"),
    "sept": (9, "September"),
    "september": (9, "September"),
    "septmber": (9, "September"),
    "oct": (10, "October"),
    "october": (10, "October"),
    "octber": (10, "October"),
    "nov": (11, "November"),
    "november": (11, "November"),
    "novmber": (11, "November"),
    "dec": (12, "December"),
    "december": (12, "December"),
    "decemver": (12, "December"),
}

_POPULAR_DESTINATIONS: dict[str, list[str]] = {
    "NDLS": ["Jaipur", "Mumbai", "Jodhpur", "Lucknow"],
    "DLI": ["Jaipur", "Jodhpur", "Ahmedabad", "Amritsar"],
    "MMCT": ["Delhi", "Ahmedabad", "Jaipur", "Surat"],
    "CSMT": ["Pune", "Goa", "Nagpur", "Delhi"],
    "JP": ["Delhi", "Mumbai", "Jodhpur", "Ahmedabad"],
    "JU": ["Delhi", "Jaipur", "Mumbai", "Ahmedabad"],
    "ADI": ["Mumbai", "Delhi", "Jaipur", "Surat"],
    "PNBE": ["Delhi", "Mumbai", "Kolkata", "Lucknow"],
    "LKO": ["Delhi", "Mumbai", "Varanasi", "Jaipur"],
    "HWH": ["Delhi", "Patna", "Puri", "Mumbai"],
    "SBC": ["Chennai", "Hyderabad", "Mumbai", "Mysuru"],
    "MAS": ["Bangalore", "Hyderabad", "Coimbatore", "Delhi"],
}

_FORM_ONLY_COMMAND_RE = re.compile(
    r"\b(?:"
    r"no\s*(?:food|meal)|food\s*(?:nahi|nhi|mat|off|hata|remove)|khana\s*(?:nahi|nhi|mat|hata)|mujhe\s+food\s+(?:nahi|nhi)|"
    r"(?:veg|non[\s-]?veg|jain)\s*(?:food|meal|khana)|"
    r"(?:clear|reset|remove|delete|hata|hatao|khali)\s+(?:all|sab|sabhi|saare|sare|sabko)?\s*(?:passengers?|pax|form)|"
    r"(?:all|sab|sabhi|saare|sare|sabko)\s+(?:passengers?|pax)\s+(?:clear|reset|remove|delete|hata|hatao)|"
    r"duplicate\s*(?:hata|hatao|remove|delete)|remove\s+duplicates?|"
    r"(?:passenger|pax)\s*[1-6]\s*(?:hata|remove|delete|ka\s+naam|ki\s+age|ka\s+berth)|"
    r"boarding\s*(?:point|station)?\s+[a-z]{2,5}|"
    r"auto[\s-]?upgrade|book\s*if\s*confirm|no\s*insurance|insurance\s*(?:off|hata|remove|nahi|nhi)|"
    r"repeat\s+passengers?|pichle\s+booking\s+wale\s+passengers?|"
    r"train\s+change\s*(?:kro|karo|krdo)?|change\s+train|"
    r"class\s+change\s*(?:kro|karo|krdo)?|change\s+class|"
    r"(?:quota|quata|qota)\s+change\s*(?:kro|karo|krdo)?|change\s+(?:quota|quata)|"
    r"undo(?:\s+karo|\s+kro|\s+krdo)?"
    r")\b",
    re.IGNORECASE,
)


def _extract_class_label(raw: str) -> str:
    m = re.search(r"\b(1A|2A|3A|3E|SL|CC|EC|2S|sleeper)\b", raw, re.IGNORECASE)
    if not m:
        return "3A"
    val = m.group(1).upper()
    return "SL" if val == "SLEEPER" else val


def _extract_date_label(raw: str) -> str:
    low = raw.lower()
    if re.search(r"\b(aaj|today)\b", low):
        return "aaj"
    if re.search(r"\b(parso|day\s+after)\b", low):
        return "parso"
    return "kal"


def diagnose_invalid_calendar_date(
    raw: str,
    *,
    lang: str,
    name_suffix: str,
    now_ist: datetime | None = None,
) -> dict[str, Any] | None:
    """Catch impossible calendar dates like '35 december', '30 february', '31 april', '32/12'."""
    now = now_ist or datetime.now(_IST)
    today = now.date()

    # 1. Word-month date: "35 december", "30 feb", "31 april", "0 dec"
    m_word = re.search(
        r"\b(\d{1,2})\s*(?:st|nd|rd|th)?\s+([a-z]{3,10})(?:\s+(20\d{2}))?\b",
        raw,
        re.IGNORECASE,
    )
    day_val: int | None = None
    mon_num: int | None = None
    mon_name: str = ""
    year_val: int = today.year
    explicit_year: bool = False

    if m_word and m_word.group(2).lower() in _MONTH_NUM_MAP:
        day_val = int(m_word.group(1))
        mon_num, mon_name = _MONTH_NUM_MAP[m_word.group(2).lower()]
        if m_word.group(3):
            year_val = int(m_word.group(3))
            explicit_year = True
        elif mon_num < today.month:
            year_val = today.year + 1
    else:
        # 2. Numeric DD/MM or DD-MM
        m_num = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](20\d{2}))?\b", raw)
        if m_num:
            day_val = int(m_num.group(1))
            mon_cand = int(m_num.group(2))
            if mon_cand < 1 or mon_cand > 12:
                reply = (
                    f"📅 **Date me galti hai{name_suffix}!** Month `{mon_cand}` valid nahi hota — mahina **01 se 12** ke beech hona chahiye 😊\n"
                    "• **Sahi Format:** `25 Dec`, `25/12`, ya `kal` / `parso`"
                    if lang != "en"
                    else f"📅 **Invalid date{name_suffix}!** Month `{mon_cand}` doesn't exist — month must be between **01 and 12** 😊\n"
                    "• **Correct Format:** `25 Dec`, `25/12`, or `tomorrow`"
                )
                return {
                    "intent": "PROMPT_DOCTOR_DATE",
                    "reply": reply,
                    "quickSuggestions": ["Delhi se Jaipur kal 3A", "Delhi se Mumbai 25 Dec 3A"],
                }
            mon_num = mon_cand
            mon_name = calendar.month_name[mon_num]
            if m_num.group(3):
                year_val = int(m_num.group(3))
                explicit_year = True
            elif mon_num < today.month:
                year_val = today.year + 1

    if day_val is None or mon_num is None:
        return None

    max_day = calendar.monthrange(year_val, mon_num)[1]
    if day_val < 1 or day_val > max_day:
        # Build 1-click corrected route chips replacing the bad date with valid last day of month!
        fixed_str = f"{max_day} {mon_name[:3]}"
        fixed_prompt = re.sub(
            r"\b\d{1,2}\s*(?:st|nd|rd|th)?\s+[a-z]{3,10}(?:\s+20\d{2})?\b|\b\d{1,2}[/-]\d{1,2}(?:[/-]20\d{2})?\b",
            fixed_str,
            raw,
            count=1,
            flags=re.IGNORECASE,
        ).strip()
        next_mon_num = 1 if mon_num == 12 else mon_num + 1
        next_mon_str = f"1 {calendar.month_abbr[next_mon_num]}"
        next_prompt = re.sub(
            r"\b\d{1,2}\s*(?:st|nd|rd|th)?\s+[a-z]{3,10}(?:\s+20\d{2})?\b|\b\d{1,2}[/-]\d{1,2}(?:[/-]20\d{2})?\b",
            next_mon_str,
            raw,
            count=1,
            flags=re.IGNORECASE,
        ).strip()
        reply = (
            f"📅 **Date galat ho gayi{name_suffix}!** **{mon_name}** me sirf **{max_day} din** hote hain (`{day_val} {mon_name}` exist nahi karta) 😊\n"
            f"• **Fix:** Neeche se sahi date 1-click me run karein:"
            if lang != "en"
            else f"📅 **Invalid calendar date{name_suffix}!** **{mon_name}** only has **{max_day} days** (`{day_val} {mon_name}` doesn't exist) 😊\n"
            f"• **Quick Fix:** Tap a corrected search below:"
        )
        chips = [fixed_prompt, next_prompt] if fixed_prompt.lower() != raw.lower() else ["Delhi se Mumbai kal 3A"]
        return {
            "intent": "PROMPT_DOCTOR_DATE",
            "reply": reply,
            "quickSuggestions": chips[:3],
        }

    # Check Past Date (when explicit year in the past) OR >60-day IRCTC ARP!
    try:
        target_d = date(year_val, mon_num, day_val)
    except ValueError:
        return None

    if explicit_year and target_d < today:
        fix_prompt = re.sub(r"\b20\d{2}\b", str(today.year if date(today.year, mon_num, day_val) >= today else today.year + 1), raw)
        reply = (
            f"📅 **Purani date dal gayi hai{name_suffix}!** `{target_d.strftime('%d %b %Y')}` beet chuki hai (aaj **{today.strftime('%d %b %Y')}** hai) 😊\n"
            "• Train search sirf **aaj ya aane wale 60 dino** ke liye hoti hai."
            if lang != "en"
            else f"📅 **That date is in the past{name_suffix}!** `{target_d.strftime('%d %b %Y')}` has already passed (today is **{today.strftime('%d %b %Y')}**) 😊"
        )
        return {
            "intent": "PROMPT_DOCTOR_DATE",
            "reply": reply,
            "quickSuggestions": [fix_prompt, "Delhi se Jaipur kal 3A"],
        }

    days_ahead = (target_d - today).days
    if days_ahead > 60:
        max_arp_date = (today + timedelta(days=60)).strftime("%d %b")
        reply = (
            f"📅 **IRCTC 60-Day ARP Limit se bahar hai{name_suffix}!** `{target_d.strftime('%d %b %Y')}` aaj se **{days_ahead} din** baad hai.\n"
            f"• IRCTC rules ke mutabik booking sirf **60 din advance** (max **{max_arp_date}** tak) khulti hai 😊\n"
            f"• Is date ki booking **{(target_d - timedelta(days=60)).strftime('%d %b %Y')}** ko subah **8:00 AM** khulegi!"
            if lang != "en"
            else f"📅 **Beyond IRCTC's 60-day Advance Reservation Period (ARP){name_suffix}!** `{target_d.strftime('%d %b %Y')}` is **{days_ahead} days** away (max allowed today: **{max_arp_date}**).\n"
            f"• Booking for this date opens on **{(target_d - timedelta(days=60)).strftime('%d %b %Y')} at 8:00 AM IST**."
        )
        return {
            "intent": "PROMPT_DOCTOR_ARP",
            "reply": reply,
            "quickSuggestions": [f"Delhi se Mumbai {max_arp_date} 3A", "Delhi se Jaipur kal 3A"],
        }

    return None


def diagnose_failed_prompt(
    raw: str,
    *,
    lang: str,
    name_suffix: str,
    has_previous_results: bool = False,
    previous_route_label: str | None = None,
    has_active_booking: bool = False,
    station_index: Any | None = None,
    user_context: dict[str, Any] | None = None,
    now_ist: datetime | None = None,
) -> dict[str, Any] | None:
    """Comprehensive zero-LLM diagnostic coach for failed/incomplete/mistyped prompts."""
    text = (raw or "").strip()
    if not text:
        return None
    low = text.lower()
    now = now_ist or datetime.now(_IST)

    # 1. Invalid Calendar Date / Past Date / >60-day ARP
    date_diag = diagnose_invalid_calendar_date(text, lang=lang, name_suffix=name_suffix, now_ist=now)
    if date_diag:
        return date_diag

    # 2. Booking Form Command typed when NO Booking Form is open!
    # Skip general IRCTC rule questions (e.g. "boarding point change kab tak kar sakte hain?")
    is_rule_question = bool(
        re.search(
            r"\?|\b(?:kab\s+tak|kaise|rule|rules|kya\s+hota|kar\s+sakte|can\s+i|how\s+to|when\s+can|allowed)\b",
            low,
        )
    )
    if not has_active_booking and not is_rule_question and _FORM_ONLY_COMMAND_RE.search(text):
        if has_previous_results and previous_route_label:
            reply = (
                f"📝 **Abhi koi Booking Form open nahi hai{name_suffix}!**\n"
                f"• Aapne `{text}` bola — ye command **open booking form** me turant kaam karti hai.\n"
                f"• Pehle **{previous_route_label}** me kisi train ke liye **`book`** likhein (ya **Book** button dabayein), phir yahi bolte hi form me auto-update ho jayega! 🚀"
                if lang != "en"
                else f"📝 **No booking form is open yet{name_suffix}!**\n"
                f"• `{text}` works directly on an open booking form.\n"
                f"• First type **`book`** (or click **Book** on any train for **{previous_route_label}**), then use this command right in chat! 🚀"
            )
            chips = ["Book", "Split option check kro", "Agla din check karo"]
        else:
            reply = (
                f"📝 **Abhi koi Booking Form open nahi hai{name_suffix}!**\n"
                f"• `{text}` jaise edit commands (**No Food, Clear All Pax, Change Train/Class/Quota, Undo**) tab kaam karte hain jab koi train ka booking form open ho.\n"
                "• **Step 1:** Route search karein (e.g. `Delhi se Jaipur kal 3A`) → **Step 2:** `book` likhein → **Step 3:** Chat se koi bhi detail edit karein! ✨"
                if lang != "en"
                else f"📝 **No booking form is open yet{name_suffix}!**\n"
                f"• Commands like `{text}` apply to an active booking form.\n"
                "• **Step 1:** Search a route (e.g. `Delhi to Jaipur tomorrow 3A`) → **Step 2:** Type `book` → **Step 3:** Edit anything right in chat! ✨"
            )
            chips = ["Delhi se Jaipur kal 3A", "Delhi se Mumbai kal 3A confirm"]
        return {
            "intent": "PROMPT_DOCTOR_NO_FORM",
            "reply": reply,
            "quickSuggestions": chips,
        }

    # 3. Incomplete Mobile Number (e.g. "mobile 987654" — 5 to 9 digits or >10 digits)
    m_mob = re.search(r"\b(?:mobile|mob|phone|number|no\.?)\s*[:=-]?\s*(\d{4,14})\b", low)
    if m_mob and len(m_mob.group(1)) != 10:
        bad_num = m_mob.group(1)
        reply = (
            f"📱 **Mobile number me galti hai{name_suffix}!** Aapne `{bad_num}` (**{len(bad_num)} digits**) likha hai.\n"
            "• IRCTC booking ke liye exact **10-digit Indian mobile number** (`6–9` se shuru) zaroori hota hai.\n"
            "• **Sahi Example:** `mobile 9876543210`"
            if lang != "en"
            else f"📱 **Invalid mobile number{name_suffix}!** You entered `{bad_num}` (**{len(bad_num)} digits**).\n"
            "• IRCTC requires an exact **10-digit Indian mobile number** (starting with 6–9).\n"
            "• **Example:** `mobile 9876543210`"
        )
        return {
            "intent": "PROMPT_DOCTOR_MOBILE",
            "reply": reply,
            "quickSuggestions": ["Mobile 9876543210", "Edit form"] if has_active_booking else ["Delhi se Jaipur kal 3A"],
        }

    # 4. Impossible Passenger Age (e.g. "rohit 200 M" or "age 0" or "age 150")
    m_age = re.search(r"\b(?:age|umar|umra)\s*[:=-]?\s*(\d{1,4})\b", low)
    if m_age:
        age_v = int(m_age.group(1))
        if age_v < 1 or age_v > 125:
            reply = (
                f"👤 **Passenger age galat hai{name_suffix}!** `Age {age_v}` valid nahi hai.\n"
                "• IRCTC rules ke hisaab se passenger ki age **1 se 125 saal** ke beech honi chahiye (5 saal se chhote bachche Infant me add hote hain).\n"
                "• **Sahi Example:** `Rohit Verma 28 M lower`"
                if lang != "en"
                else f"👤 **Invalid passenger age{name_suffix}!** Age `{age_v}` is outside IRCTC's valid range (**1–125 years**).\n"
                "• **Example:** `Rohit Verma 28 M lower`"
            )
            return {
                "intent": "PROMPT_DOCTOR_AGE",
                "reply": reply,
                "quickSuggestions": ["Rohit Verma 28 M lower", "Edit form"] if has_active_booking else ["Delhi se Jaipur kal 3A"],
            }

    # 5. Station-Aware Diagnosis (Single City / Same Origin=Dest / Station Spelling Typo "Did You Mean?")
    if station_index is not None:
        # 5a. Check explicit connector ("X se Y" / "X to Y") where one side had a typo OR both sides are identical!
        m_conn = re.search(
            r"([a-z\u0900-\u097F]{2,20})\s+(?:se|to|from|->|→|ते|से)\s+([a-z\u0900-\u097F]{2,20})",
            text,
            re.IGNORECASE,
        )
        if m_conn:
            left_tok, right_tok = m_conn.group(1).strip(), m_conn.group(2).strip()
            # Ignore everyday non-rail connector phrases ("ist to indian", "monday to friday", "how to handle")
            non_rail_left = {"how", "what", "why", "want", "need", "try", "going", "convert", "translate", "compare", "ist", "utc", "usd", "inr", "monday", "dil", "man", "ghar", "subah", "back", "talk", "listen", "reply", "send", "write", "can", "could", "time", "ratio", "zero", "start", "face", "day"}
            non_rail_right = {"indian", "inr", "english", "hindi", "friday", "office", "home", "work", "sleep", "handle", "shukriya", "shaam", "samsung", "mahabharata", "hero", "boss", "client", "know", "you", "me", "it", "the"}
            if left_tok.lower() not in non_rail_left and right_tok.lower() not in non_rail_right:
                st_l, sc_l = station_index.resolve_station(left_tok)
                st_r, sc_r = station_index.resolve_station(right_tok)
                cls_lbl = _extract_class_label(text)
                dt_lbl = _extract_date_label(text)

                # Same origin & destination ("delhi se delhi kal 3A")
                if st_l and st_r and sc_l >= 0.85 and sc_r >= 0.85 and st_l.code == st_r.code:
                    alt_dests = _POPULAR_DESTINATIONS.get(st_l.code, ["Mumbai", "Jaipur", "Delhi", "Lucknow"])
                    alt_dests = [d for d in alt_dests if d.lower() != st_l.full_name.lower()][:3]
                    reply = (
                        f"🔄 **From aur To dono same station ho gaye{name_suffix}!** (**{st_l.full_name} ({st_l.code}) → {st_l.full_name} ({st_l.code})**) 😊\n"
                        f"• Kripya alag destination batayein — ya neeche se popular route tap karein:"
                        if lang != "en"
                        else f"🔄 **Origin and Destination are the same station{name_suffix}!** (**{st_l.full_name} ({st_l.code})**) 😊\n"
                        f"• Please choose a different destination below:"
                    )
                    return {
                        "intent": "PROMPT_DOCTOR_SAME_STATION",
                        "reply": reply,
                        "quickSuggestions": [f"{st_l.full_name} se {d} {dt_lbl} {cls_lbl}" for d in alt_dests],
                    }

                # One side is strong, other side looks like a spelling typo -> "Did you mean?"
                if st_l and sc_l >= 0.90 and (not st_r or sc_r < 0.85):
                    if st_r and sc_r >= 0.58:
                        fixed_q = f"{st_l.full_name} se {st_r.full_name} {dt_lbl} {cls_lbl}"
                        reply = (
                            f"🔎 **Destination spelling thodi unclear thi{name_suffix} (`{right_tok}`)**\n"
                            f"• ✅ Samjha gaya: **From {st_l.full_name} ({st_l.code})**, **{dt_lbl}**, **{cls_lbl}**\n"
                            f"• ❓ Kya aapka matlab **{st_r.full_name} ({st_r.code})** tha? Neeche 1-click me search karein:"
                            if lang != "en"
                            else f"🔎 **Destination spelling `{right_tok}` wasn't exact{name_suffix}**\n"
                            f"• ✅ Understood: **From {st_l.full_name} ({st_l.code})**, **{cls_lbl}**\n"
                            f"• ❓ Did you mean **{st_r.full_name} ({st_r.code})**? Tap below to search:"
                        )
                        return {
                            "intent": "PROMPT_DOCTOR_TYPO",
                            "reply": reply,
                            "quickSuggestions": [fixed_q, f"{st_l.full_name} se Jaipur {dt_lbl} {cls_lbl}"],
                        }
                    else:
                        alt_dests = _POPULAR_DESTINATIONS.get(st_l.code, ["Mumbai", "Jaipur", "Lucknow"])[:3]
                        reply = (
                            f"🔎 **Station `{right_tok}` Indian Railways list me nahi mila{name_suffix}!**\n"
                            f"• ✅ Samjha gaya: **From {st_l.full_name} ({st_l.code})**\n"
                            f"• ❌ `{right_tok}` valid railway station/city nahi laga — kripya sahi **city ya 2–4 letter station code** likhein (jaise `JP`, `MMCT`, `JU`, `LKO`)."
                            if lang != "en"
                            else f"🔎 **Couldn't find railway station `{right_tok}`{name_suffix}!**\n"
                            f"• ✅ Understood: **From {st_l.full_name} ({st_l.code})**\n"
                            f"• ❌ Please enter a valid city name or station code (e.g. `JP`, `MMCT`, `JU`)."
                        )
                        return {
                            "intent": "PROMPT_DOCTOR_UNKNOWN_STATION",
                            "reply": reply,
                            "quickSuggestions": [f"{st_l.full_name} se {d} {dt_lbl} {cls_lbl}" for d in alt_dests],
                        }

        # 5b. Single City Mentioned with Rail/Date/Class cue ("delhi kal 3A", "jaipur confirm", "mumbai 3A") — Missing 2nd Station!
        has_rail_or_date_cue = bool(
            re.search(
                r"\b(?:kal|parso|aaj|today|tomorrow|train|trains|ticket|seat|confirm|confrim|cnf|sleeper|sliper|tatkal|1a|2a|3a|3e|sl|cc|split|2\s*pnr)\b",
                low,
            )
        )
        words_clean = [w for w in re.findall(r"[a-zA-Z\u0900-\u097F]{2,}", text) if w.lower() not in {
            "kal", "parso", "aaj", "today", "tomorrow", "train", "trains", "ticket", "tickets", "seat", "seats",
            "confirm", "confrim", "confirmed", "cnf", "available", "avail", "sleeper", "sliper", "tatkal",
            "split", "pnr", "dekho", "dikhao", "check", "karo", "kro", "krdo", "chahiye", "chaiye", "please",
            "plz", "bhai", "yaar", "sir", "mujhe", "only", "sirf", "from", "to", "se", "me", "mein", "ki", "ka", "ke", "ko",
        }]
        if has_rail_or_date_cue and len(words_clean) <= 3 and not re.search(r"\b(?:se|to|->|→|ते|से)\b", low):
            found_city = None
            for w in words_clean:
                # Only trigger on high-confidence Tier-3/4 Indian cities so random words never false-match!
                st_c, sc_c = station_index.resolve_station(w)
                if st_c and sc_c >= 0.95 and st_c.tier >= 3 and w.lower() not in {"can", "time", "day", "car", "bus", "man", "sun", "new", "now", "way", "all"}:
                    found_city = st_c
                    break
            if found_city is not None:
                cls_lbl = _extract_class_label(text)
                dt_lbl = _extract_date_label(text)
                # Prefer user's frequent routes from MongoDB context if available!
                freq_chips: list[str] = []
                beh = (user_context or {}).get("behavior") if isinstance(user_context, dict) else None
                if isinstance(beh, dict):
                    for fr in (beh.get("frequentRoutes") or [])[:4]:
                        f_c = str(fr.get("from") or "").upper()
                        t_c = str(fr.get("to") or "").upper()
                        if f_c == found_city.code and t_c:
                            freq_chips.append(f"{found_city.full_name} se {t_c} {dt_lbl} {cls_lbl}")
                        elif t_c == found_city.code and f_c:
                            freq_chips.append(f"{f_c} se {found_city.full_name} {dt_lbl} {cls_lbl}")
                if not freq_chips:
                    dests = _POPULAR_DESTINATIONS.get(found_city.code, ["Delhi", "Mumbai", "Jaipur"])[:3]
                    freq_chips = [f"{found_city.full_name} se {d} {dt_lbl} {cls_lbl}" for d in dests]
                reply = (
                    f"🧭 **Ek station missing hai{name_suffix}!**\n"
                    f"• ✅ Samjha gaya: **{found_city.full_name} ({found_city.code})**, **{dt_lbl}**, **{cls_lbl}**\n"
                    f"• ❌ **Dusra station (From ya To)** nahi likha — bina dono stations ke train search nahi ho sakti 😊\n"
                    f"• **Sahi Format:** `{found_city.full_name} se [Destination] {dt_lbl} {cls_lbl}` — ya neeche se 1-tap karein:"
                    if lang != "en"
                    else f"🧭 **Missing one station{name_suffix}!**\n"
                    f"• ✅ Understood: **{found_city.full_name} ({found_city.code})**, **{cls_lbl}**\n"
                    f"• ❌ Please include both **From → To** stations (e.g. `{found_city.full_name} to Mumbai {dt_lbl} {cls_lbl}`) or tap below:"
                )
                return {
                    "intent": "PROMPT_DOCTOR_MISSING_STATION",
                    "reply": reply,
                    "quickSuggestions": freq_chips[:3],
                }

    return None
