"""Zero-RAM, <3ms B2B Indian Railways Agent Calculators & Train-Lookup Engine.

Handles:
1. Live IST Tatkal Countdown (Authorized Agent 10:30 AM AC / 11:30 AM Non-AC)
2. 60-Day ARP Booking Open Date Calculator ("15 april ki booking kab khulegi?")
3. Expected Chart Preparation Time Estimator ("kal subah 7 baje ki train ka chart kab banega?")
4. Child / Infant / Senior Citizen (SS) Eligibility Checker
5. Smart Standalone Train-Number & Train-Name Interactive Route/Ticket Assistant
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

_MONTH_LOOKUP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_TATKAL_COUNTDOWN_RE = re.compile(
    r"(?:\b(?:tatkal|tatkl|tq)\b.*\b(?:kitna\s*(?:time|tym|samay|waqt)|kitni\s*der|countdown|time\s*left|remaining|bacha|bache|baki|baaki|open\s*hone\s*me|khulne\s*me|kab\s*tak\s*khulega|abhi\s*open|chalu\s*hai)\b"
    r"|\b(?:kitna\s*(?:time|tym|samay|waqt)|kitni\s*der|time\s*left|countdown)\b.*\b(?:tatkal|tatkl|tq)\b)",
    re.IGNORECASE,
)

_ARP_CALC_RE = re.compile(
    r"(?:\b(?:booking|ticket|reservation)\s*(?:kab|when)\s*(?:khulegi|khulega|open\s*hogi|open\s*hoga|start\s*hogi|opens?)\b"
    r"|\b(?:kab|when)\s*(?:khulegi|khulega|open\s*hogi|opens?)\s*(?:booking|ticket)\b"
    r"|\b(?:aaj|today)\s*(?:max|maximum|kis\s*date\s*tak|kab\s*tak|last\s*date)\b.*\b(?:book|booking|ticket|arp)\b"
    r"|\b(?:max|maximum|last)\s*(?:booking\s*)?date\b.*\b(?:aaj|today|arp|60\s*days?)\b"
    r"|\b60\s*(?:day|days|din)\s*(?:advance|arp)\s*(?:date|calculator|calc)\b)",
    re.IGNORECASE,
)

_CHART_ESTIMATOR_RE = re.compile(
    r"\b(?:subah|morning|dopahar|afternoon|shaam|sham|evening|raat|rat|night|\d{1,2}(?::\d{2})?\s*(?:am|pm|baje))\b.*\b(?:chart|charting)\b.*\b(?:kab|when|time|baje|banega|banta|prepare)\b"
    r"|\b(?:chart|charting)\b.*\b(?:subah|morning|dopahar|afternoon|shaam|sham|evening|raat|rat|night|\d{1,2}(?::\d{2})?\s*(?:am|pm|baje))\b",
    re.IGNORECASE,
)

_AGE_QUOTA_RE = re.compile(
    r"(?:\b(\d{1,2})\s*(?:saal|sal|yr|yrs|year|years|age)?\s*(?:ke|ki|ka)?\s*(?:bachche|bache|bachcha|child|kid|baby|infant)\b.*\b(?:ticket|half|free|berth|seat|lagega|lagegi|rule)\b"
    r"|\b(?:child|kid|bachche|bache|infant)\b.*\b(\d{1,2})\s*(?:saal|sal|yr|yrs|year|years)\b"
    r"|\b(\d{2})\s*(?:saal|sal|yr|yrs|year|years)?\s*(?:male|female|m|f|mahila|lady|ladies|woman|man|aadmi|aurat)\b.*\b(?:senior|ss|lower\s*berth|quota|eligible|milega)\b"
    r"|\b(?:senior\s*citizen|ss\s*quota)\b.*\b(\d{2})\b)",
    re.IGNORECASE,
)

_ROUTE_CONNECTOR_RE = re.compile(
    r"\b(?:se|to|from|ते|से)\b|->|→",
    re.IGNORECASE,
)

_TRAIN_ACTION_TICKET_RE = re.compile(
    r"\b(?:ticket|tickets|book|booking|seat|seats|availability|avail|avl|confirm|cnf|check\s*seat|berth|ticket\s*krn|book\s*krn)\b",
    re.IGNORECASE,
)

_TRAIN_ACTION_STOPS_RE = re.compile(
    r"\b(?:route|stops?|halt|halts|schedule|timetable|time\s*table|kaha\s*se\s*kaha|kahan\s*se\s*kahan|kaha\s*kaha\s*rukti|station\s*list|details?|info|information|konsi\s*train|kaunsi\s*train|running\s*days?)\b",
    re.IGNORECASE,
)

_TRAIN_FOLLOWUP_TICKET_RE = re.compile(
    r"^(?:haan|ha|yes|ji)?\s*(?:is\s*(?:train\s*)?(?:ki|me|mein|ka)?\s*)?(?:ticket|book|booking|seat|availability|avail|check\s*seat)(?:\s+(?:krni|karni|karna|krna|karo|kro|dekhni|dekhna|dekho|check|chahiye|hai|h))*\s*[?.!]*$",
    re.IGNORECASE,
)

_TRAIN_FOLLOWUP_STOPS_RE = re.compile(
    r"^(?:iska|iski|is\s*train\s*ka)?\s*(?:full\s*)?(?:route|stops?|halts?|schedule|timetable|time\s*table|station\s*list|kaha\s*kaha\s*rukti\s*hai|running\s*days?)(?:\s+(?:dikhao|batao|btao|dekho|dekhna|hai))*\s*[?.!]*$",
    re.IGNORECASE,
)

_GENERIC_TRAIN_FILLER_RE = re.compile(
    r"\b(?:train|trains|ka|ki|ke|ko|me|mein|details?|info|information|route|stops?|schedule|timetable|time\s*table|kaha\s*se\s*kaha|kahan\s*se\s*kahan|chalti|chlri|chlti|hai|h|batao|btao|dikhao|dekho|check|karo|kro|ticket|book|booking|krna|karna|krni|karni|number|no\.?|name|naam|konsi|kaunsi|please|plz|pls)\b",
    re.IGNORECASE,
)


def _fmt_duration_hm(total_seconds: int) -> str:
    secs = max(0, int(total_seconds))
    hrs = secs // 3600
    mins = (secs % 3600) // 60
    rem_s = secs % 60
    if hrs > 0 and mins > 0:
        return f"**{hrs} hr {mins} min**"
    if hrs > 0:
        return f"**{hrs} hr**"
    if mins > 0:
        return f"**{mins} min**"
    return f"**{rem_s} sec**"


def handle_tatkal_countdown(
    raw: str,
    *,
    lang: str,
    name_suffix: str,
    now_ist: datetime | None = None,
) -> dict[str, Any] | None:
    """Computes live IST countdown to Authorized Agent Tatkal windows (10:30 AM AC / 11:30 AM Non-AC)."""
    if not _TATKAL_COUNTDOWN_RE.search(raw):
        return None

    now = (now_ist or datetime.now(_IST)).astimezone(_IST)
    today = now.date()
    now_str = now.strftime("%I:%M %p IST").lstrip("0")

    ac_open_today = now.replace(hour=10, minute=30, second=0, microsecond=0)
    sl_open_today = now.replace(hour=11, minute=30, second=0, microsecond=0)

    # Next AC 10:30 AM window
    if now < ac_open_today:
        ac_diff = int((ac_open_today - now).total_seconds())
        ac_journey = (today + timedelta(days=1)).strftime("%d %b (%a)")
        ac_status = (
            f"{_fmt_duration_hm(ac_diff)} baaki (aaj **10:30 AM IST** — journey **{ac_journey}** ke liye)"
            if lang != "en"
            else f"{_fmt_duration_hm(ac_diff)} left (today **10:30 AM IST** for **{ac_journey}**)"
        )
    elif now < ac_open_today + timedelta(hours=1):
        ac_journey = (today + timedelta(days=1)).strftime("%d %b (%a)")
        ac_status = (
            f"🔥 **ABHI OPEN HAI!** (aaj 10:30 AM se active — journey **{ac_journey}** ke liye)"
            if lang != "en"
            else f"🔥 **OPEN RIGHT NOW!** (active since 10:30 AM IST for **{ac_journey}**)"
        )
    else:
        ac_next = ac_open_today + timedelta(days=1)
        ac_diff = int((ac_next - now).total_seconds())
        ac_journey = (today + timedelta(days=2)).strftime("%d %b (%a)")
        ac_status = (
            f"Aaj ka window open ho chuka hai; agla **kal 10:30 AM IST** ({_fmt_duration_hm(ac_diff)} baaki — journey **{ac_journey}** ke liye)"
            if lang != "en"
            else f"Today's window is open; next opens **tomorrow 10:30 AM IST** ({_fmt_duration_hm(ac_diff)} left — for **{ac_journey}**)"
        )

    # Next Sleeper/Non-AC 11:30 AM window
    if now < sl_open_today:
        sl_diff = int((sl_open_today - now).total_seconds())
        sl_journey = (today + timedelta(days=1)).strftime("%d %b (%a)")
        sl_status = (
            f"{_fmt_duration_hm(sl_diff)} baaki (aaj **11:30 AM IST** — journey **{sl_journey}** ke liye)"
            if lang != "en"
            else f"{_fmt_duration_hm(sl_diff)} left (today **11:30 AM IST** for **{sl_journey}**)"
        )
    elif now < sl_open_today + timedelta(hours=1):
        sl_journey = (today + timedelta(days=1)).strftime("%d %b (%a)")
        sl_status = (
            f"🔥 **ABHI OPEN HAI!** (aaj 11:30 AM se active — journey **{sl_journey}** ke liye)"
            if lang != "en"
            else f"🔥 **OPEN RIGHT NOW!** (active since 11:30 AM IST for **{sl_journey}**)"
        )
    else:
        sl_next = sl_open_today + timedelta(days=1)
        sl_diff = int((sl_next - now).total_seconds())
        sl_journey = (today + timedelta(days=2)).strftime("%d %b (%a)")
        sl_status = (
            f"Aaj ka window open ho chuka hai; agla **kal 11:30 AM IST** ({_fmt_duration_hm(sl_diff)} baaki — journey **{sl_journey}** ke liye)"
            if lang != "en"
            else f"Today's window is open; next opens **tomorrow 11:30 AM IST** ({_fmt_duration_hm(sl_diff)} left — for **{sl_journey}**)"
        )

    reply = (
        f"⏱️ **Live Agent Tatkal Countdown{name_suffix}** *(Abhi IST: **{now_str}**)*:\n"
        f"• **AC Classes (1A/2A/3A/3E/CC/EC):** {ac_status}\n"
        f"• **Non-AC Classes (SL/2S):** {sl_status}\n"
        "💡 *Note: Authorized Agent ID par AC 10:30 AM aur SL 11:30 AM IST khulta hai (max 4 pax/PNR).*"
        if lang != "en"
        else f"⏱️ **Live Agent Tatkal Countdown{name_suffix}** *(Current IST: **{now_str}**)*:\n"
        f"• **AC Classes (1A/2A/3A/3E/CC/EC):** {ac_status}\n"
        f"• **Non-AC Classes (SL/2S):** {sl_status}\n"
        "💡 *Authorized Agent Tatkal opens at 10:30 AM (AC) and 11:30 AM IST (Non-AC), max 4 pax/PNR.*"
    )

    return {
        "intent": "TATKAL_COUNTDOWN",
        "reply": reply,
        "quickSuggestions": [
            "Delhi se Mumbai kal 3A tatkal",
            "Delhi se Jaipur kal SL tatkal",
            "Aaj max kis date tak book ho sakta hai?",
        ],
    }


def handle_arp_open_date(
    raw: str,
    *,
    lang: str,
    name_suffix: str,
    now_ist: datetime | None = None,
) -> dict[str, Any] | None:
    """Calculates 60-day IRCTC Advance Reservation Period (ARP) booking opening date."""
    if not _ARP_CALC_RE.search(raw):
        return None

    now = (now_ist or datetime.now(_IST)).astimezone(_IST)
    today = now.date()
    max_bookable = today + timedelta(days=60)

    # Check if user specified a target journey date ("15 april", "20 mar 2027", "15/04")
    low = raw.lower()
    target_d: date | None = None

    m_dm = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+(20\d{2}))?\b",
        low,
    )
    m_md = re.search(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s+(20\d{2}))?\b",
        low,
    )
    m_num = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](20\d{2}))?\b", low)

    day_v: int | None = None
    mon_v: int | None = None
    yr_v: int | None = None
    if m_dm:
        day_v = int(m_dm.group(1))
        mon_v = _MONTH_LOOKUP.get(m_dm.group(2))
        yr_v = int(m_dm.group(3)) if m_dm.group(3) else None
    elif m_md:
        mon_v = _MONTH_LOOKUP.get(m_md.group(1))
        day_v = int(m_md.group(2))
        yr_v = int(m_md.group(3)) if m_md.group(3) else None
    elif m_num:
        day_v = int(m_num.group(1))
        mon_v = int(m_num.group(2))
        yr_v = int(m_num.group(3)) if m_num.group(3) else None

    if day_v and mon_v and 1 <= mon_v <= 12:
        cand_yr = yr_v or today.year
        max_d = calendar.monthrange(cand_yr, mon_v)[1]
        if 1 <= day_v <= max_d:
            cand = date(cand_yr, mon_v, day_v)
            if yr_v is None and cand < today:
                next_max = calendar.monthrange(cand_yr + 1, mon_v)[1]
                if day_v <= next_max:
                    cand = date(cand_yr + 1, mon_v, day_v)
            target_d = cand

    if target_d:
        open_d = target_d - timedelta(days=60)
        tgt_lbl = target_d.strftime("%d %b %Y (%a)")
        open_lbl = open_d.strftime("%d %b %Y (%a)")
        if target_d <= max_bookable:
            reply = (
                f"🎉 **Good news{name_suffix}!** **{tgt_lbl}** ki booking **ALREADY OPEN** hai (aaj se {(target_d - today).days} din baaki hain)!\n"
                f"• Abhi seedha route likhkar live seats check karein (e.g. `Delhi se Mumbai {target_d.strftime('%d %b')} 3A`)."
                if lang != "en"
                else f"🎉 **Good news{name_suffix}!** Booking for **{tgt_lbl}** is **ALREADY OPEN** ({(target_d - today).days} days from today)!\n"
                f"• Drop a route like `Delhi to Mumbai {target_d.strftime('%d %b')} 3A` to check seats now."
            )
            chips = [f"Delhi se Mumbai {target_d.strftime('%d %b')} 3A", "Tatkal khulne me kitna time bacha hai?"]
        else:
            wait_days = (open_d - today).days
            reply = (
                f"📅 **60-Day ARP Booking Open Date{name_suffix}:**\n"
                f"• **Journey Date:** {tgt_lbl}\n"
                f"• **Booking Open Date:** **{open_lbl}** (**{wait_days} din** baad)\n"
                f"• **Authorized Agent Timing:** Subah **8:30 AM IST** *(Personal ID: 8:00 AM IST)*\n"
                f"• *Aaj aap max **{max_bookable.strftime('%d %b %Y')}** tak ki journey book kar sakte hain.*"
                if lang != "en"
                else f"📅 **60-Day ARP Booking Open Date{name_suffix}:**\n"
                f"• **Journey Date:** {tgt_lbl}\n"
                f"• **Opens On:** **{open_lbl}** (in **{wait_days} day(s)**)\n"
                f"• **Authorized Agent Time:** **8:30 AM IST** *(Personal ID: 8:00 AM IST)*"
            )
            chips = [f"Delhi se Mumbai {max_bookable.strftime('%d %b')} 3A", "Tatkal khulne me kitna time bacha hai?"]
        return {"intent": "ARP_OPEN_DATE", "reply": reply, "quickSuggestions": chips}

    # General "aaj max kis date tak book hoga?"
    reply = (
        f"📅 **Aaj ki 60-Day Advance Booking Limit{name_suffix}:**\n"
        f"• **Aaj:** {today.strftime('%d %b %Y (%a)')}\n"
        f"• **Max Bookable Journey Date:** **{max_bookable.strftime('%d %b %Y (%a)')}** *(60 din advance)*\n"
        "• **Agent Opening Day Timing:** Subah **8:30 AM IST** (opening day par 8:00–8:30 AM sirf personal IDs ke liye hota hai).\n"
        "💡 Kisi specific date ke liye puchhein: `15 April ki booking kab khulegi?`"
        if lang != "en"
        else f"📅 **Today's 60-Day Advance Booking Limit{name_suffix}:**\n"
        f"• **Today:** {today.strftime('%d %b %Y (%a)')}\n"
        f"• **Max Bookable Date:** **{max_bookable.strftime('%d %b %Y (%a)')}** (60 days ahead)\n"
        "• **Authorized Agent Opening Time:** **8:30 AM IST**."
    )
    return {
        "intent": "ARP_OPEN_DATE",
        "reply": reply,
        "quickSuggestions": [
            f"Delhi se Mumbai {max_bookable.strftime('%d %b')} 3A",
            "Tatkal khulne me kitna time bacha hai?",
        ],
    }


def handle_chart_time_estimator(
    raw: str,
    *,
    lang: str,
    name_suffix: str,
) -> dict[str, Any] | None:
    """Estimates 1st & 2nd chart preparation time from a train departure clock time (without a 5-digit train no)."""
    if re.search(r"\b\d{5}\b", raw):
        return None
    if not _CHART_ESTIMATOR_RE.search(raw):
        return None

    low = raw.lower()
    m_time = re.search(
        r"(?:(subah|morning|dopahar|afternoon|shaam|sham|evening|raat|rat|night)\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)?",
        low,
    )
    if not m_time:
        return None
    period, h_s, mi_s, mer = m_time.groups()
    if not (period or mer):
        return None
    h = int(h_s)
    mi = int(mi_s or 0)
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        return None
    if mer == "pm" and h < 12:
        h += 12
    elif mer == "am" and h == 12:
        h = 0
    elif not mer or mer == "baje":
        if period in {"raat", "rat", "night", "shaam", "sham", "evening"} and h < 12:
            h += 12
        elif period in {"dopahar", "afternoon"} and 1 <= h <= 5:
            h += 12

    dep_dt = datetime(2026, 1, 2, h, mi)
    dep_lbl = dep_dt.strftime("%I:%M %p").lstrip("0")
    second_chart_lbl = (dep_dt - timedelta(minutes=30)).strftime("%I:%M %p").lstrip("0")

    if h < 12:
        first_chart_str = "Pichli raat **8:00 PM – 9:00 PM IST**" if lang != "en" else "Previous night **8:00 PM – 9:00 PM IST**"
    else:
        c1_lbl = (dep_dt - timedelta(hours=4)).strftime("%I:%M %p").lstrip("0")
        first_chart_str = f"Usi din **{c1_lbl} IST** *(departure se 4 ghante pehle)*" if lang != "en" else f"Same day **{c1_lbl} IST** *(4 hours prior)*"

    reply = (
        f"🕒 **Expected Chart Preparation Time{name_suffix}** *(Departure: **{dep_lbl}**)*:\n"
        f"• **1st Chart:** {first_chart_str}\n"
        f"• **2nd (Final) Chart:** **{second_chart_lbl} IST** *(departure se 30 min pehle)*\n"
        "💡 Exact station-wise live chart time dekhne ke liye train number + `chart` likhein (jaise `12952 chart`)!"
        if lang != "en"
        else f"🕒 **Expected Charting Time{name_suffix}** *(Departure: **{dep_lbl}**)*:\n"
        f"• **1st Chart:** {first_chart_str}\n"
        f"• **2nd (Final) Chart:** **{second_chart_lbl} IST** *(30 mins prior)*\n"
        "💡 Type a train number + `chart` (e.g. `12952 chart`) for exact station-wise timing!"
    )
    return {
        "intent": "CHART_TIME_ESTIMATOR",
        "reply": reply,
        "quickSuggestions": ["12952 chart", "Tatkal khulne me kitna time bacha hai?"],
    }


def handle_age_quota_checker(
    raw: str,
    *,
    lang: str,
    name_suffix: str,
) -> dict[str, Any] | None:
    """Answers IRCTC Child/Infant ticket & Senior Citizen (SS) quota eligibility questions."""
    m = _AGE_QUOTA_RE.search(raw)
    if not m:
        return None
    low = raw.lower()
    age_str = next((g for g in m.groups() if g), None)
    age = int(age_str) if age_str and age_str.isdigit() else None

    if re.search(r"\b(?:bachche|bache|bachcha|child|kid|baby|infant)\b", low):
        if age is not None and age < 5:
            reply = (
                f"👶 **{age} saal ke bachche (Infant 0–4 yrs)** ke liye{name_suffix}:\n"
                "• **Ticket Free** hota hai (alag berth nahi milti) — bas booking form ke **Infants** section me naam & age add karna hota hai."
            )
        elif age is not None and 5 <= age <= 11:
            reply = (
                f"🧒 **{age} saal ke bachche (Child 5–11 yrs)** ke liye{name_suffix}:\n"
                "• **Without Separate Berth:** Half adult fare lagta hai.\n"
                "• **With Separate Berth (recommended overnight):** Full adult fare lagta hai aur apni alag berth milti hai."
            )
        else:
            reply = (
                f"🧒 **IRCTC Child / Infant Rules{name_suffix}:**\n"
                "• **0–4 saal:** Free travel (no berth, Infants section me add karein).\n"
                "• **5–11 saal:** Bina berth ke half fare, ya alag berth ke saath full adult fare.\n"
                "• **12+ saal:** Full adult ticket."
            )
        return {
            "intent": "AGE_QUOTA_CHECKER",
            "reply": reply,
            "quickSuggestions": ["Delhi se Mumbai kal 3A", "Tatkal khulne me kitna time bacha hai?"],
        }

    # Senior Citizen (SS) eligibility
    is_female = bool(re.search(r"\b(?:female|f|mahila|lady|ladies|woman|aurat)\b", low))
    is_male = bool(re.search(r"\b(?:male|m|man|aadmi)\b", low))
    if age is not None:
        if is_female:
            eligible = age >= 45
            reply = (
                f"👵 **{age} yrs Female** ke liye **Senior Citizen (`SS`) Lower Berth Quota**{name_suffix}: "
                + (
                    "✅ **100% ELIGIBLE hain!** (Female ke liye minimum age **45+ yrs** hai — max 2 eligible passengers per PNR par guaranteed Lower Berth quota milta hai)."
                    if eligible
                    else f"❌ Abhi eligible nahi hain — Female ke liye `SS` quota **45+ yrs** se start hota hai (waise aap **Ladies `LD` quota** try kar sakte hain!)."
                )
            )
        elif is_male:
            eligible = age >= 60
            reply = (
                f"👴 **{age} yrs Male** ke liye **Senior Citizen (`SS`) Lower Berth Quota**{name_suffix}: "
                + (
                    "✅ **100% ELIGIBLE hain!** (Male ke liye minimum age **60+ yrs** hai — `SS` quota me confirmed Lower Berth seats milti hain)."
                    if eligible
                    else f"❌ Abhi eligible nahi hain — Male ke liye `SS` quota **60+ yrs** se start hota hai (normal `GN` me `Lower Berth` preference choose kar sakte hain)."
                )
            )
        else:
            reply = (
                f"👴👵 **IRCTC Senior Citizen (`SS`) Quota Eligibility{name_suffix}:**\n"
                "• **Male:** **60+ saal** | **Female:** **45+ saal** (single ya max 2 eligible passengers per PNR)."
            )
        return {
            "intent": "AGE_QUOTA_CHECKER",
            "reply": reply,
            "quickSuggestions": ["Delhi se Jaipur kal 3A SS", "Tatkal khulne me kitna time bacha hai?"],
        }
    return None


def handle_train_lookup_or_followup(
    raw: str,
    *,
    lang: str,
    name_suffix: str,
    train_index: Any | None,
    u_state: dict[str, Any],
    has_active_booking: bool,
    last_assistant_intent: str,
) -> dict[str, Any] | None:
    """Handles standalone 5-digit train numbers, standalone train names, and interactive follow-ups.

    Returns a full response dict (with `trainLookup` metadata for rail-apis route enrichment),
    or None if the prompt is not a standalone train lookup.
    """
    if has_active_booking:
        return None
    if last_assistant_intent in {"BOOK_CLARIFY_TRAIN", "BOOK_CLARIFY_CLASS_QUOTA"}:
        return None

    text = (raw or "").strip()
    low = text.lower()

    # Never intercept explicit charting requests ("12952 chart" -> handled by charting card)
    if re.search(r"\bchart(?:ing)?\b", low) and re.search(r"\b\d{5}\b", low):
        return None

    focused_train_no = str(u_state.get("focusedTrainNumber") or "").strip()
    focused_train_name = str(u_state.get("focusedTrainName") or "").strip()
    in_train_inspect_mode = str(u_state.get("mode") or "") == "TRAIN_INSPECTING" and bool(focused_train_no)

    # 1. Interactive Follow-up while inspecting a train ("ticket krni hai", "stops dikhao")
    if in_train_inspect_mode:
        if _TRAIN_FOLLOWUP_TICKET_RE.fullmatch(text):
            t_lbl = f"{focused_train_no} {focused_train_name}".strip()
            return {
                "intent": "TRAIN_ASK_FROM_TO",
                "reply": (
                    f"Zaroor{name_suffix}! 🎫 **{t_lbl}** ki ticket check karne ke liye bas **From → To station** aur **Date** batayein (e.g. `NDLS se MMCT kal 3A`), main turant live seats dikha dunga!"
                    if lang != "en"
                    else f"Sure{name_suffix}! 🎫 To check seats on **{t_lbl}**, just share **From → To stations** and **Date** (e.g. `NDLS to MMCT tomorrow 3A`)!"
                ),
                "trainLookup": {
                    "mode": "ASK_ROUTE",
                    "trainNumber": focused_train_no,
                    "trainName": focused_train_name or None,
                    "intentHint": "ticket",
                },
                "quickSuggestions": [f"{focused_train_no} route", f"{focused_train_no} chart"],
                "stateUpdates": {
                    "mode": "TRAIN_INSPECTING",
                    "focusedTrainNumber": focused_train_no,
                    "focusedTrainName": focused_train_name or None,
                    "pendingSlot": "ROUTE_FOR_TRAIN",
                },
            }
        if _TRAIN_FOLLOWUP_STOPS_RE.fullmatch(text):
            return {
                "intent": "TRAIN_LOOKUP",
                "reply": f"Train **{focused_train_no}** ka complete route aur stops nikal raha hoon...",
                "trainLookup": {
                    "mode": "STOPS",
                    "trainNumber": focused_train_no,
                    "trainName": focused_train_name or None,
                    "intentHint": "stops",
                },
                "quickSuggestions": ["Ticket krni hai", f"{focused_train_no} chart"],
                "stateUpdates": {
                    "mode": "TRAIN_INSPECTING",
                    "focusedTrainNumber": focused_train_no,
                    "focusedTrainName": focused_train_name or None,
                    "pendingSlot": "TRAIN_ACTION",
                },
            }

    # Do NOT intercept full route queries ("Delhi se Mumbai 12952 kal", "NDLS-MMCT 3A 12952 nahi mili to 12954") — let TRAIN_SEARCH handle those!
    has_explicit_route = bool(
        (
            re.search(r"\b[a-z]{2,}\s+(?:se|to|ते|से)\s+[a-z]{2,}\b|->|→|\b[a-z]{2,12}-[a-z]{2,12}\b", low)
            and not re.search(r"\bkaha[n]?\s+se\s+kaha[n]?\b", low)
        )
        or len(re.findall(r"\b\d{5}\b", text)) >= 2
    )
    if has_explicit_route:
        return None

    # 2. Standalone 5-digit Train Number ("12952", "12952 details", "12952 kaha se kaha chalti hai", "12952 ticket krni hai")
    m_num = re.search(r"\b(\d{5})\b", text)
    if m_num and not re.search(r"\b\d{10}\b", text):
        t_no = m_num.group(1)
        # Guard against non-train numeric contexts (e.g. fare/budget "under 12000")
        if re.search(rf"(?:under|below|max|budget|rs\.?|₹)\s*{t_no}\b", low):
            return None
        t_rec = (
            train_index.by_number.get(t_no)
            if train_index is not None and hasattr(train_index, "by_number")
            else None
        )
        t_name = t_rec.name if t_rec is not None else ""
        wants_ticket = bool(_TRAIN_ACTION_TICKET_RE.search(low))
        wants_stops = bool(_TRAIN_ACTION_STOPS_RE.search(low))
        intent_hint = "ticket" if wants_ticket else ("stops" if wants_stops else "overview")

        # Only trigger when prompt is primarily about this train (<= 12 words)
        if len(text.split()) <= 12:
            return {
                "intent": "TRAIN_LOOKUP",
                "reply": (
                    f"Train **{t_no}{f' ({t_name})' if t_name else ''}** ki details fetch kar raha hoon..."
                    if lang != "en"
                    else f"Fetching details for train **{t_no}{f' ({t_name})' if t_name else ''}**..."
                ),
                "trainLookup": {
                    "mode": "NUMBER",
                    "trainNumber": t_no,
                    "trainName": t_name or None,
                    "intentHint": intent_hint,
                },
                "quickSuggestions": [
                    "Ticket krni hai",
                    f"{t_no} full route",
                    f"{t_no} chart",
                ],
                "stateUpdates": {
                    "mode": "TRAIN_INSPECTING",
                    "focusedTrainNumber": t_no,
                    "focusedTrainName": t_name or None,
                    "pendingSlot": "TRAIN_ACTION",
                },
            }

    # 3. Standalone Train Name ("Ranikhet Express", "Mumbai Rajdhani", "Vande Bharat", "Mandore Express", "Golden Temple")
    if train_index is None or len(text.split()) > 9:
        return None
    # Skip greetings, FAQs, dates-only, or short 1-2 char tokens
    if re.search(
        r"\b(?:hi|hello|hey|namaste|thanks|bye|joke|tatkal|pnr|tdr|rac|gnwl|rlwl|pqwl|arp|booking\s*kab|chart\s*kab|weekend|trip|suggest|who\s*are\s*you|kaun\s*ho|kya\s*kar)\b",
        low,
    ):
        return None

    cleaned_name = _GENERIC_TRAIN_FILLER_RE.sub(" ", low)
    cleaned_name = re.sub(r"[^a-z\s]", " ", cleaned_name)
    cleaned_name = re.sub(r"\s+", " ", cleaned_name).strip()
    if len(cleaned_name) < 4:
        return None

    resolved = train_index.resolve_train_query(cleaned_name, max_matches=6)
    if not resolved or float(resolved.get("score") or 0.0) < 0.86:
        return None

    wants_ticket = bool(_TRAIN_ACTION_TICKET_RE.search(low))
    wants_stops = bool(_TRAIN_ACTION_STOPS_RE.search(low))
    intent_hint = "ticket" if wants_ticket else ("stops" if wants_stops else "overview")

    matched_nums: list[str] = list(resolved.get("matchedTrainNumbers") or [])
    is_cat = bool(resolved.get("isCategory"))
    hint_label = str(resolved.get("matchedTrainName") or cleaned_name.title())

    # If generic category ("Rajdhani", "Vande Bharat", "Shatabdi", "Duronto"), collect top popular matching trains
    if is_cat or not matched_nums:
        cat_key = str(resolved.get("trainNameHint") or cleaned_name).lower()
        cat_hits = [
            t
            for t in getattr(train_index, "trains", [])
            if cat_key in (t.norm_name or "")
        ]
        # Prefer well-known 12xxx / 22xxx / 20xxx superfast/vande bharat train numbers first
        cat_hits.sort(
            key=lambda t: (
                0 if t.number.startswith(("12", "22", "20")) else 1,
                t.number,
            )
        )
        candidates = [
            {"trainNumber": t.number, "trainName": t.name}
            for t in cat_hits[:6]
        ]
        if not candidates:
            return None
        lines = "\n".join(
            f"• **{c['trainNumber']}** — {c['trainName']}" for c in candidates
        )
        return {
            "intent": "TRAIN_LOOKUP",
            "reply": (
                f"**{hint_label}** naam se kai trains chalti hain{name_suffix} 🚆:\n{lines}\n"
                "Bataiye inme se **kaunsi train number** ka route dekhna hai, ya seedha **From → To** likhein (e.g. `Delhi se Mumbai kal rajdhani`)!"
                if lang != "en"
                else f"Multiple **{hint_label}** trains operate on Indian Railways{name_suffix} 🚆:\n{lines}\n"
                "Pick a **train number** below for full route details, or type **From → To** (e.g. `Delhi to Mumbai tomorrow rajdhani`)!"
            ),
            "trainLookup": {
                "mode": "PICK_TRAIN",
                "trainName": hint_label,
                "candidateTrains": candidates,
                "intentHint": intent_hint,
            },
            "quickSuggestions": [c["trainNumber"] for c in candidates[:4]],
            "stateUpdates": {
                "mode": "TRAIN_INSPECTING",
                "pendingSlot": "TRAIN_PICK",
            },
        }

    # Specific train name matched (1-2 direction pair like 15013/15014 Ranikhet Exp, or up to 6)
    candidates = [
        {
            "trainNumber": num,
            "trainName": train_index.by_number[num].name
            if num in train_index.by_number
            else hint_label,
        }
        for num in matched_nums[:6]
    ]
    primary = candidates[0]
    return {
        "intent": "TRAIN_LOOKUP",
        "reply": (
            f"**{primary['trainNumber']} {primary['trainName']}** ki route details fetch kar raha hoon..."
            if lang != "en"
            else f"Fetching route details for **{primary['trainNumber']} {primary['trainName']}**..."
        ),
        "trainLookup": {
            "mode": "NAME",
            "trainNumber": primary["trainNumber"],
            "trainName": primary["trainName"],
            "candidateTrains": candidates,
            "intentHint": intent_hint,
        },
        "quickSuggestions": [
            "Ticket krni hai",
            *(c["trainNumber"] for c in candidates[1:3]),
            f"{primary['trainNumber']} chart",
        ][:4],
        "stateUpdates": {
            "mode": "TRAIN_INSPECTING",
            "focusedTrainNumber": primary["trainNumber"],
            "focusedTrainName": primary["trainName"],
            "pendingSlot": "TRAIN_ACTION",
        },
    }
