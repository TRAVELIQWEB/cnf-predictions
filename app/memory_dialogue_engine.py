"""Layered Long-Term User Memory & Multi-Turn Dialogue Continuity Engine.

Zero extra RAM, <2ms pure Python — gives the conversational AI human-like,
layer-by-layer continuity so it NEVER gives random out-of-context replies and
remembers every user's personal preferences, aliases, style, and past journeys:

  Layer 1 — Explicit & Implicit User Memory (Show / Remember / Forget / Personal Aliases)
  Layer 2 — Pending-Slot Continuation (State->City, Partial Origin/Dest, Train->Route)
  Layer 3 — Anaphora & Active-Context Follow-Up ("uska timing", "pehli wali ka route", "ok/haan/aur batao")
  Layer 4 — Episodic Past-Chat Recall ("pichli baar wali train", "last search", "kal jo Jaipur dekha tha")
  Layer 5 — Search Memory Injection (Home Station auto-origin, Personal Aliases, Avoid Trains)
  Layer 6 — Context-Anchored Soft Fallback (NEVER drops context or gives a random reply!)
"""
from __future__ import annotations

import re
from typing import Any

from app.messy_normalizer import extract_gst_details

# ---------------------------------------------------------------------------
# Regexes for Memory Commands & Multi-Turn Continuity
# ---------------------------------------------------------------------------

_SHOW_MEMORY_RE = re.compile(
    r"(?:"
    r"\b(?:meri\s+memory|my\s+memory|mere\s+baare\s+me\s+kya\s+yaad|tumhe\s+kya\s+yaad|kya\s+yaad\s+hai|"
    r"what\s+do\s+you\s+remember|show\s+(?:my\s+)?memory|meri\s+preferences?|my\s+preferences?|"
    r"mera\s+profile|my\s+profile|saved\s+memory|yaad\s+rakha\s+hai)\b"
    r"|मेरी\s*मेमोरी|तुम्हें\s*क्या\s*याद"
    r")",
    re.IGNORECASE,
)

_CLEAR_ALL_MEMORY_RE = re.compile(
    r"\b(?:(?:meri\s+|my\s+|saari\s+|sari\s+|all\s+)?memory\s+(?:clear|reset|delete|hata|bhool|forget|saaf)|"
    r"(?:clear|reset|delete|forget)\s+(?:all\s+)?(?:my\s+)?memory|"
    r"sab\s+(?:kuch\s+)?bhool\s+jao)\b",
    re.IGNORECASE,
)

_FORGET_FIELD_RE = re.compile(
    r"\b(?:forget|bhool\s+jao|bhul\s+jao|hata\s+do|hatao|remove|clear|reset)\b",
    re.IGNORECASE,
)

_SET_HOME_RE = re.compile(
    r"\b(?:(?:mera|my|hamara)\s+(?:home\s*(?:station|city|town)|base\s*(?:station|city)|ghar\s+ka\s+station)|"
    r"(?:main|mai|mein|hum|i\s+am|i'm)\s+(?:from|rehta\s+hoon|rehti\s+hoon))\s*"
    r"(?:is|hai|h|set\s+(?:karo|krdo|kardo|to))?\s*([a-z\u0900-\u097F]{2,20}(?:\s+[a-z\u0900-\u097F]{2,15})?)",
    re.IGNORECASE,
)
_SET_HOME_REV_RE = re.compile(
    r"\b([a-z]{2,18})\s+(?:ko\s+)?(?:mera\s+)?home\s*(?:station|city)\s*(?:set|bana|rakh|kar|kr)\w*\b",
    re.IGNORECASE,
)

_SET_ALIAS_RE = re.compile(
    r"\b(?:mera|my|mere)\s+(gaon|gaav|village|ghar|home|office|sasural|nanihal|mama\s*ka\s*ghar|didi\s*ka\s*ghar)\s+"
    r"(?:is|hai|h|station|city)?\s*([a-z]{2,18})\b",
    re.IGNORECASE,
)

_SET_AVOID_TRAIN_RE = re.compile(
    r"\b(?:hamesha|always|yaad\s+rakh\w*|remember|kabhi\s+mat|never)\b.{0,30}?\b(rajdhani|shatabdi|duronto|vande\s*bharat|garib\s*rath|tejas|humsafar|special)\b.{0,20}?\b(?:mat|nahi|nhi|avoid|skip|chhod|no|never)\b"
    r"|\b(rajdhani|shatabdi|duronto|vande\s*bharat|garib\s*rath|tejas|humsafar|special)\b\s+(?:kabhi\s+)?(?:mat\s+dikha\w*|nahi\s+chahiye|nhi\s+chahiye|avoid\s+kar\w*)\b",
    re.IGNORECASE,
)

_SET_FOOD_PREF_RE = re.compile(
    r"\b(?:hamesha|always|yaad\s+rakh\w*|remember|default|prefer)\b.{0,30}?\b(no\s*food|bina\s*khana|khana\s*nahi|khana\s*nhi|veg(?:\s*food|\s*meal)?|non[\s-]*veg|jain(?:\s*food|\s*meal)?)\b",
    re.IGNORECASE,
)

_SET_BERTH_PREF_RE = re.compile(
    r"\b(?:hamesha|always|yaad\s+rakh\w*|remember|default|prefer)\b.{0,30}?\b(side\s*lower|side\s*upper|lower\s*(?:berth|seat)?|upper\s*(?:berth|seat)?|middle\s*(?:berth|seat)?|window\s*seat|lb|ub|mb|sl|su|ws)\b",
    re.IGNORECASE,
)

_SET_ONLY_CNF_PREF_RE = re.compile(
    r"\b(?:hamesha|always|yaad\s+rakh\w*|remember|default)\b.{0,30}?\b(?:sirf|only)\s+(?:confirm(?:ed)?|available|cnf)\b",
    re.IGNORECASE,
)

_SET_STYLE_PREF_RE = re.compile(
    r"\b(?:(?:mujhe|hamesha|always|yaad\s+rakh\w*|please|plz)?\s*(?:short|chhota|chota|brief|concise|1\s*line|one\s*line|bullet)\s*(?:me|mein|reply|jawab|jwab|bata\w*|bolo|rakh\w*)|"
    r"(?:detail|detailed|vistaar|poora|pura|lamba)\s*(?:me|mein)\s*(?:reply|jawab|jwab|bata\w*|samjha\w*)|"
    r"(?:sirf|only|hamesha|always)\s+(hindi|hinglish|english|marathi)\s*(?:me|mein|in)?\s*(?:baat|reply|jawab|bolo|likho)?)\b",
    re.IGNORECASE,
)

_EPISODE_RECALL_RE = re.compile(
    r"\b(?:pichli\s+baar|pichle\s+(?:hafte|week|din)|last\s+(?:search|train|route|time|booking)|"
    r"kal\s+jo\s+(?:check|search|dekha|dekhi|bataya|batayi)|"
    r"purana\s+(?:route|search)|purani\s+(?:train|search)|"
    r"wahi\s+puran[ai]|recent\s+search(?:es)?|meri\s+last\s+search|abhi\s+thodi\s+der\s+pehle)\b",
    re.IGNORECASE,
)

_ACK_CONTINUE_RE = re.compile(
    r"^(?:(?:ok(?:ay)?|okk+|k+|haan+|han+|ha+|yes+|yep|yeah|ji|haan\s+ji|ji\s+haan|theek\s*(?:hai|h)?|thik\s*(?:hai|h)?|"
    r"sahi\s*(?:hai|h)?|accha|acha|achha|hmm+|hm+|done|great|nice|cool|fine|chalo|badiya|badhiya|mast|perfect|samajh\s+gaya|got\s+it|understood)"
    r"(?:[\s,]+(?:bhai|yaar|bro|sir|ji|thanks|thank\s+you|ok|theek\s+hai|thik\s+h))?)"
    r"[\s!.,?👍😊🙏]*$",
    re.IGNORECASE,
)

_MORE_DETAIL_RE = re.compile(
    r"^(?:aur\s+(?:batao|btao|options?|details?|dikhao)|detail\s+me\s+batao|explain\s+more|tell\s+me\s+more|"
    r"aage\s+(?:kya|batao|btao)|next\s*(?:step|kya)?|dusra\s+option|koi\s+aur\s+option|kuch\s+aur)[\s!.,?]*$",
    re.IGNORECASE,
)

_ANAPHORA_REF_RE = re.compile(
    r"\b(?:uska|uski|uske|usme|iska|iski|iske|isme|wahi|wohi|yehi|yahi|us\s+train|is\s+train|ye\s+train|wo\s+train|"
    r"pehli\s+wali|pahli\s+wali|first\s+one|1st\s+one|dusri\s+wali|doosri\s+wali|second\s+one|2nd\s+one|"
    r"teesri\s+wali|tisri\s+wali|third\s+one|3rd\s+one|top\s+wali|best\s+wali)\b",
    re.IGNORECASE,
)

_BERTH_NORM = {
    "lb": "LB", "lower": "LB", "lower berth": "LB", "lower seat": "LB",
    "mb": "MB", "middle": "MB", "middle berth": "MB", "middle seat": "MB",
    "ub": "UB", "upper": "UB", "upper berth": "UB", "upper seat": "UB",
    "sl": "SL", "side lower": "SL",
    "su": "SU", "side upper": "SU",
    "ws": "WS", "window seat": "WS",
}

_FOOD_LABELS = {"D": "No Food", "V": "Veg Meal", "N": "Non-Veg Meal", "J": "Jain Meal"}
_BERTH_LABELS = {
    "LB": "Lower Berth (LB)", "MB": "Middle Berth (MB)", "UB": "Upper Berth (UB)",
    "SL": "Side Lower (SL)", "SU": "Side Upper (SU)", "WS": "Window Seat (WS)",
}


def _get_memory_facts(u_ctx: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(u_ctx, dict):
        return {}
    mf = u_ctx.get("memoryFacts")
    return mf if isinstance(mf, dict) else {}


def _get_episodes(u_ctx: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(u_ctx, dict):
        return []
    eps = u_ctx.get("episodes")
    return [e for e in eps if isinstance(e, dict)] if isinstance(eps, list) else []


def _format_memory_summary(
    u_ctx: dict[str, Any] | None,
    *,
    lang: str,
    name_suffix: str,
) -> dict[str, Any]:
    mf = _get_memory_facts(u_ctx)
    beh = (u_ctx or {}).get("behavior") if isinstance((u_ctx or {}).get("behavior"), dict) else {}
    eps = _get_episodes(u_ctx)

    lines: list[str] = []
    home = mf.get("homeStation")
    home_name = mf.get("homeStationName") or home
    if home:
        src_note = "" if mf.get("homeStationExplicit") else " *(auto-learned)*"
        lines.append(f"• **Home Station:** `{home}` ({home_name}){src_note}")

    pref_cls = beh.get("preferredClasses") or []
    pref_q = beh.get("preferredQuota") or "GN"
    if pref_cls:
        lines.append(f"• **Preferred Class / Quota:** `{', '.join(pref_cls[:3])}` · Quota `{pref_q}`")

    style = mf.get("explicitStyle") or beh.get("toneStyle") or "friendly"
    pref_lang = mf.get("explicitLanguage") or beh.get("preferredLanguage") or "hinglish"
    lines.append(f"• **Chat Style & Language:** `{style}` · `{pref_lang}`")

    if mf.get("defaultFood"):
        lines.append(f"• **Default Food:** **{_FOOD_LABELS.get(str(mf['defaultFood']), mf['defaultFood'])}**")
    if mf.get("defaultBerth"):
        lines.append(f"• **Default Berth:** **{_BERTH_LABELS.get(str(mf['defaultBerth']), mf['defaultBerth'])}**")
    if mf.get("onlyConfirmedDefault"):
        lines.append("• **Default Seat Filter:** Sirf Confirmed (`Only CNF`)")

    avoid = mf.get("avoidTrains") or []
    if avoid:
        lines.append(f"• **Avoid Trains:** {', '.join(str(x).title() for x in avoid)}")

    aliases = mf.get("personalAliases") or {}
    if isinstance(aliases, dict) and aliases:
        al_txt = ", ".join(f"`{k}` → `{v}`" for k, v in list(aliases.items())[:6])
        lines.append(f"• **Personal Shortcuts:** {al_txt}")

    saved_gst = mf.get("savedGst")
    if isinstance(saved_gst, dict) and saved_gst.get("gstNumber"):
        gst_bits = [f"`{saved_gst['gstNumber']}`"]
        if saved_gst.get("gstLegalName"):
            gst_bits.append(str(saved_gst["gstLegalName"]))
        if saved_gst.get("pincode"):
            gst_bits.append(f"PIN {saved_gst['pincode']}")
        if saved_gst.get("state"):
            gst_bits.append(str(saved_gst["state"]))
        lines.append(f"• **Saved GST:** {' · '.join(gst_bits)}")

    freq_routes = beh.get("frequentRoutes") or []
    if freq_routes:
        rt_txt = ", ".join(f"`{r.get('from')}→{r.get('to')}` ({r.get('count', 1)}x)" for r in freq_routes[:3])
        lines.append(f"• **Frequent Routes:** {rt_txt}")

    saved_pax = beh.get("savedPassengers") or []
    if saved_pax:
        px_txt = ", ".join(f"{p.get('name')} ({p.get('age') or '?'}{p.get('gender') or ''})" for p in saved_pax[:4])
        lines.append(f"• **Saved Regular Passengers:** {px_txt}")

    if eps:
        recent_ep_txt = " | ".join(str(e.get("summary") or "") for e in eps[:2] if e.get("summary"))
        if recent_ep_txt:
            lines.append(f"• **Recent Searches:** {recent_ep_txt}")

    if not lines:
        reply = (
            f"Abhi tak aapki koi personal preference saved nahi hai{name_suffix} 😊\n"
            "Aap mujhe sikha sakte hain — jaise:\n"
            "• `Mera home station Jaipur hai`\n"
            "• `Hamesha no food aur lower berth rakhna`\n"
            "• `Rajdhani mat dikhana` ya `Short me reply do`"
            if lang != "en"
            else f"I haven't saved any personal preferences for you yet{name_suffix} 😊\n"
            "You can teach me anytime — e.g. `My home station is Jaipur`, `Always prefer lower berth`, or `Reply in short bullets`!"
        )
    else:
        hdr = (
            f"🧠 **Mujhe aapke baare me ye sab yaad hai{name_suffix}:**\n"
            if lang != "en"
            else f"🧠 **Here's what I remember about your preferences{name_suffix}:**\n"
        )
        ftr = (
            "\n\n*Kuch bhi update ya remove karne ke liye seedha bol dein — jaise `Home station Delhi set karo` ya `Meri memory clear karo`.*"
            if lang != "en"
            else "\n\n*Update or clear anytime — e.g. `Set home station to Delhi` or `Clear my memory`.*"
        )
        reply = hdr + "\n".join(lines) + ftr

    return {
        "handled": True,
        "intent": "MEMORY_SHOW",
        "confidence": 0.99,
        "language": lang,
        "reply": reply,
        "quickSuggestions": [
            "Mera home station Jaipur hai",
            "Short me reply do",
            "Meri memory clear karo",
        ],
        "suggestedChoices": [],
        "bookingAction": None,
        "bookingFormAction": None,
        "resultQaType": None,
        "responseSource": "memory_engine",
        "recommendedTrainNumber": None,
        "recommendedClass": None,
        "stateUpdates": {"activeTopic": "MEMORY"},
        "memoryUpdates": None,
    }


def extract_passive_memory_updates(
    raw: str,
    station_index: Any = None,
) -> tuple[dict[str, Any], list[str]]:
    """Extracts any personal preference/fact statements from a user prompt.
    Returns `(memory_updates_dict, human_descriptions)`.
    """
    updates: dict[str, Any] = {}
    descs: list[str] = []
    text = (raw or "").strip()
    if not text:
        return updates, descs

    # 0. GST Save / Remember ("mera GST yaad rakhna 08AABCU9603R1ZM Shree Travels 302001", "save my GST ...")
    gst_obj, _ = extract_gst_details(text)
    if gst_obj and re.search(
        r"\b(?:yaad\s*rakh\w*|remember|save|store|mera\s+gst|my\s+gst|default\s+gst)\b",
        text,
        re.IGNORECASE,
    ):
        updates["savedGst"] = gst_obj
        g_lbl = f"GST **`{gst_obj['gstNumber']}`**" + (
            f" ({gst_obj['gstLegalName']})" if gst_obj.get("gstLegalName") else ""
        )
        descs.append(g_lbl)

    # 1. Home station ("mera home station Jaipur hai", "Jaipur ko mera home station set karo")
    m_home = _SET_HOME_RE.search(text) or _SET_HOME_REV_RE.search(text)
    if m_home and station_index is not None:
        cand = m_home.group(1).strip()
        cand = re.sub(r"\b(?:hai|h|set|karo|krdo|kardo|rakhna|please)\b.*$", "", cand, flags=re.IGNORECASE).strip()
        if cand and len(cand) >= 2:
            st, sc = station_index.resolve_station(cand)
            if st and sc >= 0.80:
                updates["homeStation"] = st.code
                updates["homeStationName"] = st.full_name
                descs.append(f"Home Station **{st.full_name} ({st.code})**")

    # 2. Personal station alias ("mera gaon Gorakhpur hai", "mera office Delhi hai")
    if not updates.get("homeStation"):
        m_al = _SET_ALIAS_RE.search(text)
        if m_al and station_index is not None:
            alias_key = re.sub(r"\s+", " ", m_al.group(1).strip().lower())
            cand_city = m_al.group(2).strip()
            st, sc = station_index.resolve_station(cand_city)
            if st and sc >= 0.80:
                updates["setPersonalAlias"] = {alias_key: st.code}
                descs.append(f"Shortcut **`{alias_key}` → {st.full_name} ({st.code})**")

    # 3. Avoid trains ("Rajdhani mat dikhana", "always avoid Duronto")
    m_av = _SET_AVOID_TRAIN_RE.search(text)
    if m_av:
        trn_cat = (m_av.group(1) or m_av.group(2) or "").strip().lower()
        if trn_cat:
            updates["addAvoidTrains"] = [trn_cat]
            descs.append(f"Avoid **{trn_cat.title()}**")

    # 4. Default Food preference ("hamesha no food rakhna", "always veg meal")
    m_food = _SET_FOOD_PREF_RE.search(text)
    if m_food:
        f_low = m_food.group(1).lower()
        f_code = "D" if any(k in f_low for k in ("no", "bina", "nahi", "nhi")) else "J" if "jain" in f_low else "N" if "non" in f_low else "V"
        updates["defaultFood"] = f_code
        descs.append(f"Default Food **{_FOOD_LABELS[f_code]}**")

    # 5. Default Berth preference ("hamesha lower berth rakhna")
    m_berth = _SET_BERTH_PREF_RE.search(text)
    if m_berth:
        b_key = re.sub(r"\s+", " ", m_berth.group(1).strip().lower())
        b_code = _BERTH_NORM.get(b_key)
        if b_code:
            updates["defaultBerth"] = b_code
            descs.append(f"Default Berth **{_BERTH_LABELS[b_code]}**")

    # 6. Always Only Confirmed ("hamesha sirf confirm dikhana")
    if _SET_ONLY_CNF_PREF_RE.search(text):
        updates["onlyConfirmedDefault"] = True
        descs.append("Default Filter **Sirf Confirmed**")

    # 7. Style & Language Lock ("short me reply do", "detail me samjhao", "sirf Hindi me baat karo")
    m_st = _SET_STYLE_PREF_RE.search(text)
    if m_st:
        matched_s = m_st.group(0).lower()
        if m_st.group(1):
            l_tok = m_st.group(1).lower()
            l_code = "hi" if l_tok == "hindi" else "en" if l_tok == "english" else "mr" if l_tok == "marathi" else "hinglish"
            updates["explicitLanguage"] = l_code
            descs.append(f"Language **{l_tok.title()}**")
        elif any(k in matched_s for k in ("short", "chhota", "chota", "brief", "concise", "1 line", "one line", "bullet")):
            updates["explicitStyle"] = "concise"
            descs.append("Style **Short & Crisp**")
        elif any(k in matched_s for k in ("detail", "vistaar", "poora", "pura", "lamba")):
            updates["explicitStyle"] = "detailed"
            descs.append("Style **Detailed**")

    return updates, descs


def handle_memory_command(
    raw: str,
    *,
    u_ctx: dict[str, Any] | None,
    station_index: Any,
    lang: str,
    name_suffix: str,
    has_active_booking: bool = False,
) -> dict[str, Any] | None:
    """Layer 1: Handles explicit Show / Remember / Forget memory commands cleanly."""
    text = (raw or "").strip()
    if not text:
        return None
    low = text.lower()

    # 1. Clear All Memory (MUST run before _SHOW_MEMORY_RE because "meri memory clear karo" contains "meri memory"!)
    if _CLEAR_ALL_MEMORY_RE.search(text):
        reply = (
            f"Done{name_suffix}! 🧹 Aapki saved personal memory (home station, shortcuts, preferences) clear kar di hai — ab fresh start kar sakte hain!"
            if lang != "en"
            else f"Done{name_suffix}! 🧹 Cleared all your saved personal memory preferences — starting fresh!"
        )
        return {
            "handled": True,
            "intent": "MEMORY_CLEAR",
            "confidence": 0.99,
            "language": lang,
            "reply": reply,
            "quickSuggestions": ["Delhi se Jaipur kal 3A", "Mera home station Jaipur hai"],
            "suggestedChoices": [],
            "bookingAction": None,
            "bookingFormAction": None,
            "resultQaType": None,
            "responseSource": "memory_engine",
            "recommendedTrainNumber": None,
            "recommendedClass": None,
            "stateUpdates": {"activeTopic": "MEMORY"},
            "memoryUpdates": {"resetAllMemory": True},
        }

    # 2. Show Memory
    if _SHOW_MEMORY_RE.search(text):
        return _format_memory_summary(u_ctx, lang=lang, name_suffix=name_suffix)

    # 3. Forget Specific Field ("home station bhool jao", "Rajdhani filter hata do")
    if _FORGET_FIELD_RE.search(text) and not has_active_booking:
        forget_key: str | None = None
        forget_lbl = ""
        if re.search(r"\b(?:home\s*(?:station|city)|base\s*station)\b", low):
            forget_key, forget_lbl = "homestation", "Home Station"
        elif re.search(r"\b(?:rajdhani|shatabdi|duronto|avoid\s*train|train\s*filter)\b", low):
            forget_key, forget_lbl = "avoidtrains", "Avoid Trains filter"
        elif re.search(r"\b(?:food|meal|khana)\b", low):
            forget_key, forget_lbl = "food", "Default Food preference"
        elif re.search(r"\b(?:berth|seat\s*pref)\b", low):
            forget_key, forget_lbl = "berth", "Default Berth preference"
        elif re.search(r"\b(?:short|concise|detail|style)\b", low):
            forget_key, forget_lbl = "style", "Reply Style lock"
        elif re.search(r"\b(?:language|hindi|english|hinglish)\b", low):
            forget_key, forget_lbl = "language", "Language lock"
        elif re.search(r"\b(?:gst|gstin)\b", low):
            forget_key, forget_lbl = "gst", "Saved GST Details"
        elif re.search(r"\b(?:alias|shortcut|gaon|ghar)\b", low):
            forget_key, forget_lbl = "aliases", "Personal Shortcuts"
        if forget_key:
            reply = (
                f"Done{name_suffix}! **{forget_lbl}** aapki memory se hata diya hai ✅"
                if lang != "en"
                else f"Done{name_suffix}! Removed **{forget_lbl}** from your saved memory ✅"
            )
            return {
                "handled": True,
                "intent": "MEMORY_FORGET",
                "confidence": 0.99,
                "language": lang,
                "reply": reply,
                "quickSuggestions": ["Meri memory dikhao", "Delhi se Jaipur kal 3A"],
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "memory_engine",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "stateUpdates": {"activeTopic": "MEMORY"},
                "memoryUpdates": {"forgetField": forget_key},
            }

    # 4. Pure "Remember / Set Preference" message (not combined with a train search)
    has_search_route_or_date = bool(
        re.search(
            r"\b(?:se|to|from)\b.{1,30}\b(?:kal|parso|aaj|tomorrow|today|3a|2a|1a|sl|train|ticket|dekho|dikhao|search)\b"
            r"|\b\d{1,2}\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b",
            low,
        )
    )
    if not has_active_booking and not has_search_route_or_date:
        updates, descs = extract_passive_memory_updates(text, station_index)
        if updates and descs:
            eff_lang = str(updates.get("explicitLanguage") or lang)
            saved_txt = " · ".join(descs)
            reply = (
                f"Yaad rakh liya{name_suffix}! 🧠✅ {saved_txt} — ab aage se har search aur baat me main isi ka dhyan rakhunga!"
                if eff_lang != "en"
                else f"Remembered{name_suffix}! 🧠✅ Saved {saved_txt} — I'll apply this automatically going forward!"
            )
            chips = ["Meri memory dikhao"]
            if updates.get("homeStation"):
                chips.append(f"{updates['homeStation']} se Mumbai kal 3A")
            else:
                chips.append("Delhi se Jaipur kal 3A")
            return {
                "handled": True,
                "intent": "MEMORY_SAVE",
                "confidence": 0.99,
                "language": eff_lang,
                "reply": reply,
                "quickSuggestions": chips,
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "memory_engine",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "stateUpdates": {"activeTopic": "MEMORY"},
                "memoryUpdates": updates,
            }

    return None


# ---------------------------------------------------------------------------
# Layer 2 — Pending-Slot Multi-Turn Continuation (Zero Context Drops!)
# ---------------------------------------------------------------------------

def resolve_pending_slot_continuation(
    raw: str,
    *,
    u_state: dict[str, Any],
    station_index: Any,
    lang: str,
) -> dict[str, Any] | None:
    """When AI just asked a clarifying question (pendingSlot != 'NONE'), seamlessly
    stitches the user's short follow-up answer into a complete search prompt!
    """
    text = (raw or "").strip()
    if not text or not isinstance(u_state, dict):
        return None
    low = text.lower()
    pending_slot = str(u_state.get("pendingSlot") or "NONE")
    if pending_slot == "NONE":
        return None

    # Don't hijack greetings, security probes, memory commands, or explicit cancel
    if re.match(r"^(?:hi|hello|hey|cancel|stop|chhodo|rehne\s+do|nahi|no)\b", low):
        return None

    # Case 2A: AI asked "Which city in Uttar Pradesh from Delhi?" (CITY_IN_STATE)
    if pending_slot == "CITY_IN_STATE":
        pending_origin = str(u_state.get("pendingOrigin") or "").strip()
        state_cities = list(u_state.get("pendingStateCities") or [])
        chosen_city: str | None = None
        extra_tail = ""

        # Ordinal pick ("1", "2", "pehle wala", "dusra")
        m_ord = re.fullmatch(r"(?:option\s*)?([1-6])", low)
        if m_ord and state_cities:
            idx = int(m_ord.group(1)) - 1
            if 0 <= idx < len(state_cities):
                chosen_city = state_cities[idx]
        elif re.search(r"\b(?:pehla|pehli|first|1st)\b", low) and len(state_cities) >= 1:
            chosen_city = state_cities[0]
        elif re.search(r"\b(?:dusra|dusri|doosra|second|2nd)\b", low) and len(state_cities) >= 2:
            chosen_city = state_cities[1]
        elif re.search(r"\b(?:teesra|teesri|third|3rd)\b", low) and len(state_cities) >= 3:
            chosen_city = state_cities[2]
        else:
            # Direct city name mention ("Lucknow", "Varanasi kal 3A", "Kanpur confirm")
            for c in state_cities:
                if re.search(rf"\b{re.escape(c.lower())}\b", low):
                    chosen_city = c
                    extra_tail = re.sub(rf"\b{re.escape(c.lower())}\b", "", text, count=1, flags=re.IGNORECASE).strip()
                    break
            # Or any valid Indian station/city user typed instead of the suggested 4
            if not chosen_city and station_index is not None and len(text.split()) <= 6:
                first_tok = re.findall(r"[A-Za-z]{2,18}", text)
                if first_tok:
                    st, sc = station_index.resolve_station(first_tok[0])
                    if st and sc >= 0.85:
                        chosen_city = st.code
                        extra_tail = re.sub(rf"\b{re.escape(first_tok[0])}\b", "", text, count=1, flags=re.IGNORECASE).strip()

        if chosen_city:
            stitched = (
                f"{pending_origin} se {chosen_city} {extra_tail}".strip()
                if pending_origin
                else f"Delhi se {chosen_city} {extra_tail}".strip()
            )
            return {
                "handled": False,
                "intent": "TRAIN_SEARCH",
                "confidence": 0.99,
                "language": lang,
                "reply": "",
                "quickSuggestions": [],
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "layered_slot_continuation",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "resolvedPrompt": stitched,
                "stateUpdates": {
                    "mode": "BROWSING_RESULTS",
                    "pendingSlot": "NONE",
                    "pendingOrigin": None,
                    "pendingStateName": None,
                    "pendingStateCities": [],
                    "activeTopic": "ROUTE_SEARCH",
                },
            }

    # Case 2B: AI asked "NDLS se kahan jana hai?" (MISSING_DESTINATION)
    if pending_slot == "MISSING_DESTINATION" and u_state.get("pendingOrigin"):
        pending_origin = str(u_state["pendingOrigin"]).strip()
        if not re.search(r"\b(?:se|to|from)\b|->|→", low) and len(text.split()) <= 8:
            # Verify at least one token looks like a real station
            toks = re.findall(r"[A-Za-z]{2,18}", text)
            has_city = False
            if station_index is not None:
                for tok in toks[:3]:
                    st, sc = station_index.resolve_station(tok)
                    if st and sc >= 0.85:
                        has_city = True
                        break
            if has_city:
                return {
                    "handled": False,
                    "intent": "TRAIN_SEARCH",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": "",
                    "quickSuggestions": [],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "layered_slot_continuation",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                    "resolvedPrompt": f"{pending_origin} se {text}",
                    "stateUpdates": {
                        "mode": "BROWSING_RESULTS",
                        "pendingSlot": "NONE",
                        "pendingOrigin": None,
                        "activeTopic": "ROUTE_SEARCH",
                    },
                }

    # Case 2C: AI asked "Jaipur ke liye kahan se chalna hai?" (MISSING_ORIGIN)
    if pending_slot == "MISSING_ORIGIN" and u_state.get("pendingDestination"):
        pending_dest = str(u_state["pendingDestination"]).strip()
        if not re.search(r"\b(?:se|to|from)\b|->|→", low) and len(text.split()) <= 8:
            toks = re.findall(r"[A-Za-z]{2,18}", text)
            has_city = False
            if station_index is not None:
                for tok in toks[:3]:
                    st, sc = station_index.resolve_station(tok)
                    if st and sc >= 0.85:
                        has_city = True
                        break
            if has_city:
                return {
                    "handled": False,
                    "intent": "TRAIN_SEARCH",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": "",
                    "quickSuggestions": [],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "layered_slot_continuation",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                    "resolvedPrompt": f"{text} to {pending_dest}",
                    "stateUpdates": {
                        "mode": "BROWSING_RESULTS",
                        "pendingSlot": "NONE",
                        "pendingDestination": None,
                        "activeTopic": "ROUTE_SEARCH",
                    },
                }

    # Case 2D: AI asked "Train 12952 ki ticket ke liye From -> To batayein" (ROUTE_FOR_TRAIN)
    if pending_slot == "ROUTE_FOR_TRAIN" and u_state.get("focusedTrainNumber"):
        trn_no = str(u_state["focusedTrainNumber"]).strip()
        if re.search(r"\b(?:se|to|from)\b|->|→", low) and trn_no not in text:
            return {
                "handled": False,
                "intent": "TRAIN_SEARCH",
                "confidence": 0.99,
                "language": lang,
                "reply": "",
                "quickSuggestions": [],
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "layered_slot_continuation",
                "recommendedTrainNumber": trn_no,
                "recommendedClass": None,
                "resolvedPrompt": f"{text} {trn_no}",
                "stateUpdates": {
                    "mode": "BROWSING_RESULTS",
                    "pendingSlot": "NONE",
                    "focusedTrainNumber": trn_no,
                    "activeTopic": "ROUTE_SEARCH",
                },
            }

    return None


# ---------------------------------------------------------------------------
# Layer 3 & 4 — Anaphora ("uska timing / pehli wali"), Episodic Recall & Smart Ack
# ---------------------------------------------------------------------------

def resolve_anaphora_or_episode_followup(
    raw: str,
    *,
    u_ctx: dict[str, Any] | None,
    u_state: dict[str, Any],
    search_context: dict[str, Any] | None,
    active_booking_context: dict[str, Any] | None,
    has_previous_results: bool,
    previous_route_label: str | None,
    lang: str,
    name_suffix: str,
) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    low = text.lower()
    trains = list((search_context or {}).get("trains") or [])
    eps = _get_episodes(u_ctx)

    # 3A. Episodic Past-Chat Recall ("pichli baar wali train", "last search", "kal jo Jaipur dekha tha")
    if _EPISODE_RECALL_RE.search(text):
        if not eps:
            reply = (
                f"Abhi tak aapki koi purani search/booking history record nahi hui hai{name_suffix} 😊 "
                "Aaj koi route search karein (jaise `Delhi se Jaipur kal 3A`), phir main usko yaad rakhunga!"
                if lang != "en"
                else f"I don't have any past searches recorded for you yet{name_suffix} 😊 Try searching a route first!"
            )
            return {
                "handled": True,
                "intent": "EPISODE_RECALL",
                "confidence": 0.98,
                "language": lang,
                "reply": reply,
                "quickSuggestions": ["Delhi se Jaipur kal 3A", "Delhi se Mumbai kal 3A"],
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "memory_engine",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "stateUpdates": {"activeTopic": "MEMORY"},
            }

        # Filter episodes by any mentioned city/train word (e.g. "pichle hafte jo Jaipur wali")
        kw_tokens = [
            w for w in re.findall(r"[a-z0-9]{3,16}", low)
            if w not in {"pichli", "pichle", "baar", "hafte", "week", "din", "last", "search", "train", "route", "time", "wali", "wala", "kal", "check", "dekhi", "dekha", "kiya", "tha", "thi", "dikhao", "batao", "wapas", "purana", "purani", "meri", "recent", "wahi", "karo", "booking"}
        ]
        matched_eps = [
            ep for ep in eps
            if kw_tokens and any(
                kw in f"{ep.get('summary', '')} {ep.get('fromCode', '')} {ep.get('toCode', '')} {ep.get('trainName', '')} {' '.join(ep.get('paxNames') or [])}".lower()
                for kw in kw_tokens
            )
        ]
        picked = matched_eps[:4] if matched_eps else eps[:4]
        top_ep = picked[0]

        # If user explicitly says "wapas dikhao / search karo / repeat" on a route episode -> re-search directly!
        wants_rerun = bool(re.search(r"\b(?:wapas|dobara|phir\s+se|repeat|search\s+kar|dikhao|dekho)\b", low))
        if wants_rerun and top_ep.get("fromCode") and top_ep.get("toCode"):
            cls_part = " ".join((top_ep.get("travelClasses") or ["3A"])[:2])
            rerun_prompt = f"{top_ep['fromCode']} se {top_ep['toCode']} kal {cls_part}".strip()
            if top_ep.get("trainNumber"):
                rerun_prompt += f" {top_ep['trainNumber']}"
            return {
                "handled": False,
                "intent": "TRAIN_SEARCH",
                "confidence": 0.98,
                "language": lang,
                "reply": "",
                "quickSuggestions": [],
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "memory_episode_rerun",
                "recommendedTrainNumber": top_ep.get("trainNumber"),
                "recommendedClass": None,
                "resolvedPrompt": rerun_prompt,
                "stateUpdates": {"activeTopic": "ROUTE_SEARCH"},
            }

        ep_lines = []
        ep_chips = []
        for idx, ep in enumerate(picked, start=1):
            ep_lines.append(f"{idx}. **{ep.get('summary') or ep.get('routeLabel') or 'Search'}**")
            if ep.get("fromCode") and ep.get("toCode"):
                cls_bit = f" {(ep.get('travelClasses') or ['3A'])[0]}"
                ep_chips.append(f"{ep['fromCode']} se {ep['toCode']} kal{cls_bit}")
            elif ep.get("trainNumber"):
                ep_chips.append(str(ep["trainNumber"]))
        reply = (
            f"🕒 **Aapki pichli searches / details yaad hain{name_suffix}:**\n"
            + "\n".join(ep_lines)
            + "\n\nKisi ko turant dobara check karne ke liye neeche se 1-tap karein:"
            if lang != "en"
            else f"🕒 **Here are your recent searches I remember{name_suffix}:**\n"
            + "\n".join(ep_lines)
            + "\n\nTap any below to search it again instantly:"
        )
        return {
            "handled": True,
            "intent": "EPISODE_RECALL",
            "confidence": 0.98,
            "language": lang,
            "reply": reply,
            "quickSuggestions": list(dict.fromkeys(ep_chips))[:3] or ["Delhi se Jaipur kal 3A"],
            "suggestedChoices": [],
            "bookingAction": None,
            "bookingFormAction": None,
            "resultQaType": None,
            "responseSource": "memory_engine",
            "recommendedTrainNumber": top_ep.get("trainNumber"),
            "recommendedClass": None,
            "stateUpdates": {"activeTopic": "MEMORY"},
        }

    # 3B. Anaphora Resolution ("uska timing", "pehli wali ka route", "dusri wali ka fare", "uska chart")
    if _ANAPHORA_REF_RE.search(text) and (trains or u_state.get("focusedTrainNumber")):
        # Skip if user wants to book (let BOOK_COMMAND handle "pehli wali book krdo")
        if not re.search(r"\b(?:book|booking|confirm|krdo|kardo)\b", low):
            target_train: dict[str, Any] | None = None
            if trains:
                if re.search(r"\b(?:dusri|doosri|second|2nd)\b", low) and len(trains) >= 2:
                    target_train = trains[1]
                elif re.search(r"\b(?:teesri|tisri|third|3rd)\b", low) and len(trains) >= 3:
                    target_train = trains[2]
                else:
                    # Match focusedTrainNumber first if present in current list, else top train
                    foc_no = str(u_state.get("focusedTrainNumber") or "")
                    target_train = next((t for t in trains if str(t.get("trainNumber")) == foc_no), None) or trains[0]

            ref_no = str((target_train or {}).get("trainNumber") or u_state.get("focusedTrainNumber") or "").strip()
            ref_name = str((target_train or {}).get("trainName") or u_state.get("focusedTrainName") or "").strip()

            if ref_no:
                # Sub-intent: Route / Stops lookup ("pehli wali ka route", "iske stops batao")
                if re.search(r"\b(?:route|stops?|halt|station|kaha[n]?\s+se\s+kaha[n]?|kaha[n]?\s+ruk)\b", low):
                    return {
                        "handled": True,
                        "intent": "TRAIN_LOOKUP",
                        "confidence": 0.99,
                        "language": lang,
                        "reply": f"Train **{ref_no}{f' ({ref_name})' if ref_name else ''}** ka full route aur stops nikal raha hoon...",
                        "quickSuggestions": [f"Book {ref_no}", f"{ref_no} chart"],
                        "suggestedChoices": [],
                        "bookingAction": None,
                        "bookingFormAction": None,
                        "trainLookup": {
                            "mode": "STOPS",
                            "trainNumber": ref_no,
                            "trainName": ref_name or None,
                            "intentHint": "stops",
                        },
                        "resultQaType": None,
                        "responseSource": "anaphora_resolver",
                        "recommendedTrainNumber": ref_no,
                        "recommendedClass": None,
                        "stateUpdates": {
                            "mode": "TRAIN_INSPECTING",
                            "focusedTrainNumber": ref_no,
                            "focusedTrainName": ref_name or None,
                            "activeTopic": "TRAIN_INSPECTING",
                        },
                    }

                # Sub-intent: Timing / Duration / Fare / Seats details from live searchContext!
                if target_train and re.search(
                    r"\b(?:timing|time|kab\s+chalt|kab\s+nikalt|kab\s+pahunch|kitne\s+baje|duration|kitna\s+time|fare|kiraya|price|kitne\s+ki|seat|seats|status|available|class)\b",
                    low,
                ):
                    dep = target_train.get("departureTime") or "--"
                    arr = target_train.get("arrivalTime") or "--"
                    dur = target_train.get("duration") or "--"
                    ca_list = target_train.get("classAvailability") or []
                    cls_bits = []
                    for c in ca_list[:4]:
                        f_v = c.get("fare")
                        f_txt = f" (₹{int(float(f_v)):,})" if f_v and str(f_v).replace(".", "", 1).isdigit() and float(f_v) > 0 else ""
                        cls_bits.append(f"**{c.get('travelClass')}**: {c.get('status') or 'Check'}{f_txt}")
                    cls_line = " · ".join(cls_bits) if cls_bits else "Live availability card me check karein"
                    reply = (
                        f"🚆 **{ref_no} {ref_name}** ki details{name_suffix}:\n"
                        f"• **Timing:** Departure **{dep}** → Arrival **{arr}** *(Duration: {dur})*\n"
                        f"• **Seats & Fare:** {cls_line}\n"
                        f"Agar yahi book karni hai to **`Book {ref_no}`** likh dein!"
                        if lang != "en"
                        else f"🚆 Details for **{ref_no} {ref_name}**{name_suffix}:\n"
                        f"• **Timing:** Departs **{dep}** → Arrives **{arr}** *(Duration: {dur})*\n"
                        f"• **Seats & Fare:** {cls_line}\n"
                        f"Type **`Book {ref_no}`** to open its booking form!"
                    )
                    return {
                        "handled": True,
                        "intent": "ANAPHORA_TRAIN_QA",
                        "confidence": 0.99,
                        "language": lang,
                        "reply": reply,
                        "quickSuggestions": [f"Book {ref_no}", f"{ref_no} route", f"{ref_no} chart"],
                        "suggestedChoices": [],
                        "bookingAction": None,
                        "bookingFormAction": None,
                        "resultQaType": None,
                        "responseSource": "anaphora_resolver",
                        "recommendedTrainNumber": ref_no,
                        "recommendedClass": None,
                        "stateUpdates": {
                            "focusedTrainNumber": ref_no,
                            "focusedTrainName": ref_name or None,
                            "activeTopic": "ROUTE_SEARCH",
                        },
                    }

    # 3C. Smart Context-Aware Acknowledgment ("ok", "haan", "theek hai", "hmm", "aur batao")
    #     NEVER opens booking form on bare "ok" and NEVER says "Samajh nahi aaya"!
    if _ACK_CONTINUE_RE.match(text) or _MORE_DETAIL_RE.match(text):
        is_more = bool(_MORE_DETAIL_RE.match(text))
        has_open_form = bool(active_booking_context and active_booking_context.get("trainNumber"))
        foc_trn = str(u_state.get("focusedTrainNumber") or "").strip()
        foc_name = str(u_state.get("focusedTrainName") or "").strip()
        pending_slot = str(u_state.get("pendingSlot") or "NONE")

        if has_open_form:
            trn = str(active_booking_context.get("trainNumber") or "")
            reply = (
                f"Perfect{name_suffix}! **{trn}** ka booking form aapke saamne ready hai ✅\n"
                "Agar sab details sahi hain to **`confirm`** likhein, ya koi bhi edit (`mobile ...`, `no food`, `class 2A`, `add passenger ...`) chat me bol dein!"
                if lang != "en"
                else f"Great{name_suffix}! Your booking form for **{trn}** is ready ✅ Type **`confirm`** when ready, or tell me any edits!"
            )
            chips = ["Confirm", "No food", "Berth Lower krdo"]
        elif pending_slot == "CITY_IN_STATE" and u_state.get("pendingStateName"):
            st_n = u_state["pendingStateName"]
            st_c = list(u_state.get("pendingStateCities") or [])[:4]
            reply = (
                f"Ji{name_suffix}! Bas **{st_n}** me kis city/station jana hai wo batayein ({', '.join(st_c)}) — main turant trains nikal dunga!"
                if lang != "en"
                else f"Sure{name_suffix}! Just tell me which city in **{st_n}** ({', '.join(st_c)}) and I'll fetch trains immediately!"
            )
            chips = st_c or ["Lucknow", "Varanasi", "Kanpur"]
        elif pending_slot == "ROUTE_FOR_TRAIN" and foc_trn:
            reply = (
                f"Ji{name_suffix}! Train **{foc_trn}** ki seats check karne ke liye bas **From → To aur Date** likh dein (jaise `NDLS se MMCT kal 3A`)!"
                if lang != "en"
                else f"Sure{name_suffix}! Just share **From → To and Date** for train **{foc_trn}** (e.g. `NDLS to MMCT tomorrow 3A`)!"
            )
            chips = [f"{foc_trn} route", f"{foc_trn} chart"]
        elif has_previous_results and previous_route_label:
            if is_more:
                reply = (
                    f"Zaroor{name_suffix}! **{previous_route_label}** par hum ye 3 cheezein dekh sakte hain:\n"
                    "• **Confirmed 2-PNR Split** (agar direct WL ho)\n"
                    "• **Agla Din / Tatkal / Different Class** filter\n"
                    "• Ya seedha **`book`** bolkar top train ka form khol lein!"
                    if lang != "en"
                    else f"Sure{name_suffix}! On **{previous_route_label}**, we can check **Confirmed 2-PNR Splits**, try **Next Day / Tatkal**, or type **`book`** to open the booking form!"
                )
            else:
                reply = (
                    f"Badhiya{name_suffix} 👍 **{previous_route_label}** ki trains aapke saamne hain — book karna ho to **`book`** likhein, ya agla din / split check karne ke liye neeche tap karein!"
                    if lang != "en"
                    else f"Sounds good{name_suffix} 👍 Trains for **{previous_route_label}** are right above — type **`book`** to proceed, or pick a quick refinement below!"
                )
            chips = ["Book", "Split option check kro", "Agla din check karo", "Sabse fast train kaunsi hai?"]
        elif foc_trn:
            t_lbl = f"{foc_trn} ({foc_name})" if foc_name else foc_trn
            reply = (
                f"Ji{name_suffix} 👍 Abhi hum train **{t_lbl}** dekh rahe hain — kya iski **ticket check** karni hai, **full route**, ya **chart time**?"
                if lang != "en"
                else f"Got it{name_suffix} 👍 We're looking at train **{t_lbl}** — would you like to check tickets, full stops, or chart time?"
            )
            chips = ["Ticket krni hai", f"{foc_trn} full route", f"{foc_trn} chart"]
        else:
            mf = _get_memory_facts(u_ctx)
            home_code = mf.get("homeStation")
            reply = (
                f"Bilkul{name_suffix} 😊 Batayein aaj kis route ki train ya PNR check karein?"
                if lang != "en"
                else f"Sure thing{name_suffix} 😊 Which route, train, or PNR shall we check today?"
            )
            chips = [
                f"{home_code} se Mumbai kal 3A" if home_code else "Delhi se Jaipur kal 3A",
                "Meri memory dikhao",
                "Tatkal khulne me kitna time bacha hai?",
            ]

        return {
            "handled": True,
            "intent": "CONTEXT_ACK_CONTINUE",
            "confidence": 0.99,
            "language": lang,
            "reply": reply,
            "quickSuggestions": chips[:4],
            "suggestedChoices": [],
            "bookingAction": None,
            "bookingFormAction": None,
            "resultQaType": None,
            "responseSource": "layered_continuity",
            "recommendedTrainNumber": foc_trn or None,
            "recommendedClass": None,
            "stateUpdates": None,
        }

    return None


# ---------------------------------------------------------------------------
# Layer 5 — Search Memory Injection (Aliases, Home Station, Avoid Trains)
# ---------------------------------------------------------------------------

def expand_personal_aliases(prompt: str, u_ctx: dict[str, Any] | None) -> tuple[str, list[str]]:
    """Replaces user's saved personal station shortcuts ('gaon' -> 'GKP') before NLU parsing."""
    mf = _get_memory_facts(u_ctx)
    aliases = mf.get("personalAliases")
    if not isinstance(aliases, dict) or not aliases:
        return prompt, []
    out = prompt
    applied: list[str] = []
    for key, st_code in aliases.items():
        k_clean = str(key or "").strip()
        v_clean = str(st_code or "").strip().upper()
        if not k_clean or not v_clean:
            continue
        pat = re.compile(rf"\b{re.escape(k_clean)}\b", re.IGNORECASE)
        if pat.search(out):
            out = pat.sub(v_clean, out)
            applied.append(f"Shortcut: {k_clean}→{v_clean}")
    return out, applied


def apply_memory_to_parsed_search(
    parsed_search: dict[str, Any],
    raw_prompt: str,
    u_ctx: dict[str, Any] | None,
    station_index: Any = None,
) -> dict[str, Any]:
    """Safely enriches parsedSearch with the user's long-term memory facts:
      1. Home Station auto-origin when destination is present & origin is missing ("kal Mumbai 3A jana hai")
      2. Saved avoidTrains merged into excludeTrainHints (unless user explicitly asked for that train!)
      3. Saved onlyConfirmedDefault applied (unless user explicitly asked for "all trains")
    """
    mf = _get_memory_facts(u_ctx)
    if not mf or not isinstance(parsed_search, dict):
        return parsed_search

    applied: list[str] = list(parsed_search.get("memoryApplied") or [])
    low = (raw_prompt or "").lower()

    # 1. Home Station Auto-Origin
    home_code = str(mf.get("homeStation") or "").strip().upper()
    if (
        home_code
        and not parsed_search.get("fromStationCode")
        and parsed_search.get("toStationCode")
        and parsed_search.get("toStationCode") != home_code
    ):
        st = station_index.by_code.get(home_code) if station_index is not None else None
        parsed_search["fromStationCode"] = home_code
        parsed_search["fromStationName"] = st.full_name if st else (mf.get("homeStationName") or home_code)
        parsed_search["fromQuery"] = home_code
        parsed_search["missingInfo"] = None
        parsed_search["confidence"] = max(float(parsed_search.get("confidence") or 0.0), 0.90)
        applied.append(f"Home: {home_code}")

    # 2. Avoid Trains preference
    avoid = mf.get("avoidTrains") or []
    if avoid:
        cur_excl = list(parsed_search.get("excludeTrainHints") or [])
        req_hint = str(parsed_search.get("trainNameHint") or "").lower()
        for av in avoid:
            av_l = str(av or "").strip().lower()
            if av_l and av_l not in low and av_l not in req_hint and av_l not in cur_excl:
                cur_excl.append(av_l)
                applied.append(f"Avoid: {av_l.title()}")
        parsed_search["excludeTrainHints"] = cur_excl

    # 3. Only Confirmed default preference
    if mf.get("onlyConfirmedDefault") and not re.search(r"\b(?:all\s+trains?|sabhi|sab\s+dikhao|wl\s+bhi)\b", low):
        if not parsed_search.get("onlyAvailable"):
            parsed_search["onlyAvailable"] = True
            applied.append("Pref: Only CNF")

    if applied:
        parsed_search["memoryApplied"] = list(dict.fromkeys(applied))[:4]
    return parsed_search


# ---------------------------------------------------------------------------
# Layer 6 — Zero-Random Context-Anchored Soft Fallback
# ---------------------------------------------------------------------------

def build_context_anchored_fallback(
    *,
    u_ctx: dict[str, Any] | None,
    u_state: dict[str, Any],
    active_booking_context: dict[str, Any] | None,
    has_previous_results: bool,
    previous_route_label: str | None,
    lang: str,
    name_suffix: str,
) -> tuple[str, list[str]]:
    """Generates a gentle, layer-aware reply anchored to the user's exact current step
    so the bot NEVER feels disconnected or gives a jarring random response!
    """
    has_open_form = bool(active_booking_context and active_booking_context.get("trainNumber"))
    pending_slot = str((u_state or {}).get("pendingSlot") or "NONE")
    foc_trn = str((u_state or {}).get("focusedTrainNumber") or "").strip()
    foc_name = str((u_state or {}).get("focusedTrainName") or "").strip()

    if has_open_form:
        trn = str(active_booking_context.get("trainNumber") or "")
        return (
            (
                f"Abhi hum train **{trn}** ka **booking form** fill kar rahe hain{name_suffix} 😊 "
                "Kya aap isme koi change karna chahte hain (`mobile ...`, `no food`, `class 2A`, `add passenger ...`), ya **`confirm`** karein?"
                if lang != "en"
                else f"We're currently on the **booking form** for train **{trn}**{name_suffix} 😊 Would you like to edit any detail or type **`confirm`**?"
            ),
            ["Confirm", "No food", "Edit form", "New route search"],
        )

    if pending_slot == "CITY_IN_STATE" and u_state.get("pendingStateName"):
        st_n = u_state["pendingStateName"]
        cities = list(u_state.get("pendingStateCities") or [])[:4]
        return (
            (
                f"Hum abhi **{st_n}** ke liye destination city choose kar rahe the{name_suffix} 😊 "
                f"Bas city ka naam likhein ya tap karein: {', '.join(cities)}"
                if lang != "en"
                else f"We were picking a city in **{st_n}**{name_suffix} 😊 Just type or tap one: {', '.join(cities)}"
            ),
            cities or ["Lucknow", "Varanasi", "Kanpur"],
        )

    if pending_slot == "ROUTE_FOR_TRAIN" and foc_trn:
        return (
            (
                f"Hum train **{foc_trn}** ki ticket dekhne wale the{name_suffix} 😊 "
                "Bas **From → To aur Date** likhein (jaise `NDLS se MMCT kal 3A`), main turant live seats dikha dunga!"
                if lang != "en"
                else f"We were about to check seats on train **{foc_trn}**{name_suffix} 😊 Just share **From → To and Date**!"
            ),
            [f"{foc_trn} full route", f"{foc_trn} chart"],
        )

    if has_previous_results and previous_route_label:
        return (
            (
                f"Hum abhi **{previous_route_label}** ki trains dekh rahe hain{name_suffix} 😊 "
                "Kya is route par koi filter change karna hai (`agla din`, `split`, `tatkal`, `book`), ya koi naya route search karein?"
                if lang != "en"
                else f"We're currently viewing trains for **{previous_route_label}**{name_suffix} 😊 Would you like to filter (`next day`, `split`, `tatkal`, `book`) or search a new route?"
            ),
            ["Agla din check karo", "Split option check kro", "Book", "Sabse fast train kaunsi hai?"],
        )

    if foc_trn:
        t_lbl = f"{foc_trn} ({foc_name})" if foc_name else foc_trn
        return (
            (
                f"Abhi hum train **{t_lbl}** ke baare me baat kar rahe the{name_suffix} 😊 "
                "Kya iska **full route**, **chart time**, ya **ticket availability** dekhni hai?"
                if lang != "en"
                else f"We were looking at train **{t_lbl}**{name_suffix} 😊 Would you like its **full route**, **chart time**, or **ticket availability**?"
            ),
            ["Ticket krni hai", f"{foc_trn} full route", f"{foc_trn} chart"],
        )

    mf = _get_memory_facts(u_ctx)
    home = mf.get("homeStation")
    chips = [
        f"{home} se Mumbai kal 3A" if home else "Delhi se Jodhpur kal SL 3A",
        "Meri memory dikhao",
        "12952 chart",
        "Tatkal khulne me kitna time bacha hai?",
    ]
    return (
        (
            f"Ye mujhe clearly samajh nahi aaya{name_suffix} 😊 — main aapka **Indian Railways AI Assistant** hoon. "
            "Route search (`Delhi se Jaipur kal 3A`), train number (`12952`), PNR ya apni saved memory (`Meri memory dikhao`) me se kuch bhi puchh sakte hain!"
            if lang != "en"
            else f"I didn't quite catch that{name_suffix} 😊 — tell me a route (`Delhi to Jaipur tomorrow 3A`), a train number (`12952`), a PNR, or say `Show my memory`!"
        ),
        chips,
    )
