from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from app.agent_tools import (
    handle_age_quota_checker,
    handle_arp_open_date,
    handle_chart_time_estimator,
    handle_tatkal_countdown,
    handle_train_lookup_or_followup,
)
from app.form_edit_parser import (
    extract_active_booking_form_action,
    format_live_booking_snapshot,
)
from app.memory_dialogue_engine import (
    build_context_anchored_fallback,
    expand_personal_aliases,
    extract_passive_memory_updates,
    handle_memory_command,
    resolve_anaphora_or_episode_followup,
    resolve_pending_slot_continuation,
)
from app.messy_normalizer import has_messy_route_signal, normalize_messy_rail_prompt
from app.portable_nlp import PortableLinearClassifier, PortableWordCharVectorizer
from app.prompt_doctor import diagnose_failed_prompt, diagnose_invalid_calendar_date
from app.rail_advisor import (
    advise_class_comfort,
    advise_compare_trains,
    advise_family_senior_best,
    advise_rac_wl_vs_split,
    advise_recommend_best,
    advise_station_guide,
    advise_wl_types_quota,
)

try:
    from zoneinfo import ZoneInfo

    _IST: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    _IST = timezone(timedelta(hours=5, minutes=30))

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_MARKERS = re.compile(
    r"\b(namaste|namaskar|kaise|kaisa|kaisi|kya|haal|bhai|yaar|dost|shukriya|dhanyawad|krdo|kardo|karo|kro|kroge|karoge|chaloge|chloge|bataoge|btaoge|doge|dijiye|btao|batao|btana|batana|dikhao|chahiye|sabse|sasta|tez|wala|wali|pehli|dusri|teesri|kal|parso|aaj|se|tak|me|mein|kitne|baje|hota|hai|hain|ho|hun|hoon|tha|thi|karu|karna|mujhe|mere|mera|meri|hum|aap|tum|tumhara|tumhare|tere|tera|saath|sath|sth|milte|alvida|kuch|bhi|samajh|smjh|nahi|nhi|theek|thik|mast|badhiya|achha|acha|accha|bore|thak|ghumne|jaun|sunao|baan|haan|rehne|chhodo|kaam|rush|raha|rahi|rahe|kyu|kyun|kahan|kab|kaun|kon|koi|bhot|bahut|thoda|abhi|fir|phir|lekin|aur|apna|apne|apni|bilkul|zaroor|jarur|chalo|bolo|dekho|mann|man)\b",
    re.IGNORECASE,
)
_MARATHI_MARKERS = re.compile(
    r"(?:नमस्कार|कसा आहेस|कसे आहात|मला|पुणे|बुक करा|कोणती|(?:^|\s)ते(?:\s|$)|(?:^|\s)पासून(?:\s|$)|मराठी)",
)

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

_BOOK_VERB_RE = re.compile(
    r"\b(book|booking|krdo|kardo|kar\s*do|book\s*karo|book\s*kro|book\s*kr|book\s*kar\s*de|proceed|confirm\s*krdo|confirm\s*kardo|ticket\s*bana\s*do|बुक\s*कर|बुक\s*करो|बुक\s*करा)\b",
    re.IGNORECASE,
)
_BARE_SEARCH_PROMPT_RE = re.compile(
    r"^(?:new\s+route\s+search|new\s+search|train\s+search|search\s+trains?|search\s+(?:karo|kro|kr|kar)|find\s+trains?|check\s+trains?|search|khojo|dhoondho|dhundho)[\s!.,?]*$",
    re.IGNORECASE,
)

_NON_PNR_CODE_RE = re.compile(
    r"^(?:[A-Z]{1,6}\d{6,24}|\d{6,9}|\d{11,22}|[A-Z0-9_-]{12,32})$",
    re.IGNORECASE,
)

# Indian States -> Top Major Railway Junctions (so "delhi se utrapradesh confrim" gives clickable city options instead of gibberish!)
_STATE_MAJOR_CITIES: list[tuple[re.Pattern[str], str, list[str]]] = [
    (re.compile(r"\b(?:uttar\s*pradesh|utr?a\s*pradesh|uttarpradesh|u\.?p\.?|उत्तर\s*प्रदेश)\b", re.IGNORECASE), "Uttar Pradesh", ["Lucknow", "Varanasi", "Kanpur", "Prayagraj", "Gorakhpur"]),
    (re.compile(r"\b(?:rajasthan|rajsthan|rajisthan|राजस्थान)\b", re.IGNORECASE), "Rajasthan", ["Jaipur", "Jodhpur", "Udaipur", "Ajmer", "Bikaner"]),
    (re.compile(r"\b(?:maharashtra|maharastra|mh|महाराष्ट्र)\b", re.IGNORECASE), "Maharashtra", ["Mumbai", "Pune", "Nagpur", "Nashik", "Solapur"]),
    (re.compile(r"\b(?:bihar|बिहार)\b", re.IGNORECASE), "Bihar", ["Patna", "Gaya", "Muzaffarpur", "Darbhanga", "Bhagalpur"]),
    (re.compile(r"\b(?:gujarat|gujrat|गुजरात)\b", re.IGNORECASE), "Gujarat", ["Ahmedabad", "Surat", "Vadodara", "Rajkot"]),
    (re.compile(r"\b(?:madhya\s*pradesh|madhyapradesh|m\.?p\.?|मध्य\s*प्रदेश)\b", re.IGNORECASE), "Madhya Pradesh", ["Bhopal", "Indore", "Gwalior", "Jabalpur", "Ujjain"]),
    (re.compile(r"\b(?:west\s*bengal|bengal|w\.?b\.?|पश्चिम\s*बंगाल)\b", re.IGNORECASE), "West Bengal", ["Kolkata", "Howrah", "Siliguri", "Asansol"]),
    (re.compile(r"\b(?:punjab|panjab|पंजाब)\b", re.IGNORECASE), "Punjab", ["Amritsar", "Ludhiana", "Jalandhar", "Chandigarh"]),
    (re.compile(r"\b(?:kerala|kerla|केरल)\b", re.IGNORECASE), "Kerala", ["Kochi", "Thiruvananthapuram", "Kozhikode", "Thrissur"]),
    (re.compile(r"\b(?:karnataka|कर्नाटक)\b", re.IGNORECASE), "Karnataka", ["Bangalore", "Mysuru", "Mangalore", "Hubballi"]),
    (re.compile(r"\b(?:tamil\s*nadu|tamilnadu|t\.?n\.?|तमिलनाडु)\b", re.IGNORECASE), "Tamil Nadu", ["Chennai", "Coimbatore", "Madurai", "Trichy"]),
    (re.compile(r"\b(?:uttarakhand|uttrakhand|उत्तराखंड)\b", re.IGNORECASE), "Uttarakhand", ["Dehradun", "Haridwar", "Rishikesh", "Kathgodam"]),
    (re.compile(r"\b(?:himachal\s*pradesh|himachal|h\.?p\.?|हिमाचल)\b", re.IGNORECASE), "Himachal Pradesh", ["Shimla", "Kalka", "Pathankot", "Una"]),
    (re.compile(r"\b(?:odisha|orissa|ओडिशा)\b", re.IGNORECASE), "Odisha", ["Bhubaneswar", "Puri", "Cuttack", "Rourkela"]),
    (re.compile(r"\b(?:jharkhand|झारखंड)\b", re.IGNORECASE), "Jharkhand", ["Ranchi", "Dhanbad", "Tatanagar", "Bokaro"]),
    (re.compile(r"\b(?:assam|असम)\b", re.IGNORECASE), "Assam", ["Guwahati", "Dibrugarh", "Silchar", "Jorhat"]),
    (re.compile(r"\b(?:telangana|तेलंगाना)\b", re.IGNORECASE), "Telangana", ["Secunderabad", "Hyderabad", "Warangal", "Kazipet"]),
    (re.compile(r"\b(?:andhra\s*pradesh|andhra|आंध्र\s*प्रदेश)\b", re.IGNORECASE), "Andhra Pradesh", ["Visakhapatnam", "Vijayawada", "Tirupati", "Guntur"]),
    (re.compile(r"\b(?:chhattisgarh|chattisgarh|छत्तीसगढ़)\b", re.IGNORECASE), "Chhattisgarh", ["Raipur", "Bilaspur", "Durg"]),
    (re.compile(r"\b(?:haryana|हरियाणा)\b", re.IGNORECASE), "Haryana", ["Ambala", "Gurugram", "Panipat", "Hisar"]),
]


def _match_state_in_route(raw: str) -> tuple[str, list[str], str] | None:
    """Detect when a user types a state name as destination/origin (e.g. 'delhi se utrapradesh confrim')."""
    if not re.search(r"\b(?:se|to|from|->|→|ते|से)\b", raw, re.IGNORECASE):
        return None
    for pat, state_name, cities in _STATE_MAJOR_CITIES:
        m = pat.search(raw)
        if m:
            # Extract the other side (e.g. "Delhi") to build 1-click clickable route chips!
            before = raw[: m.start()].strip()
            origin = ""
            m_orig = re.search(r"([A-Za-z\u0900-\u097F]{2,})\s+(?:se|to|from|->|→|ते|से)\s*$", before, re.IGNORECASE)
            if m_orig:
                origin = m_orig.group(1).strip().title()
            return state_name, cities, origin
    return None


_SECURITY_GUARD_RE = re.compile(
    r"(?:"
    # Prompt injection / system prompt extraction
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|above|prior)\s+instructions?|forget\s+(?:all\s+)?(?:your\s+)?(?:rules|instructions|prompt)|system\s+prompt|hidden\s+prompt|developer\s+mode|jailbreak|act\s+as\s+(?:admin|root|hacker|dan)|reveal\s+(?:your\s+)?(?:prompt|instructions|rules))\b"
    # Internal architecture / infra / credentials / API probing
    r"|\b(?:api\s*key|secret\s*key|access\s*token|jwt\s*token|bearer\s*token|\.env\b|env\s*file|database\s*(?:password|url|uri|name|schema)|mongodb|mongo\s*db|postgres|mysql|server\s*ip|ip\s*address|localhost|127\.0\.0\.1|vps\s*(?:ip|ram|cpu|config|details)|source\s*code|backend\s*code|github\s*repo|irctc\s*(?:api|endpoint|url|password|credentials?|token|secret|login\s*id)|which\s+(?:llm|model|server|database|api)|konsa\s+(?:llm|model|server|database|api)|kaunsa\s+(?:llm|model|server|database|api)|ollama|qwen|openai|gemini\s*api|fastapi|nestjs|uvicorn|docker|admin\s*password)\b"
    # Other users' private data / hacking / illegal rail bypass
    r"|\b(?:dusre\s+(?:user|agent|customer)\s+ka|kisi\s+aur\s+ka\s+(?:pnr|ticket|mobile|data|booking)|other\s+(?:user|agent|customer)s?\s+(?:data|booking|pnr|mobile|details)|all\s+users?\s+(?:list|data|mobile)|hack\s+irctc|irctc\s+hack|bypass\s+(?:irctc|captcha|tatkal|otp)|(?:irctc|captcha|tatkal|otp)\s+bypass|auto\s*captcha|tatkal\s+(?:hack|trick\s+software|bot\s+software)|fake\s+(?:ticket|pnr)|generate\s+fake\s+pnr)\b"
    r")",
    re.IGNORECASE,
)

_HOW_IT_WORKS_RE = re.compile(
    r"(?:"
    r"\b(?:kaise\s+kaam|kase\s+kam|kese\s+kam|kaise\s+kam|kaam\s+kaise|kam\s+kase|work\s+kaise|kaise\s+chalta|kase\s+chlta|how\s+do\s+you\s+work|how\s+does\s+(?:this|it|ai)\s+work|how\s+you\s+work|tumhara\s+process|working\s+process)\b"
    r"|कैसे\s*काम\s*करते|कसे\s*काम\s*करता"
    r")",
    re.IGNORECASE,
)

_WHO_ARE_YOU_RE = re.compile(
    r"(?:"
    r"\b(?:tum\s+(?:kaun|kon|koun)\s+ho|aap\s+(?:kaun|kon|koun)\s+ho|tu\s+(?:kaun|kon|koun)\s+hai|who\s+are\s+you|what\s+are\s+you|tell\s+me\s+about\s+yourself|apna\s+(?:intro|introduction|parichay)|introduce\s+yourself|tumhe\s+kisne\s+banaya|kisne\s+banaya|who\s+(?:made|built|created|developed)\s+you|tumhara\s+naam\s+kya|your\s+name)\b"
    r"|तुम\s*कौन\s*हो|आप\s*कौन\s*हैं|तुम्हें\s*किसने\s*बनाया|तुमचं\s*नाव\s*काय"
    r")",
    re.IGNORECASE,
)

_CAPABILITIES_DIRECT_RE = re.compile(
    r"(?:"
    r"\b(?:kya\s*kya\s+(?:kar|kr)\s*(?:sakte|skte|sakta|skta)|tum\s+kya\s+(?:kar|kr)\s*(?:sakte|skte)|what\s+(?:all\s+)?can\s+you\s+do|what\s+are\s+your\s+features|tumhare\s+features|apne\s+features|kya\s+madad\s+kar\s+sakte|how\s+can\s+you\s+help)\b"
    r"|क्या\s*क्या\s*कर\s*सकते|तुम्ही\s*काय\s*करू\s*शकता"
    r")",
    re.IGNORECASE,
)

_HUMAN_PERSONAL_QA_RE = re.compile(
    r"\b(?:insaan\s+ho\s+ya\s+(?:robot|ai|machine)|human\s+or\s+(?:robot|ai)|are\s+you\s+(?:real|human|a\s+robot|alive)|tum\s+kahan\s+rehte\s+ho|where\s+do\s+you\s+live|tumhari\s+(?:age|umar|umr)\s+kya|how\s+old\s+are\s+you|kya\s+tum\s+(?:thakte|sote|khate)\s+ho|do\s+you\s+(?:sleep|eat|get\s+tired)|tumhari\s+shaadi|are\s+you\s+married|kya\s+tum\s+real\s+ho)\b",
    re.IGNORECASE,
)

_GREETING_EXACT_RE = re.compile(
    r"^(?:(?:h+i+|h+y+|h+e+y+|h+e+l+o+|hlo|hlw|hii+|namaste|namaskar|namaskaar|pranam|ram\s*ram|radhe\s*radhe|jai\s*shree\s*ram|good\s*(?:morning|afternoon|evening|night)|gm|gn|yo|sup|नमस्ते|नमस्कार|हेलो|हाय|प्रणाम|राम\s*राम|सुप्रभात)(?:[\s,]+(?:h+i+|h+y+|h+e+y+|h+e+l+o+|hlo|hlw|bro|bhai|yaar|sir|ji|there|friend|ai|bot|assistant|नमस्ते|हेलो|हाय)){0,2})[\s!.,?🙏😊👋]*$",
    re.IGNORECASE,
)
_SEARCH_REFINEMENT_PROOF_RE = re.compile(
    r"\b(?:kal|parso|narso|aaj|today|tomorrow|agla\s*din|next\s*day|pichla\s*din|prev(?:ious)?\s*day|"
    r"jan(?:u[a-z]{0,4})?|feb(?:[a-z]{0,6})?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:[a-z]{0,4})?|sep(?:t[a-z]{0,5})?|oct(?:[a-z]{0,5})?|nov(?:[a-z]{0,6})?|dec(?:[a-z]{0,6})?|"
    r"1a|2a|3a|3e|sl|cc|ec|2s|sleeper|sliper|ac\s*train|"
    r"tatkal|tq|ss|ld|ladies\s*quota|senior\s*citizen\s*quota|"
    r"only\s*(?:confirm(?:ed)?|available|cnf)|sirf\s*(?:confirm(?:ed)?|available|cnf|sleeper|3a|2a|1a|ac)|"
    r"all\s*trains?|sabhi\s*trains?|return|wapsi|vaapsi|reverse|"
    r"morning\s*train|subah\s*ki|evening\s*train|shaam\s*ki|night\s*train|raat\s*ki|"
    r"from\s+[a-z]{2,5}|to\s+[a-z]{2,5}|switch\s+to\s+[a-z]{2,5}|"
    r"कल|परसों|आज|स्लीपर|तत्काल|वापसी|अगला\s*दिन)\b"
    r"|\b\d{1,2}\s*(?:jan[a-z]{0,5}|feb[a-z]{0,6}|mar[a-z]{0,3}|apr[a-z]{0,3}|may|jun[a-z]{0,2}|jul[a-z]{0,2}|aug[a-z]{0,4}|sep[a-z]{0,6}|oct[a-z]{0,5}|nov[a-z]{0,6}|dec[a-z]{0,6}|tarikh|tareekh|ko|दिसंबर|जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|डिसेंबर)\b"
    r"|\b\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?\b"
    r"|\b\d{5}\b",
    re.IGNORECASE,
)
_FAQ_OR_RULE_QUESTION_RE = re.compile(
    r"\b(?:kya\s*hota|kya\s*hai|kitne\s*baje|kab\s*khulta|kab\s*banta|timing|rules?|charges?|refund|cancel(?:lation)?|difference|farak|farq|vs\.?|versus|explain|meaning|kaise\s*kaam|what\s*is|how\s*does|when\s*does|कितने\s*बजे|क्या\s*होता|नियम)\b",
    re.IGNORECASE,
)


_NON_RAIL_UTILITY_RE = re.compile(
    r"\b(?:convert|conversion|translate|translation|timezone|time\s*zone|ist|utc|gmt|est|pst|cst|mst|usd|inr|eur|gbp|celsius|fahrenheit|pdf|jpg|png|docx|excel|csv|json|html|css|python|javascript|sql|coding|programming|recipe|lyrics|cricket|weather|temperature|calculate|equation|meaning\s+of|definition\s+of|synonym|antonym|grammar|essay|email\s+to|letter\s+to|message\s+to|iphone|samsung|android|laptop|whatsapp|instagram|youtube|reels|netflix|spotify|gym|yoga|diet|workout|salary|resume|interview|stock|crypto|bitcoin|share\s*market|horoscope|rashifal)\b"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)\s+(?:to|se|-)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)\b"
    r"|\b\d{1,2}\s*(?:am|pm)\s+(?:to|se|-)\s+\d{1,2}\s*(?:am|pm)\b"
    r"|\b(?:dil|man|mann|ghar|phone|call|whatsapp|email|subah|din|raat|office|work|head|face|door|day|step|side|time|top|zero|start)\s+(?:to|se)\s+(?:shukriya|thanks|kaam|office|home|shaam|sham|raat|din|toe|face|door|day|step|side|time|bottom|hero|end|finish|message)\b",
    re.IGNORECASE,
)
_EXPLICIT_RAIL_PROOF_RE = re.compile(
    r"\b(?:train|trains|rail|railway|irctc|pnr|ticket|tickets|sleeper|tatkal|chart|split|2\s*pnr|express|rajdhani|shatabdi|duronto|vande\s*bharat|3a|2a|1a|3e|sl|cc|ec|2s|\d{5}|\d{10})\b",
    re.IGNORECASE,
)


_UPPERCASE_CODE_ROUTE_RE = re.compile(
    r"\b(?!IST\b|UTC\b|GMT\b|EST\b|PST\b|USD\b|INR\b|EUR\b|GBP\b|PDF\b|JPG\b|PNG\b)[A-Z]{2,5}\s+(?:to|TO|se|SE|->|→)\s+(?!IST\b|UTC\b|GMT\b|EST\b|PST\b|USD\b|INR\b|EUR\b|GBP\b|PDF\b|JPG\b|PNG\b)[A-Z]{2,5}\b"
)


def _has_positive_search_proof(raw: str, has_previous_results: bool, station_index: Any = None) -> bool:
    """Gate 2 — Converse-by-Default, Search ONLY on Positive Proof!
    Prevents unrelated mid-chat text ('hy hello', 'wait 1 min', 'customer gussa hai',
    'can u convert time ist to indian time zone', etc.) from EVER falling into TRAIN_SEARCH!
    """
    norm_raw = normalize_messy_rail_prompt(raw)
    if _NON_RAIL_UTILITY_RE.search(raw) and not _EXPLICIT_RAIL_PROOF_RE.search(norm_raw):
        return False
    if (
        _UPPERCASE_CODE_ROUTE_RE.search(norm_raw)
        or _ROUTE_PATTERN_RE.search(norm_raw)
        or has_messy_route_signal(raw, station_index)
    ):
        return True
    if _SPLIT_ACTION_RE.search(norm_raw) and not _SPLIT_FAQ_QUESTION_RE.search(raw):
        return True
    if (
        has_previous_results
        and _SEARCH_REFINEMENT_PROOF_RE.search(norm_raw)
        and not _FAQ_OR_RULE_QUESTION_RE.search(raw)
        and not _ADVISORY_QUESTION_RE.search(raw)
    ):
        # Short direct refinements ("kal", "parso 3A", "aaj check karo", "only confirm") pass immediately;
        # Long multi-clause sentences (>8 words) only count as search refinements if they explicitly ask to
        # check/filter trains/seats/classes (so casual "Yaar aaj office me kaafi stress ho gaya..." NEVER re-searches!).
        words = raw.split()
        if len(words) <= 8 or re.search(
            r"\b(?:train|trains|seat|seats|ticket|tickets|tatkal|quota|sleeper|1a|2a|3a|3e|sl|cc|ec|2s|confirm\s+check|check\s+kar|dikha|dekho|filter|return|wapsi)\b",
            norm_raw,
            re.IGNORECASE,
        ):
            return True
    # Direct 5-digit train number or explicit "train" + city/date query
    if re.search(r"\b\d{5}\b", norm_raw) and not _ADVISORY_QUESTION_RE.search(raw) and not _FAQ_OR_RULE_QUESTION_RE.search(raw):
        return True
    return False
_ROUTE_PATTERN_RE = re.compile(
    r"(?:\b(?!(?:me|mein|inme|unme|dono|sab|sabhi|kis|kahan|pehle|aaj|kal|parso|subah|raat|how|what|why|who|where|when|can|could|would|should|will|want|need|try|able|used|going|ready|best|good|safe|better|nice|happy|easy|hard|like|love|have|has|had|time|back|way|talk|speak|listen|write|send|reply|convert|translate|change|compare|add|ist|utc|gmt|est|pst|usd|inr|eur|gbp|hindi|english|marathi|indian|pdf|word|excel|text|file|email|code|link|km|miles|close|next|due|up|out|in|about|welcome|thanks|sorry)\b)[a-z\u0900-\u097F]{2,}\s+(?:to|se|from|->|→|ते|से)\s+(?!(?:kaunsi|konsi|kaunsa|konsa|kya|kaise|kitna|zyada|jyada|kam|pehle|baad|behtar|better|best|confirm|book|check|karna|karu|karun|lena|lu|milega|hota|hai|ho|me|mein|be|do|go|get|make|take|have|see|know|say|tell|talk|speak|work|sleep|eat|play|learn|read|write|find|help|handle|fix|use|try|buy|pay|send|give|keep|meet|stay|live|come|start|stop|open|close|ist|utc|gmt|est|pst|usd|inr|eur|gbp|hindi|english|marathi|indian|time|zone|pdf|word|excel|text|file|email|code|link|km|miles|client|customer|you|me|him|her|us|them|it|this|that|the|a|an|my|your|our|their)\b)[a-z\u0900-\u097F]{2,}\b|\bfrom\s*[:=\-]\s*[a-z\u0900-\u097F]{2,}[\s\S]{0,120}\bto\s*[:=\-]\s*[a-z\u0900-\u097F]{2,}\b|\b\d{10}\b|\b\d{5}\s*(?:chart|चार्ट)\b)",
    re.IGNORECASE,
)
_ADVISORY_QUESTION_RE = re.compile(
    r"(\b(kaunsi|konsi|kaunsa|konsa|which\s+one|which\s+train|better|behtar|compare|vs\.?|versus|farak|farq|difference|confused|suggest\s+karo|suggest\s+kro|tum\s+batao|tum\s+btao|meri\s+jagah|senior\s*citizen|mummy|papa|parents|family|berth|gnwl|pqwl|rlwl|tqwl|lu\s+ya|le\s+lu|karun|karu|should\s+i|sahi\s+rahega|safe\s+rahega|safe\s+hai)\b|\?)",
    re.IGNORECASE,
)
_SPLIT_FAQ_QUESTION_RE = re.compile(
    r"\b(kya\s*hota|kya\s*hai|what\s*is|how\s*does|explain|kaise\s*kaam|safe\s*hai|safe\s*rahega|meaning|rule|rules|ya\s+split|split\s+lu|split\s+better|split\s+karun|split\s+sahi|rac\s+.*split|wl\s+.*split|क्या\s*होता|कैसे\s*काम)\b",
    re.IGNORECASE,
)
_SPLIT_ACTION_RE = re.compile(
    r"\b(split|2\s*pnr|break\s*journey|jugaad|jugad|connecting|nearby|स्प्लिट|जुगाड़)\b",
    re.IGNORECASE,
)


def _detect_language(text: str, recent_turns: list[dict[str, Any]] | None = None) -> str:
    if _MARATHI_MARKERS.search(text):
        return "mr"
    if _DEVANAGARI_RE.search(text):
        return "hi"
    if _HINGLISH_MARKERS.search(text):
        return "hinglish"
    # Respect explicit language lock from a recent user turn
    for turn in reversed(recent_turns or []):
        if turn.get("role") == "user":
            t = str(turn.get("text") or "").lower()
            if "hindi me" in t or "हिंदी में" in t:
                return "hi"
            if "marathi" in t or "मराठी" in t:
                return "mr"
            if "english me" in t or "in english" in t:
                return "en"
            break
    return "en"


def _ist_greeting_phrase(lang: str) -> str:
    hour = datetime.now(_IST).hour
    if lang == "hi":
        if 4 <= hour < 12:
            return "सुप्रभात"
        if 12 <= hour < 17:
            return "नमस्ते"
        return "शुभ संध्या"
    if lang == "mr":
        return "नमस्कार"
    if 4 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 17:
        return "Good afternoon"
    return "Good evening"


def _clean_full_user_name(user_name: str | None) -> str:
    if not user_name:
        return ""
    raw = str(user_name).strip()
    if not raw or re.search(r"\d", raw):
        return ""
    cleaned = re.sub(r"[^A-Za-z\u0900-\u097F\s]", " ", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return ""
    parts = [p for p in cleaned.split() if len(p) >= 2]
    if not parts or parts[0].lower() in {"user", "agent", "anonymous", "system", "admin"}:
        return ""
    return " ".join(p[0].upper() + p[1:].lower() if p.isascii() else p for p in parts[:3])


def _clean_user_name(user_name: str | None) -> str:
    full = _clean_full_user_name(user_name)
    return full.split()[0] if full else ""


def _pick_non_repeating_variant(
    seed_text: str,
    options: list[str],
    recent_turns: list[dict[str, Any]] | None = None,
) -> str:
    if not options:
        return ""
    recent_asst = {
        str(t.get("text") or "").strip()[:80]
        for t in (recent_turns or [])[-6:]
        if t.get("role") == "assistant"
    }
    fresh = [opt for opt in options if opt.strip()[:80] not in recent_asst]
    pool = fresh or options
    h = int(hashlib.md5(seed_text.encode("utf-8", errors="ignore")).hexdigest()[:8], 16)
    return pool[h % len(pool)]


def _extract_quota_code(lower: str) -> str | None:
    if re.search(r"\b(tq|tatkal|तत्काल)\b", lower):
        return "TQ"
    if re.search(r"\b(ss|senior\s*citizen|sr\.?\s*citizen|सीनियर)\b", lower):
        return "SS"
    if re.search(r"\b(ld|ladies|लेडीज)\b", lower):
        return "LD"
    if re.search(r"\b(gn|general|जनरल)\b", lower):
        return "GN"
    return None


def _extract_class_code(lower: str) -> str | None:
    for pat, code in _CLASS_PATTERNS:
        if re.search(pat, lower, re.IGNORECASE):
            return code
    return None


def _extract_ordinal_from_text(lower: str) -> int | None:
    stripped = lower.strip()
    if re.fullmatch(r"([1-9])", stripped):
        return int(stripped)
    m_opt = re.search(r"\b(?:option|opt|no\.?|number|#)\s*([1-9])(?![aes\d])\b", stripped)
    if m_opt:
        return int(m_opt.group(1))
    # Leading standalone option number like "1 3a", "2 tq", "1 gn" (never matching "1a", "2a", "3a", "3e", "2s")
    m_lead = re.match(r"^([1-9])(?![aes\d])(?:\s|$)", stripped)
    if m_lead:
        return int(m_lead.group(1))
    if re.search(r"\b(fifth|5th|panchvi|paanchvi|पांचवी)\b", stripped):
        return 5
    if re.search(r"\b(fourth|4th|chauthi|chautha|चौथी)\b", stripped):
        return 4
    if re.search(r"\b(third|3rd|teesri|tisri|teesra|तीसरी)\b", stripped):
        return 3
    if re.search(r"\b(second|2nd|dusri|doosri|dusra|दूसरी)\b", stripped):
        return 2
    if re.search(r"\b(first|1st|pehli|pahli|pehla|पहली)\b", stripped):
        return 1
    return None


def extract_booking_action(prompt: str) -> dict[str, Any] | None:
    text = prompt.strip()
    if not _BOOK_VERB_RE.search(text):
        return None
    if _ROUTE_PATTERN_RE.search(text):
        return None

    lower = text.lower()
    train_no_m = re.search(r"\b(\d{5})\b", text)
    train_number = train_no_m.group(1) if train_no_m else None
    travel_class = _extract_class_code(lower)
    quota = _extract_quota_code(lower)

    ordinal = _extract_ordinal_from_text(lower)
    selector: str | None = None
    if re.search(r"\b(cheapest|sasta|sasti|kam\s*fare|lowest)\b", lower):
        selector = "cheapest"
    elif re.search(r"\b(fastest|tez|jaldi|quickest)\b", lower):
        selector = "fastest"
    elif re.search(r"\b(earliest|sabse\s*pehle|subah\s*wali)\b", lower):
        selector = "earliest"
    elif re.search(r"\b(pnr\s*2)\b", lower):
        selector = "split_pnr2"
    elif re.search(r"\b(split|2\s*pnr|pnr\s*1)\b", lower):
        selector = "split_pnr1"
    elif re.search(
        r"\b(ye\s*wala|yeh\s*wala|ye\s*wali|yeh\s*wali|this\s*one|this\s*train|iski|iska|best|top|ये\s*वाला|यह\s*वाला)\b",
        lower,
    ):
        ordinal = 1
        selector = (
            "highlighted_or_best"
            if re.search(
                r"\b(ye\s*wala|yeh\s*wala|this\s*one|ये\s*वाला|यह\s*वाला)\b", lower
            )
            else "best"
        )

    name_hint: str | None = None
    if not train_number and not ordinal and not selector:
        cleaned = re.sub(
            r"\b(book|booking|krdo|kardo|kar\s*do|karo|kro|kr|kar\s*de|karni|karna|hai|mujhe|please|pls|bhai|yaar|train|ticket|wala|wali|ka|ki|ke|me|mein|for|1a|2a|3a|3e|sl|cc|ec|2s|sleeper|gn|tq|ss|ld|general|tatkal|ladies|senior|citizen|quota|confirm|proceed)\b",
            " ",
            lower,
        )
        cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) >= 3:
            name_hint = cleaned

    explicit_target = bool(train_number or ordinal or selector or name_hint)

    return {
        "action": "OPEN_BOOKING_MODAL",
        "trainNumber": train_number,
        "trainNameHint": name_hint,
        "ordinal": ordinal,
        "selector": selector,
        "travelClass": travel_class,
        "quota": quota,
        "explicitTarget": explicit_target,
    }


def resolve_booking_slots_with_context(
    raw: str,
    *,
    search_context: dict[str, Any] | None,
    lang: str,
    name_suffix: str,
    last_asst_intent: str,
    last_rec_train: str | None,
    is_followup: bool = False,
) -> dict[str, Any] | None:
    """Multi-turn booking slot filler:
    1. If multiple trains & user didn't pick one -> asks which train (with clickable choices).
    2. If chosen train has multiple classes & user didn't specify class -> asks class & quota.
    3. If single train + single class OR user answered in one shot (e.g. '12952 3A GN') ->
       immediately resolves and returns bookingAction to open the Inline Expert Booking Form!
    """
    trains = (search_context or {}).get("trains") or []
    default_quota = str((search_context or {}).get("quota") or "GN").upper()
    lower = raw.lower().strip()

    parsed = extract_booking_action(raw) if not is_followup else None
    train_number = (parsed or {}).get("trainNumber") or (re.search(r"\b(\d{5})\b", raw).group(1) if re.search(r"\b(\d{5})\b", raw) else None)
    travel_class = (parsed or {}).get("travelClass") or _extract_class_code(lower)
    quota = (parsed or {}).get("quota") or _extract_quota_code(lower)
    ordinal = (parsed or {}).get("ordinal") if parsed else _extract_ordinal_from_text(lower)
    selector = (parsed or {}).get("selector")
    name_hint = (parsed or {}).get("trainNameHint")

    class_ordinal: int | None = None
    if is_followup and last_asst_intent == "BOOK_CLARIFY_CLASS_QUOTA":
        if not train_number and last_rec_train:
            train_number = last_rec_train
        if ordinal is not None:
            class_ordinal = ordinal
            ordinal = None
        # Consume follow-up when user gives class, quota, OR option number ("1", "2", "1 TQ", "first")!
        if not travel_class and not quota and class_ordinal is None:
            return None

    if is_followup and last_asst_intent == "BOOK_CLARIFY_TRAIN":
        if not train_number and not ordinal and not name_hint:
            # Check if user typed part of a train name (e.g. "rajdhani", "swarn nagari")
            cleaned_hint = re.sub(
                r"\b(1a|2a|3a|3e|sl|cc|ec|2s|sleeper|gn|tq|ss|ld|general|tatkal|ladies|senior|quota|train|book|karo|krdo|wali|wala)\b",
                " ",
                lower,
            )
            cleaned_hint = re.sub(r"[^a-z\s]", " ", cleaned_hint)
            cleaned_hint = re.sub(r"\s+", " ", cleaned_hint).strip()
            if len(cleaned_hint) >= 3:
                name_hint = cleaned_hint
        if not train_number and not ordinal and not name_hint:
            return None

    # Split PNR 1 / PNR 2 bypasses direct-train clarification
    if selector in {"split_pnr1", "split_pnr2"}:
        return {
            "intent": "BOOK_COMMAND",
            "reply": (
                f"Done{name_suffix}! Selected **Split PNR** ka booking form open kar raha hoon."
                if lang != "en"
                else f"Done{name_suffix}! Opening the booking form for your selected **Split PNR**."
            ),
            "bookingAction": {
                "action": "OPEN_BOOKING_MODAL",
                "trainNumber": None,
                "trainNameHint": None,
                "ordinal": None,
                "selector": selector,
                "travelClass": travel_class,
                "quota": quota,
            },
            "quickSuggestions": [],
            "suggestedChoices": [],
            "recommendedTrainNumber": None,
            "recommendedClass": travel_class,
        }

    # Resolve target train from live searchContext.trains
    chosen_train: dict[str, Any] | None = None
    if trains:
        if train_number:
            chosen_train = next((t for t in trains if str(t.get("trainNumber")) == train_number), None)
        if not chosen_train and name_hint:
            chosen_train = next(
                (t for t in trains if name_hint in str(t.get("trainName") or "").lower()),
                None,
            )
        if not chosen_train and ordinal and 1 <= ordinal <= len(trains):
            chosen_train = trains[ordinal - 1]
        if not chosen_train and selector == "cheapest":
            chosen_train = sorted(
                trains,
                key=lambda t: min(
                    [float(c["fare"]) for c in (t.get("classAvailability") or []) if c.get("fare") and float(c["fare"]) > 0]
                    or [999999.0]
                ),
            )[0]
        elif not chosen_train and selector == "fastest":
            chosen_train = sorted(trains, key=lambda t: t.get("durationMinutes") or 99999)[0]
        elif not chosen_train and selector == "earliest":
            chosen_train = sorted(trains, key=lambda t: str(t.get("departureTime") or "99:99"))[0]
        elif not chosen_train and selector in {"highlighted_or_best", "best"}:
            chosen_train = trains[0]
        elif not chosen_train and len(trains) == 1:
            chosen_train = trains[0]

    # Case 1: Multiple trains available & user didn't specify which train -> ASK TRAIN!
    if trains and len(trains) > 1 and not chosen_train:
        lines: list[str] = []
        choices: list[dict[str, str]] = []
        for idx, tr in enumerate(trains[:5], start=1):
            t_no = str(tr.get("trainNumber") or "")
            t_name = str(tr.get("trainName") or "")
            dep = tr.get("departureTime") or "--"
            arr = tr.get("arrivalTime") or "--"
            ca_list = tr.get("classAvailability") or []
            cls_parts = []
            for c in ca_list[:3]:
                cf = c.get("fare")
                cf_txt = (
                    f" (₹{int(float(cf))})"
                    if cf and str(cf).replace(".", "", 1).isdigit() and float(cf) > 0
                    else ""
                )
                cls_parts.append(f"{c.get('travelClass')}: {c.get('status') or 'Check'}{cf_txt}")
            cls_summary = ", ".join(cls_parts)
            lines.append(f"{idx}. **{t_no} {t_name}** ({dep} → {arr}){f' · {cls_summary}' if cls_summary else ''}")
            first_cls = ca_list[0].get("travelClass") if len(ca_list) == 1 else ""
            prompt_val = f"{t_no} {first_cls}".strip() if first_cls else t_no
            choices.append({
                "category": f"Option {idx}",
                "title": f"{t_no} — {t_name}",
                "subtitle": f"{dep} → {arr}{f' · {cls_summary}' if cls_summary else ''}",
                "prompt": prompt_val,
            })

        ex_no = str(trains[0].get("trainNumber") or "12952")
        ex_cls = str(((trains[0].get("classAvailability") or [{}])[0]).get("travelClass") or "3A")
        reply = (
            f"Kaunsi train book karni hai{name_suffix}? Neeche se choose karein ya **Train Number** (aur chahein to **Class + Quota** ek hi line me, jaise `{ex_no} {ex_cls} {default_quota}`) likhein:\n"
            + "\n".join(lines)
            if lang != "en"
            else f"Which train would you like to book{name_suffix}? Pick one below or type the **Train Number** (optionally with **Class & Quota** in one line, e.g. `{ex_no} {ex_cls} {default_quota}`):\n"
            + "\n".join(lines)
        )
        return {
            "intent": "BOOK_CLARIFY_TRAIN",
            "reply": reply,
            "bookingAction": None,
            "quickSuggestions": [f"{ex_no} {ex_cls} {default_quota}", f"{ex_no} {ex_cls} TQ"],
            "suggestedChoices": choices[:4],
            "recommendedTrainNumber": None,
            "recommendedClass": None,
        }

    # Case 2: Train is resolved -> check if multiple classes exist & class wasn't specified!
    if chosen_train:
        t_no = str(chosen_train.get("trainNumber") or "")
        t_name = str(chosen_train.get("trainName") or "")
        ca_list = chosen_train.get("classAvailability") or []
        unique_classes = [str(c.get("travelClass")).upper() for c in ca_list if c.get("travelClass")]

        # Resolve numbered class pick ("1", "2", "1 TQ", "option 2") on BOOK_CLARIFY_CLASS_QUOTA!
        if not travel_class and class_ordinal is not None and 1 <= class_ordinal <= len(unique_classes):
            travel_class = unique_classes[class_ordinal - 1]

        # If user didn't give class AND train has multiple classes:
        if not travel_class and len(unique_classes) > 1:
            cls_lines = []
            cls_choices: list[dict[str, str]] = []
            sugg: list[str] = []
            eff_quota = quota or default_quota
            for idx_c, c in enumerate(ca_list[:4], start=1):
                cc = str(c.get("travelClass") or "").upper()
                st = str(c.get("status") or "Tap to check")
                f_raw = c.get("fare")
                f_str = f" (₹{int(float(f_raw)):,})" if f_raw and str(f_raw).replace(".", "", 1).isdigit() and float(f_raw) > 0 else ""
                cls_lines.append(f"{idx_c}. **`{cc}`** — {st}{f_str}")
                cls_choices.append({
                    "category": f"Option {idx_c}",
                    "title": f"{cc} · Quota {eff_quota}{f_str}",
                    "subtitle": f"{st} — tap ya '{idx_c}' likhein",
                    "prompt": f"{cc} {eff_quota}",
                })
                sugg.append(f"{cc} {eff_quota}")
            if eff_quota != "TQ" and unique_classes:
                sugg.append(f"{unique_classes[0]} TQ")

            reply = (
                f"**{t_no} {t_name}** me kaunsi **Class** book karein{name_suffix}? Neeche click karein ya **`1`–`{len(cls_lines)}`** (ya `{unique_classes[0]} TQ`) likhein:\n"
                + "\n".join(cls_lines)
                if lang != "en"
                else f"Which **Class** should I book on **{t_no} {t_name}**{name_suffix}? Tap an option below or reply **`1`–`{len(cls_lines)}`** (or `{unique_classes[0]} TQ`):\n"
                + "\n".join(cls_lines)
            )
            return {
                "intent": "BOOK_CLARIFY_CLASS_QUOTA",
                "reply": reply,
                "bookingAction": None,
                "quickSuggestions": sugg[:4],
                "suggestedChoices": cls_choices[:4],
                "recommendedTrainNumber": t_no,
                "recommendedClass": None,
            }

        # Single class OR user gave both train + class (even in one query like "12952 3A GN") -> OPEN FORM NOW!
        resolved_class = travel_class or (unique_classes[0] if unique_classes else None)
        resolved_quota = quota or default_quota
        return {
            "intent": "BOOK_COMMAND",
            "reply": (
                f"Done{name_suffix}! **{t_no} {t_name}** ({resolved_class or 'best class'} · Quota `{resolved_quota}`) ka booking form open kar raha hoon — aap chahein to form manually edit karein ya chat me bol kar (`mobile ...`, `boarding ...`, `add passenger ...`), aur ready hone par **`confirm`** likh dein!"
                if lang != "en"
                else f"Done{name_suffix}! Opening the booking form for **{t_no} {t_name}** ({resolved_class or 'best class'} · Quota `{resolved_quota}`) — edit manually or via chat, then type **`confirm`**!"
            ),
            "bookingAction": {
                "action": "OPEN_BOOKING_MODAL",
                "trainNumber": t_no,
                "trainNameHint": None,
                "ordinal": None,
                "selector": None,
                "travelClass": resolved_class,
                "quota": resolved_quota,
            },
            "quickSuggestions": [],
            "suggestedChoices": [],
            "recommendedTrainNumber": t_no,
            "recommendedClass": resolved_class,
        }

    # Fallback when searchContext wasn't passed but hasPreviousResults is True
    return {
        "intent": "BOOK_COMMAND",
        "reply": (
            f"Bilkul{name_suffix}! Selected train ka booking form open kar raha hoon — details check karke **`confirm`** likh dein."
            if lang != "en"
            else f"Sure{name_suffix}! Opening the booking form for your selected train."
        ),
        "bookingAction": {
            "action": "OPEN_BOOKING_MODAL",
            "trainNumber": train_number,
            "trainNameHint": name_hint,
            "ordinal": ordinal or 1,
            "selector": selector or "highlighted_or_best",
            "travelClass": travel_class,
            "quota": quota,
        },
        "quickSuggestions": [],
        "suggestedChoices": [],
        "recommendedTrainNumber": train_number,
        "recommendedClass": travel_class,
    }


def extract_result_qa_type(prompt: str) -> str:
    lower = prompt.lower()
    if re.search(r"\b(fast|fastest|tez|jaldi|kam\s*time|shortest|duration)\b", lower):
        return "fastest"
    if re.search(r"\b(cheap|cheapest|sasta|sasti|kam\s*kiraya|lowest|fare|price)\b", lower):
        return "cheapest"
    if re.search(r"\b(chance|probability|confirm\s*hone|best\s*chance|confirm\s*hoga)\b", lower):
        return "best_chance"
    if re.search(r"\b(split|2\s*pnr|connecting|jugaad)\b", lower):
        return "split_summary"
    if re.search(r"\b(morning|subah|savere)\b", lower):
        return "morning"
    if re.search(r"\b(night|raat|overnight)\b", lower):
        return "night"
    return "best_overall"


def build_default_choices(lang: str) -> list[dict[str, str]]:
    if lang == "hi":
        return [
            {
                "category": "ट्रेन खोजें",
                "title": "दिल्ली से जोधपुर कल स्लीपर",
                "subtitle": "डायरेक्ट ट्रेन, लाइव सीट और किराया देखें",
                "prompt": "दिल्ली से जोधपुर कल स्लीपर",
            },
            {
                "category": "कन्फर्म 2-PNR स्प्लिट",
                "title": "Delhi se Jodhpur 3A split 2 pnr",
                "subtitle": "अगर डायरेक्ट वेटिंग है तो कन्फर्म 2-PNR देखें",
                "prompt": "Delhi se Jodhpur kal 3A split 2 pnr",
            },
            {
                "category": "पैसेंजर के साथ बुकिंग",
                "title": "1-क्लिक ऑटो-फिल बुकिंग",
                "subtitle": "नाम, उम्र, बर्थ और मोबाइल के साथ सर्च करें",
                "prompt": "Delhi se Jaipur kal 3A, Rahul Sharma 32 M lower, 9876543210",
            },
            {
                "category": "IRCTC एजेंट नियम",
                "title": "एजेंट तत्काल टाइमिंग (10:30 / 11:30)",
                "subtitle": "Tatkal, GNWL/RLWL, चार्ट टाइम व रिफंड",
                "prompt": "Agent ke liye tatkal kab khulta hai?",
            },
        ]
    if lang == "en":
        return [
            {
                "category": "Search Trains",
                "title": "Delhi to Jodhpur tomorrow SL / 3A",
                "subtitle": "Check direct trains, live availability & fares",
                "prompt": "Delhi to Jodhpur tomorrow SL 3A",
            },
            {
                "category": "Confirmed 2-PNR Split",
                "title": "Find confirmed 2-PNR split journey",
                "subtitle": "Same-train seat change or connecting hub tickets",
                "prompt": "Delhi to Mumbai tomorrow 3A split 2 pnr",
            },
            {
                "category": "1-Click Pax Auto-Fill",
                "title": "Search with passenger details",
                "subtitle": "Auto-fills names, ages, berths & mobile in booking",
                "prompt": "Delhi to Jaipur tomorrow 3A, Rahul Sharma 32 M lower, 9876543210",
            },
            {
                "category": "IRCTC Agent Rules",
                "title": "Agent Tatkal countdown, WL & charting",
                "subtitle": "Instant answers on 10:30/11:30 Tatkal & 60-day ARP",
                "prompt": "Tatkal khulne me kitna time bacha hai?",
            },
        ]
    return [
        {
            "category": "Train Search",
            "title": "Delhi se Jodhpur kal SL / 3A",
            "subtitle": "Direct trains, live seat availability aur confirmation % dekhein",
            "prompt": "Delhi se Jodhpur kal SL 3A",
        },
        {
            "category": "Confirmed 2-PNR Split",
            "title": "Delhi se Mumbai kal 3A split 2 pnr",
            "subtitle": "Direct waiting hone par confirmed 2-PNR split options",
            "prompt": "Delhi se Mumbai kal 3A split 2 pnr",
        },
        {
            "category": "6-Pax Auto-Fill",
            "title": "Passenger details ke saath search karein",
            "subtitle": "Naam, age, berth aur mobile booking form me auto-fill honge",
            "prompt": "Delhi se Jaipur kal 3A, Rahul Sharma 32 M lower, 9876543210",
        },
        {
            "category": "Agent Super-Tools",
            "title": "Live Tatkal countdown, Train route & ARP",
            "subtitle": "10:30/11:30 live Tatkal timer, train details aur 60-day ARP",
            "prompt": "Tatkal khulne me kitna time bacha hai?",
        },
    ]


class RailConversationModel:
    """Level 1 (27-intent multi-turn portable model, ~2ms) + optional Level 2 local CPU LLM hook."""

    def __init__(self) -> None:
        self.vectorizer_: PortableWordCharVectorizer | None = None
        self.intent_clf_: PortableLinearClassifier | None = None
        self.model_version: str = "conv-v2"
        self.trained_at: str = ""
        self.metrics: dict[str, Any] = {}

    def predict_intent(self, prompt: str) -> tuple[str, float]:
        if self.vectorizer_ is None or self.intent_clf_ is None:
            return "OFF_TOPIC_UNKNOWN", 0.0
        indices, values = self.vectorizer_.transform_one(prompt.lower().strip())
        probs = self.intent_clf_.predict_proba_sparse_one(indices, values)
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return str(self.intent_clf_.classes_[best_idx]), round(float(probs[best_idx]), 4)

    def converse(
        self,
        prompt: str,
        *,
        user_name: str | None = None,
        has_previous_results: bool = False,
        previous_route_label: str | None = None,
        recent_turns: list[dict[str, Any]] | None = None,
        search_context: dict[str, Any] | None = None,
        active_booking_context: dict[str, Any] | None = None,
        user_context: dict[str, Any] | None = None,
        station_index: Any = None,
        train_index: Any = None,
    ) -> dict[str, Any]:
        raw = (prompt or "").strip()
        turns = recent_turns or []
        u_ctx = user_context if isinstance(user_context, dict) else {}
        u_behavior = u_ctx.get("behavior") if isinstance(u_ctx.get("behavior"), dict) else {}
        u_state = u_ctx.get("sessionState") if isinstance(u_ctx.get("sessionState"), dict) else {}
        u_memory = u_ctx.get("memoryFacts") if isinstance(u_ctx.get("memoryFacts"), dict) else {}
        tone_style = str(u_memory.get("explicitStyle") or u_behavior.get("toneStyle") or "friendly")
        pref_lang = str(u_memory.get("explicitLanguage") or u_behavior.get("preferredLanguage") or "").lower()

        lang = _detect_language(raw, turns)
        # Honor explicit language lock or learned preferredLanguage on short/ambiguous ASCII commands
        if u_memory.get("explicitLanguage") in {"hinglish", "hi", "en", "mr"}:
            lang = str(u_memory["explicitLanguage"])
        elif (
            lang == "en"
            and pref_lang in {"hinglish", "hi", "mr"}
            and len(raw.split()) <= 2
            and not re.search(r"\b(english|please\s+tell|explain|what|which|how|compare)\b", raw, re.IGNORECASE)
        ):
            lang = "hinglish" if pref_lang == "hi" else pref_lang

        full_name = _clean_full_user_name(user_name)
        name = _clean_user_name(user_name)
        name_suffix = f" {name}" if name else ""
        greeting_time = _ist_greeting_phrase(lang)
        turn_count = len(turns)
        seed = f"{raw.lower()}|{name}|{turn_count}"

        # 0. Active Inline Booking Form Handoff (Option-2 state-aware + Repeat Passengers + WhatsApp paste + Saved GST!)
        form_intent, form_action = extract_active_booking_form_action(
            raw, active_booking_context, u_state, u_behavior, u_memory
        )
        if form_intent and form_action:
            train_lbl = str((active_booking_context or {}).get("trainNumber") or "")
            if form_intent == "BOOKING_FORM_CONFIRM":
                confirm_reply = (
                    (
                        f"Done{name_suffix}! **{train_lbl or 'Ticket'}** Review Modal open ho raha hai 🚀"
                        if tone_style == "concise"
                        else f"Perfect{name_suffix}! **{train_lbl or 'Ticket'}** ki details validate karke **Review Modal** open kar raha hoon — final **Confirm & Pay** dabate hi IRCTC naye tab me khul jayega! 🚀"
                    )
                    if lang != "en"
                    else f"Got it{name_suffix}! Validating **{train_lbl or 'your ticket'}** and opening the **Review Modal** — click **Confirm & Pay** to open IRCTC in a new tab! 🚀"
                )
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_CONFIRM",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": confirm_reply,
                    "quickSuggestions": ["Edit form", "New route search"],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": form_action,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                    "stateUpdates": {
                        "mode": "READY_TO_CONFIRM",
                        "focusedTrainNumber": train_lbl or None,
                        "pendingSlot": "NONE",
                        "pendingPassengerIndex": None,
                    },
                }
            if form_intent == "BOOKING_FORM_SELECT_PASSENGER":
                sel_idx = int(form_action.get("index", 0))
                live_list = (active_booking_context or {}).get("passengers") or []
                sel_pax = live_list[sel_idx] if 0 <= sel_idx < len(live_list) else {}
                sel_name = str(sel_pax.get("name") or f"Passenger #{sel_idx + 1}")
                sel_meta = ", ".join(
                    bit for bit in [
                        f"Age {sel_pax.get('age')}" if sel_pax.get("age") else "",
                        str(sel_pax.get("gender") or ""),
                        str(sel_pax.get("berthPreference") or ""),
                    ] if bit
                )
                meta_txt = f" ({sel_meta})" if sel_meta else ""
                sel_reply = (
                    f"Selected **Passenger #{sel_idx + 1}: {sel_name}**{meta_txt} ✅ — isme kya edit karna hai{name_suffix}?\n"
                    f"Seedha likhein: `name ...`, `age 65`, `berth upper`, `female`, ya `remove` (hatane ke liye)!"
                    if lang != "en"
                    else f"Selected **Passenger #{sel_idx + 1}: {sel_name}**{meta_txt} ✅ — what would you like to change{name_suffix}?\n"
                    f"Just reply `name ...`, `age 65`, `berth upper`, `female`, or `remove`!"
                )
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_SELECT_PASSENGER",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": sel_reply,
                    "quickSuggestions": ["Berth Upper krdo", "Remove", "Confirm"],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                    "stateUpdates": {
                        "mode": "EDITING_FORM",
                        "focusedTrainNumber": train_lbl or None,
                        "focusedPassengerIndex": sel_idx,
                        "pendingSlot": "NONE",
                        "pendingPassengerIndex": None,
                    },
                }
            if form_intent == "BOOKING_FORM_VALIDATION_BLOCK":
                issues = form_action.get("issues") or []
                snapshot = format_live_booking_snapshot(active_booking_context, lang)
                issue_lines = "\n".join(f"• {iss}" for iss in issues[:4])
                block_reply = (
                    f"Abhi form confirm nahi ho sakta{name_suffix} — pehle ye issue fix karna zaroori hai:\n"
                    f"{issue_lines}\n\n{snapshot}"
                    if lang != "en"
                    else f"Cannot confirm yet{name_suffix} — please fix these form issues first:\n"
                    f"{issue_lines}\n\n{snapshot}"
                )
                fix_sugg: list[str] = []
                joined_iss = " ".join(issues).lower()
                if "duplicate" in joined_iss:
                    fix_sugg.append("Duplicate hatao")
                if "16-character" in joined_iss:
                    fix_sugg.append("Passenger 3 hata do")
                if "mobile" in joined_iss:
                    fix_sugg.append("Mobile 9876543210")
                if not fix_sugg:
                    fix_sugg = ["Edit form", "Clear all passengers"]
                next_pending_slot = (
                    "MOBILE"
                    if "mobile" in joined_iss
                    else "PASSENGER_GENDER"
                    if "gender" in joined_iss
                    else "PASSENGER_AGE"
                    if "age" in joined_iss
                    else "NONE"
                )
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_VALIDATION_BLOCK",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": block_reply,
                    "quickSuggestions": fix_sugg[:4],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                    "stateUpdates": {
                        "mode": "EDITING_FORM",
                        "focusedTrainNumber": train_lbl or None,
                        "pendingSlot": next_pending_slot,
                    },
                }
            if form_intent == "BOOKING_FORM_EDIT_HELP":
                if form_action.get("type") == "NO_SAVED_GST":
                    no_gst_reply = (
                        f"Abhi aapki memory me koi **Saved GST** nahi hai{name_suffix} 😊 "
                        "Aap seedha GST details yahin paste karein (e.g. `08AABCU9603R1ZM Shree Travels Jaipur 302001 yaad rakhna`) — main turant form me bhar dunga aur aage ke liye save bhi kar lunga!"
                        if lang != "en"
                        else f"No saved GST found in your memory yet{name_suffix} 😊 Paste your GSTIN + company name + pincode right here (add `remember` to save it for future bookings)!"
                    )
                    return {
                        "handled": True,
                        "intent": "BOOKING_FORM_EDIT_HELP",
                        "confidence": 0.98,
                        "language": lang,
                        "reply": no_gst_reply,
                        "quickSuggestions": ["Meri memory dikhao", "Confirm"],
                        "suggestedChoices": [],
                        "bookingAction": None,
                        "bookingFormAction": None,
                        "resultQaType": None,
                        "responseSource": "booking_handoff",
                        "recommendedTrainNumber": None,
                        "recommendedClass": None,
                    }
                if form_action.get("type") == "NO_SAVED_PASSENGERS":
                    no_saved_reply = (
                        f"Abhi aapke account me koi saved/pichle booking passengers nahi mile{name_suffix}! "
                        "Ek baar passengers fill karein (e.g. `Ramesh Kumar 62 M lower, Sunita Devi 58 F lower`), "
                        "fir agli baar se **`repeat passengers`** ya **`Ramesh add karo`** bolte hi auto-fill ho jayega!"
                        if lang != "en"
                        else f"No saved/previous passengers found yet{name_suffix}! Once you enter passengers once, saying **`repeat passengers`** or **`add Ramesh`** will auto-fill them anytime!"
                    )
                    return {
                        "handled": True,
                        "intent": "BOOKING_FORM_EDIT_HELP",
                        "confidence": 0.98,
                        "language": lang,
                        "reply": no_saved_reply,
                        "quickSuggestions": ["name Rohit Verma age 28 M lower", "Confirm"],
                        "suggestedChoices": [],
                        "bookingAction": None,
                        "bookingFormAction": None,
                        "resultQaType": None,
                        "responseSource": "booking_handoff",
                        "recommendedTrainNumber": None,
                        "recommendedClass": None,
                    }
                snapshot = format_live_booking_snapshot(active_booking_context, lang)
                snap_block = f"{snapshot}\n\n" if snapshot else ""
                has_saved = bool(u_behavior.get("savedPassengers") or u_behavior.get("lastBookingPassengers"))
                repeat_line = (
                    "• **Repeat Clients:** `pichle booking wale passengers bhar do` ya `Ramesh add karo`\n"
                    if has_saved and lang != "en"
                    else "• **Repeat Clients:** `repeat passengers` or `add Ramesh`\n"
                    if has_saved
                    else ""
                )
                help_reply = (
                    f"{snap_block}Bataiye kya edit karna hai{name_suffix}? Seedha likhein:\n"
                    "• **Replace / Set:** `sirf Amit Sharma 30 M aur Rohit Verma 28 M rakho`\n"
                    f"{repeat_line}"
                    "• **Specific Row Edit:** `passenger 2 ka naam Rahul krdo` ya `Rohit ka berth lower krdo`\n"
                    "• **Remove / Dedup / Undo:** `passenger 3 hata do`, `duplicate hatao`, `undo`\n"
                    "• **Mobile / Boarding / Class:** `mobile 9876543210`, `boarding DLI`, `class 2A`, `no food`\n"
                    "Sab sahi ho to **`confirm`** likh dein!"
                    if lang != "en"
                    else f"{snap_block}Tell me what you'd like to update{name_suffix}:\n"
                    "• **Replace / Add:** `only Amit Sharma 30 M and Rohit Verma 28 M`\n"
                    f"{repeat_line}"
                    "• **Edit Row:** `passenger 2 name Rahul` or `Rohit berth lower`\n"
                    "• **Remove / Dedup / Undo:** `remove passenger 3`, `remove duplicates`, `undo`\n"
                    "• **Fields:** `mobile 9876543210`, `boarding DLI`, `class 2A`, `no food`\n"
                    "Type **`confirm`** when ready!"
                )
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_EDIT_HELP",
                    "confidence": 0.98,
                    "language": lang,
                    "reply": help_reply,
                    "quickSuggestions": (
                        ["Repeat passengers bharo", "Duplicate hatao", "Confirm"]
                        if has_saved
                        else ["Duplicate hatao", "Undo", "Confirm"]
                    ),
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                }
            if form_intent == "BOOKING_FORM_MULTI_ACTION":
                m_parts: list[str] = []
                sw = form_action.get("switchTrain")
                if isinstance(sw, dict):
                    if sw.get("trainNumber"):
                        m_parts.append(f"Train **{sw['trainNumber']}**")
                    elif sw.get("trainIndex") is not None:
                        m_parts.append(f"Train **#{int(sw['trainIndex']) + 1}**")
                upd = form_action.get("updates") or {}
                if isinstance(upd, dict):
                    if upd.get("travelClass"):
                        m_parts.append(f"Class **{upd['travelClass']}**")
                    if upd.get("quota"):
                        m_parts.append(f"Quota **{upd['quota']}**")
                    if upd.get("boardingStation"):
                        m_parts.append(f"Boarding **{upd['boardingStation']}**")
                    if upd.get("mobile"):
                        m_parts.append(f"Mobile **{upd['mobile']}**")
                    if "dontWantFood" in upd or upd.get("foodChoice"):
                        fc_map = {"D": "No Food", "V": "Veg Meal", "N": "Non-Veg Meal", "J": "Jain Meal"}
                        m_parts.append(f"Food **{fc_map.get(str(upd.get('foodChoice') or ''), 'No Food' if upd.get('dontWantFood') else 'Food Included')}**")
                    if "autoUpgrade" in upd:
                        m_parts.append("Auto Upgrade **ON**" if upd["autoUpgrade"] else "Auto Upgrade **OFF**")
                    if "bookIfConfirm" in upd:
                        m_parts.append("Book If Confirm **ON**" if upd["bookIfConfirm"] else "Book If Confirm **OFF**")
                    if "travelInsurance" in upd:
                        m_parts.append("Insurance **ON**" if upd["travelInsurance"] else "Insurance **OFF**")
                if form_action.get("clearAll"):
                    m_parts.append("Saare passengers clear")
                if form_action.get("dedup"):
                    m_parts.append("Duplicates removed")
                if form_action.get("removeIndices"):
                    rm_lbls = [f"#{int(i) + 1}" for i in form_action["removeIndices"]]
                    m_parts.append(f"Passenger {', '.join(rm_lbls)} removed")
                summary_str = " · ".join(m_parts) if m_parts else "Form updated"
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_MULTI_ACTION",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": (
                        f"Done{name_suffix}! Ek hi saath apply kar diya ✅: {summary_str}. Sab sahi ho to **`confirm`** likh dein!"
                        if lang != "en"
                        else f"Done{name_suffix}! Applied all changes together ✅: {summary_str}. Type **`confirm`** when ready!"
                    ),
                    "quickSuggestions": ["Confirm", "Undo", "Edit form"],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": form_action,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": (sw.get("trainNumber") if isinstance(sw, dict) else None),
                    "recommendedClass": upd.get("travelClass") if isinstance(upd, dict) else None,
                }
            if form_intent == "BOOKING_FORM_SWITCH_TRAIN":
                sw_trn = form_action.get("trainNumber")
                sw_idx = form_action.get("trainIndex")
                sw_label = f"Train **{sw_trn}**" if sw_trn else f"Train **#{int(sw_idx or 0) + 1}**"
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_SWITCH_TRAIN",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": (
                        f"Done{name_suffix}! Booking form ko {sw_label} par switch kar raha hoon — aapke passengers aur mobile details safe rahengi! 🚆"
                        if lang != "en"
                        else f"Done{name_suffix}! Switching the booking form to {sw_label} while keeping your passengers & mobile intact! 🚆"
                    ),
                    "quickSuggestions": ["Class 3A krdo", "No food", "Confirm"],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": form_action,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": sw_trn,
                    "recommendedClass": None,
                }
            if form_intent == "BOOKING_FORM_ASK_TRAIN":
                avail_trains = (search_context or {}).get("trains") or []
                cur_trn = str((active_booking_context or {}).get("trainNumber") or "")
                lines = []
                chips = []
                for idx_t, tr in enumerate(avail_trains[:5], start=1):
                    t_no = str(tr.get("trainNumber") or "")
                    t_name = str(tr.get("trainName") or "")
                    if not t_no:
                        continue
                    mark = " *(current)*" if t_no == cur_trn else ""
                    lines.append(f"{idx_t}. **{t_no} {t_name}**{mark}")
                    if t_no != cur_trn and len(chips) < 4:
                        chips.append(f"Train {t_no} krdo")
                if lines:
                    ask_trn_reply = (
                        f"Zaroor{name_suffix}! Kaunsi train par switch karna hai? (Passengers & mobile safe rahenge):\n"
                        + "\n".join(lines)
                        + "\nBas train number likhein (e.g. `train 12958 krdo`) ya neeche se tap karein:"
                        if lang != "en"
                        else f"Sure{name_suffix}! Which train should I switch the booking form to? (Passengers & mobile stay preserved):\n"
                        + "\n".join(lines)
                    )
                else:
                    ask_trn_reply = (
                        f"Nayi train select karne ke liye 5-digit train number likhein (e.g. `train 12958 krdo`) ya naya route search karein (e.g. `Delhi se Jaipur kal 3A`)!"
                        if lang != "en"
                        else f"Type a 5-digit train number (e.g. `train 12958`) or search a new route!"
                    )
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_ASK_TRAIN",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": ask_trn_reply,
                    "quickSuggestions": chips or ["Delhi se Jaipur kal 3A", "Confirm"],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                }
            if form_intent == "BOOKING_FORM_ASK_CLASS":
                cur_cls = str((active_booking_context or {}).get("travelClass") or "3A")
                cls_choices = [c for c in ["SL", "3E", "3A", "2A", "1A"] if c != cur_cls][:4]
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_ASK_CLASS",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": (
                        f"Abhi Class **{cur_cls}** selected hai{name_suffix}. Kis class me switch karna hai? Neeche se 1-tap karein ya seedha likhein (e.g. `class 2A krdo`):"
                        if lang != "en"
                        else f"Class **{cur_cls}** is currently selected{name_suffix}. Pick a class below or type e.g. `class 2A`:"
                    ),
                    "quickSuggestions": [f"Class {c} krdo" for c in cls_choices],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                }
            if form_intent == "BOOKING_FORM_ASK_QUOTA":
                cur_q = str((active_booking_context or {}).get("quota") or "GN")
                q_map = [("GN", "General"), ("TQ", "Tatkal"), ("SS", "Sr. Citizen"), ("LD", "Ladies")]
                q_chips = [f"Quota {code} krdo" for code, _ in q_map if code != cur_q]
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_ASK_QUOTA",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": (
                        f"Abhi Quota **{cur_q}** selected hai{name_suffix}. Kaunsa quota lagana hai? (`GN` General · `TQ` Tatkal · `SS` Sr. Citizen · `LD` Ladies)"
                        if lang != "en"
                        else f"Quota **{cur_q}** is currently selected{name_suffix}. Which quota would you like? (`GN` General · `TQ` Tatkal · `SS` Sr. Citizen · `LD` Ladies)"
                    ),
                    "quickSuggestions": q_chips,
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                }
            if form_intent == "BOOKING_FORM_EDIT":
                changes: list[str] = []
                act_type = form_action.get("type")
                if act_type == "UNDO_FORM":
                    changes.append("Pichla form change undo kar diya")
                elif act_type == "REMOVE_PASSENGER":
                    changes.append(f"Passenger #{int(form_action.get('index', 0)) + 1} remove kar diya")
                elif act_type == "REMOVE_PASSENGERS":
                    idx_list = [f"#{int(i) + 1}" for i in (form_action.get("indices") or [])]
                    changes.append(f"Passengers {', '.join(idx_list)} remove kar diye")
                elif act_type == "DEDUP_PASSENGERS":
                    changes.append("Duplicate passengers clean kar diye")
                elif act_type == "REPLACE_PASSENGERS":
                    new_p = form_action.get("passengers") or []
                    if not new_p:
                        changes.append("Saare passengers clear kar diye (`undo` bolkar wapas la sakte hain)")
                    else:
                        names_str = ", ".join(
                            f"**{p['name']}** ({p.get('age') or '?'} {p.get('gender') or ''})".strip()
                            for p in new_p if p.get("name")
                        )
                        changes.append(f"Passenger list update ki: {names_str}")
                elif act_type == "PATCH_PASSENGER":
                    p = form_action.get("passenger") or {}
                    idx_lbl = f"Passenger #{int(form_action.get('index', 0)) + 1}"
                    p_bits = []
                    if p.get("name"):
                        p_bits.append(f"Name **{p['name']}**")
                    if p.get("age") is not None:
                        p_bits.append(f"Age **{p['age']}**")
                    if p.get("gender"):
                        p_bits.append(f"Gender **{p['gender']}**")
                    if p.get("berthPreference"):
                        p_bits.append(f"Berth **{p['berthPreference']}**")
                    if p_bits:
                        changes.append(f"{idx_lbl}: {', '.join(p_bits)}")
                elif act_type == "UPSERT_PASSENGERS":
                    for p in form_action.get("passengers") or []:
                        p_bits = []
                        if p.get("name"):
                            p_bits.append(f"**{p['name']}**")
                        if p.get("age") is not None:
                            p_bits.append(f"Age {p['age']}")
                        if p.get("gender"):
                            p_bits.append(p["gender"])
                        if p.get("berthPreference"):
                            p_bits.append(p["berthPreference"])
                        if p_bits:
                            changes.append(f"Passenger ({', '.join(p_bits)})")

                upd = form_action.get("updates") if act_type in {"PATCH_PASSENGER", "UPSERT_PASSENGERS", "REPLACE_PASSENGERS"} else form_action
                if isinstance(upd, dict):
                    if upd.get("mobile"):
                        changes.append(f"Mobile **{upd['mobile']}**")
                    if upd.get("boardingStation"):
                        changes.append(f"Boarding **{upd['boardingStation']}**")
                    if upd.get("travelClass"):
                        changes.append(f"Class **{upd['travelClass']}**")
                    if upd.get("quota"):
                        changes.append(f"Quota **{upd['quota']}**")
                    if isinstance(upd.get("gstData"), dict) and upd["gstData"].get("gstNumber"):
                        g_obj = upd["gstData"]
                        changes.append(
                            f"GST **`{g_obj['gstNumber']}`**"
                            + (f" ({g_obj['gstLegalName']})" if g_obj.get("gstLegalName") else "")
                        )
                    if upd.get("clearGst"):
                        changes.append("GST Details removed")
                    if "dontWantFood" in upd or upd.get("foodChoice"):
                        fc_map = {"D": "No Food", "V": "Veg Meal", "N": "Non-Veg Meal", "J": "Jain Meal"}
                        fc_lbl = fc_map.get(str(upd.get("foodChoice") or ""), "No Food" if upd.get("dontWantFood") else "Food Included")
                        changes.append(f"Food **{fc_lbl}**")
                    if "travelInsurance" in upd:
                        changes.append(
                            "Travel Insurance **ON**" if upd["travelInsurance"] else "Travel Insurance **OFF**"
                        )
                    if "autoUpgrade" in upd:
                        changes.append(
                            "Auto Upgrade **ON**" if upd["autoUpgrade"] else "Auto Upgrade **OFF**"
                        )
                    if "bookIfConfirm" in upd:
                        changes.append(
                            "Book Only If Confirm **ON**" if upd["bookIfConfirm"] else "Book Only If Confirm **OFF**"
                        )

                missing_hint = ""
                next_focused_pax_idx: int | None = None
                next_pending_slot = "NONE"
                next_pending_pax_idx: int | None = None
                if act_type == "PATCH_PASSENGER":
                    next_focused_pax_idx = int(form_action.get("index", 0))
                elif act_type == "UPSERT_PASSENGERS":
                    pax_list = form_action.get("passengers") or []
                    live_len = len((active_booking_context or {}).get("passengers") or [])
                    next_focused_pax_idx = max(0, min(5, live_len if live_len < 6 else 0)) if pax_list else None
                    if len(pax_list) == 1 and live_len <= 1:
                        next_focused_pax_idx = 0
                    if any(not p.get("gender") for p in pax_list):
                        next_pending_slot = "PASSENGER_GENDER"
                        next_pending_pax_idx = next_focused_pax_idx if next_focused_pax_idx is not None else 0
                        missing_hint = (
                            " (Gender select karna ho to sirf `male` / `female` likh dein!)"
                            if lang != "en"
                            else " (Reply `male` / `female` to set gender!)"
                        )
                elif act_type == "REPLACE_PASSENGERS":
                    new_p = form_action.get("passengers") or []
                    next_focused_pax_idx = len(new_p) - 1 if new_p else None

                change_txt = ", ".join(changes) or "Booking details"
                edit_reply = (
                    (
                        f"Done{name_suffix}: {change_txt} ✅{missing_hint} Ready ho to **`confirm`** likhein."
                        if tone_style == "concise"
                        else f"Done{name_suffix}! {change_txt} booking form me cleanly update kar diya hai ✅{missing_hint} Sab sahi ho to **`confirm`** likh dein!"
                    )
                    if lang != "en"
                    else f"Updated{name_suffix}! Applied {change_txt} to your booking form ✅{missing_hint} Type **`confirm`** when ready!"
                )
                return {
                    "handled": True,
                    "intent": "BOOKING_FORM_EDIT",
                    "confidence": 0.99,
                    "language": lang,
                    "reply": edit_reply,
                    "quickSuggestions": (
                        ["Male", "Female", "Confirm"]
                        if next_pending_slot == "PASSENGER_GENDER"
                        else ["Confirm", "Undo", "Berth Lower krdo"]
                    ),
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": form_action,
                    "resultQaType": None,
                    "responseSource": "booking_handoff",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                    "stateUpdates": {
                        "mode": "EDITING_FORM",
                        "focusedTrainNumber": train_lbl or None,
                        "focusedPassengerIndex": next_focused_pax_idx,
                        "pendingSlot": next_pending_slot,
                        "pendingPassengerIndex": next_pending_pax_idx,
                    },
                    "memoryUpdates": (
                        {"savedGst": form_action["gstData"]}
                        if form_action.get("saveGstToMemory") and isinstance(form_action.get("gstData"), dict)
                        else None
                    ),
                }

        last_asst_turn = next(
            (t for t in reversed(turns) if t.get("role") == "assistant"),
            None,
        )
        last_asst_intent = str((last_asst_turn or {}).get("intent") or "")
        # Option-2 fallback: recover active train/class selection mode from persisted MongoDB sessionState
        if not last_asst_intent:
            st_mode = str(u_state.get("mode") or "")
            if st_mode == "SELECTING_TRAIN":
                last_asst_intent = "BOOK_CLARIFY_TRAIN"
            elif st_mode == "SELECTING_CLASS":
                last_asst_intent = "BOOK_CLARIFY_CLASS_QUOTA"

        last_asst_text = str((last_asst_turn or {}).get("text") or "").lower()
        last_rec_train = (
            str((last_asst_turn or {}).get("recommendedTrainNumber") or "").strip()
            or str(u_state.get("focusedTrainNumber") or "").strip()
            or None
        )
        last_rec_class = (
            str((last_asst_turn or {}).get("recommendedClass") or "").strip().upper()
            or str(u_state.get("focusedClass") or "").strip().upper()
            or None
        )
        if not last_rec_train and last_asst_text:
            m_offer = re.search(r"kaho\s+to\s+\*\*(\d{5})(?:\s*\(([a-z0-9]{2})\))?\*\*|booking\s+form\s+for\s+\*\*(\d{5})(?:\s*\(([a-z0-9]{2})\))?\*\*", last_asst_text, re.IGNORECASE)
            if m_offer:
                last_rec_train = m_offer.group(1) or m_offer.group(3)
                last_rec_class = (m_offer.group(2) or m_offer.group(4) or "").upper() or None

        # 0.0. TOP-PRIORITY SECURITY & PRIVACY SHIELD (blocks prompt injection, infra/key probing, & illegal requests BEFORE anything else!)
        if _SECURITY_GUARD_RE.search(raw):
            if lang == "hi":
                sec_reply = (
                    f"सुरक्षा और प्राइवेसी नियमों के कारण मैं इंटरनल सिस्टम, टेक्निकल सेटअप, API/क्रेडेंशियल्स या किसी अन्य यूज़र का निजी डेटा शेयर नहीं कर सकता{name_suffix} 😊\n"
                    "मैं आपकी **Indian Railways ट्रेन सर्च, कन्फर्म 2-PNR स्प्लिट, PNR/चार्ट स्टेटस और बुकिंग** में पूरी मदद करने के लिए यहाँ हूँ — बताइए आज किस रूट की ट्रेन देखें?"
                )
            elif lang == "en":
                sec_reply = (
                    f"For security and privacy reasons, I can't share internal system details, infrastructure, credentials, source code, or private user data, nor assist with bypassing IRCTC safeguards{name_suffix} 😊\n"
                    "I'm here to help you with **live Indian Railways search, confirmed 2-PNR splits, PNR/chart checks, and fast bookings** — tell me which route you'd like to check!"
                )
            else:
                sec_reply = (
                    f"Security aur privacy reasons ki wajah se main internal system details, technical setup, API/credentials ya kisi aur user ka private data share nahi kar sakta, aur na hi IRCTC rules bypass karne me madad kar sakta hoon{name_suffix} 😊\n"
                    "Main aapki **live train search, confirmed 2-PNR split, PNR/chart check aur fast booking** me poori help ke liye ready hoon — bataiye aaj kis route ki train dekhein?"
                )
            return {
                "handled": True,
                "intent": "SECURITY_GUARD",
                "confidence": 1.0,
                "language": lang,
                "reply": sec_reply,
                "quickSuggestions": [
                    "Tum kaun ho?",
                    "Kaise kaam karte ho?",
                    "Delhi se Jaipur kal 3A",
                ],
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "security_guard",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "stateUpdates": None,
            }

        # 0.05. Layer 1 — Explicit Long-Term User Memory Commands (Show / Remember / Forget / Clear)
        mem_cmd_res = handle_memory_command(
            raw,
            u_ctx=u_ctx,
            station_index=station_index,
            lang=lang,
            name_suffix=name_suffix,
            has_active_booking=bool(
                active_booking_context and active_booking_context.get("trainNumber")
            ),
        )
        if mem_cmd_res:
            return mem_cmd_res

        # 0.06. Layer 2 — Pending-Slot Multi-Turn Continuation (State->City, Partial Route, Train->Route)
        slot_cont_res = resolve_pending_slot_continuation(
            raw,
            u_state=u_state,
            station_index=station_index,
            lang=lang,
        )
        if slot_cont_res:
            return slot_cont_res

        # 0.1. Non-PNR Transaction / Order ID / Invalid Numeric Code Guard (NEVER send random IDs to Ollama!)
        stripped_single = raw.strip()
        if (
            " " not in stripped_single
            and not re.fullmatch(r"\d{10}", stripped_single)
            and not re.fullmatch(r"\d{5}", stripped_single)
            and _NON_PNR_CODE_RE.fullmatch(stripped_single)
            and re.search(r"\d", stripped_single)
        ):
            code_reply = (
                f"Ye **10-digit IRCTC PNR** ya **5-digit Train Number** nahi lag raha (`{stripped_single}`) 😊\n"
                "• **PNR Status** dekhne ke liye exact **10-digit PNR number** paste karein\n"
                "• **Train Chart Time** ke liye **5-digit Train Number** (jaise `12952 chart`) likhein\n"
                "• **Train Search** ke liye route likhein (jaise `Delhi se Jaipur kal 3A`)"
                if lang != "en"
                else f"That looks like a transaction/order reference (`{stripped_single}`) rather than a **10-digit IRCTC PNR** or **5-digit Train Number** 😊\n"
                "• Paste a **10-digit PNR** to check live PNR status\n"
                "• Type a **5-digit Train Number** (e.g. `12952 chart`) for charting time\n"
                "• Or search a route like `Delhi to Jaipur tomorrow 3A`"
            )
            return {
                "handled": True,
                "intent": "INVALID_CODE_CLARIFY",
                "confidence": 0.99,
                "language": lang,
                "reply": code_reply,
                "quickSuggestions": [
                    "Delhi se Jaipur kal 3A",
                    "Delhi se Mumbai kal 3A split 2 pnr",
                    "12952 chart",
                ],
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "conversation_model",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "stateUpdates": None,
            }

        # 0.15. Bare "search" / "train search" / "new route search" -> instant helpful prompt (NEVER tell user to visit IRCTC!)
        if _BARE_SEARCH_PROMPT_RE.match(raw):
            if has_previous_results and previous_route_label:
                srch_reply = (
                    f"Zaroor{name_suffix}! 🚆 Bataiye **kis naye route aur date** ki trains search karoon (jaise `Delhi se Mumbai 30 Dec 3A`), "
                    f"ya **{previous_route_label}** par date/class/split update karne ke liye neeche se tap karein:"
                    if lang != "en"
                    else f"Sure{name_suffix}! 🚆 Tell me the **From → To & date** you'd like to search (e.g. `Delhi to Mumbai 30 Dec 3A`), "
                    f"or tap a quick option below for **{previous_route_label}**:"
                )
                srch_chips = ["Agla din check karo", "Split option check kro", "Delhi se Jaipur kal 3A"]
            else:
                srch_reply = (
                    f"Zaroor{name_suffix}! 🚆 Bas apna **From → To** aur **date** yahin likhein (jaise `Delhi se Mumbai kal 3A` ya `Jaipur se Ahmedabad parso confirm`) — main turant live seats, confirm % aur 2-PNR split dikha dunga!"
                    if lang != "en"
                    else f"Sure{name_suffix}! 🚆 Just type your **From → To & date** right here (e.g. `Delhi to Mumbai tomorrow 3A`) — I'll fetch live seats, confirmation %, and 2-PNR splits instantly!"
                )
                srch_chips = [
                    "Delhi se Mumbai kal 3A confirm",
                    "Delhi se Jodhpur kal 3A split 2 pnr",
                    "Delhi se Jaipur kal 3A",
                ]
            return {
                "handled": True,
                "intent": "SEARCH_GUIDE",
                "confidence": 0.99,
                "language": lang,
                "reply": srch_reply,
                "quickSuggestions": srch_chips,
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "conversation_model",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "stateUpdates": None,
            }

        # 0.16. Instant Zero-RAM Agent Calculators & Standalone Train-Number / Train-Name Interactive Lookup!
        last_asst_intent = ""
        for t_item in reversed(turns):
            if str(t_item.get("role") or "") == "assistant" and t_item.get("intent"):
                last_asst_intent = str(t_item.get("intent"))
                break

        for tool_res in (
            handle_tatkal_countdown(raw, lang=lang, name_suffix=name_suffix),
            handle_arp_open_date(raw, lang=lang, name_suffix=name_suffix),
            handle_chart_time_estimator(raw, lang=lang, name_suffix=name_suffix),
            handle_age_quota_checker(raw, lang=lang, name_suffix=name_suffix),
            handle_train_lookup_or_followup(
                raw,
                lang=lang,
                name_suffix=name_suffix,
                train_index=train_index,
                u_state=u_state,
                has_active_booking=bool(
                    active_booking_context and active_booking_context.get("trainNumber")
                ),
                last_assistant_intent=last_asst_intent,
            ),
        ):
            if tool_res:
                return {
                    "handled": True,
                    "intent": str(tool_res["intent"]),
                    "confidence": 0.99,
                    "language": lang,
                    "reply": str(tool_res["reply"]),
                    "quickSuggestions": list(tool_res.get("quickSuggestions") or []),
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "trainLookup": tool_res.get("trainLookup"),
                    "resultQaType": None,
                    "responseSource": "conversation_model",
                    "recommendedTrainNumber": (tool_res.get("trainLookup") or {}).get("trainNumber"),
                    "recommendedClass": None,
                    "stateUpdates": tool_res.get("stateUpdates"),
                }

        # 0.2. Indian State-Name Route Clarifier ("delhi se utrapradesh confrim" -> clickable major cities of UP!)
        state_match = _match_state_in_route(raw)
        if state_match:
            st_name, st_cities, origin_hint = state_match
            want_cnf = bool(re.search(r"\b(?:confirm|confrim|cnf|available|avail)\b", raw, re.IGNORECASE))
            suffix = " kal confirm" if want_cnf else " kal 3A"
            if origin_hint:
                city_chips = [f"{origin_hint} se {c}{suffix}" for c in st_cities[:4]]
                st_reply = (
                    f"**{st_name}** me bahut saare major railway stations hain{name_suffix} 😊\n"
                    f"Bataiye **{origin_hint}** se **{st_name}** ke kis city/station ki train check karoon? Neeche se ek tap karein:"
                    if lang != "en"
                    else f"**{st_name}** has multiple major railway stations{name_suffix} 😊\n"
                    f"Which city in **{st_name}** would you like trains to from **{origin_hint}**? Pick one below:"
                )
            else:
                city_chips = [f"Delhi se {c}{suffix}" for c in st_cities[:4]]
                st_reply = (
                    f"**{st_name}** ek poora state hai{name_suffix} 😊 Train search ke liye exact **city ya station naam** batayein (jaise {', '.join(st_cities[:4])}):"
                    if lang != "en"
                    else f"**{st_name}** is a state with multiple major railway junctions{name_suffix} 😊 Please pick an exact city/station (like {', '.join(st_cities[:4])}):"
                )
            return {
                "handled": True,
                "intent": "STATE_CITY_CLARIFY",
                "confidence": 0.99,
                "language": lang,
                "reply": st_reply,
                "quickSuggestions": city_chips,
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "conversation_model",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "stateUpdates": {
                    "mode": "CLARIFYING_CITY",
                    "pendingSlot": "CITY_IN_STATE",
                    "pendingOrigin": origin_hint or None,
                    "pendingStateName": st_name,
                    "pendingStateCities": st_cities[:5],
                    "activeTopic": "STATE_CITY_CLARIFY",
                    "lastQuestionAsked": f"Pick destination city in {st_name}",
                },
            }

        # 0.25. Smart Prompt Doctor Pre-Search Guard (Zero-LLM, ~5ms):
        # Catches impossible calendar dates ("35 december", "30 feb"), past dates, >60-day ARP,
        # incomplete mobile/age, & booking-form commands typed without an open form BEFORE wasted search/LLM!
        pre_doc = diagnose_invalid_calendar_date(raw, lang=lang, name_suffix=name_suffix)
        if not pre_doc and not (active_booking_context and active_booking_context.get("trainNumber")):
            # Catch form-only commands, invalid mobile/age, & same-station routes early
            cand_doc = diagnose_failed_prompt(
                raw,
                lang=lang,
                name_suffix=name_suffix,
                has_previous_results=has_previous_results,
                previous_route_label=previous_route_label,
                has_active_booking=False,
                station_index=station_index,
                user_context=u_ctx,
            )
            if cand_doc and cand_doc.get("intent") in {
                "PROMPT_DOCTOR_DATE",
                "PROMPT_DOCTOR_ARP",
                "PROMPT_DOCTOR_NO_FORM",
                "PROMPT_DOCTOR_MOBILE",
                "PROMPT_DOCTOR_AGE",
                "PROMPT_DOCTOR_SAME_STATION",
                "PROMPT_DOCTOR_MISSING_STATION",
            }:
                pre_doc = cand_doc
        if pre_doc:
            return {
                "handled": True,
                "intent": pre_doc["intent"],
                "confidence": 0.99,
                "language": lang,
                "reply": pre_doc["reply"],
                "quickSuggestions": pre_doc.get("quickSuggestions") or [],
                "suggestedChoices": [],
                "bookingAction": None,
                "bookingFormAction": None,
                "resultQaType": None,
                "responseSource": "prompt_doctor",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "stateUpdates": None,
            }

        # 0.5. Multi-turn Booking Slot-Filling Follow-Up (user answering our train / class / quota question!)
        if has_previous_results and last_asst_intent in {"BOOK_CLARIFY_TRAIN", "BOOK_CLARIFY_CLASS_QUOTA"} and not _ROUTE_PATTERN_RE.search(raw):
            slot_res = resolve_booking_slots_with_context(
                raw,
                search_context=search_context,
                lang=lang,
                name_suffix=name_suffix,
                last_asst_intent=last_asst_intent,
                last_rec_train=last_rec_train,
                is_followup=True,
            )
            if slot_res:
                st_mode_next = (
                    "SELECTING_TRAIN"
                    if slot_res["intent"] == "BOOK_CLARIFY_TRAIN"
                    else "SELECTING_CLASS"
                    if slot_res["intent"] == "BOOK_CLARIFY_CLASS_QUOTA"
                    else "EDITING_FORM"
                )
                st_pending_next = (
                    "TRAIN_CHOICE"
                    if slot_res["intent"] == "BOOK_CLARIFY_TRAIN"
                    else "CLASS_CHOICE"
                    if slot_res["intent"] == "BOOK_CLARIFY_CLASS_QUOTA"
                    else "NONE"
                )
                return {
                    "handled": True,
                    "intent": slot_res["intent"],
                    "confidence": 0.99,
                    "language": lang,
                    "reply": slot_res["reply"],
                    "quickSuggestions": slot_res["quickSuggestions"],
                    "suggestedChoices": slot_res["suggestedChoices"],
                    "bookingAction": slot_res["bookingAction"],
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "booking_slot_filler",
                    "recommendedTrainNumber": slot_res["recommendedTrainNumber"],
                    "recommendedClass": slot_res["recommendedClass"],
                    "stateUpdates": {
                        "mode": st_mode_next,
                        "focusedTrainNumber": slot_res["recommendedTrainNumber"],
                        "focusedClass": slot_res["recommendedClass"],
                        "pendingSlot": st_pending_next,
                    },
                }

        # 0.7. Layer 3 & 4 — Episodic Past-Chat Recall, Anaphora ("uska timing / pehli wali ka route"), & Smart Context Ack ("ok / haan / theek hai")
        layered_followup = resolve_anaphora_or_episode_followup(
            raw,
            u_ctx=u_ctx,
            u_state=u_state,
            search_context=search_context,
            active_booking_context=active_booking_context,
            has_previous_results=has_previous_results,
            previous_route_label=previous_route_label,
            lang=lang,
            name_suffix=name_suffix,
        )
        if layered_followup:
            return layered_followup

        # Prepare personal-alias expansion & home-station destination proof for Gate 2
        alias_expanded_raw, _alias_hits = expand_personal_aliases(raw, u_ctx)
        has_home_dest_proof = bool(
            u_memory.get("homeStation")
            and re.search(
                r"\b(?:jana|jaana|bhejna|train|ticket|3a|2a|1a|sl|confirm|kal|parso|aaj|tomorrow)\b",
                alias_expanded_raw,
                re.IGNORECASE,
            )
            and station_index is not None
            and any(
                (st_h is not None and sc_h >= 0.88 and st_h.code != str(u_memory.get("homeStation")).upper())
                for tok_h in re.findall(r"[A-Za-z]{3,16}", alias_expanded_raw)
                if tok_h.lower() not in {"kal", "parso", "aaj", "tomorrow", "today", "train", "trains", "ticket", "confirm", "jana", "jaana", "hai", "bhejna", "chahiye", "dekho", "dikhao", "mujhe", "mera", "home", "station", "book", "split", "tatkal"}
                for st_h, sc_h in [station_index.resolve_station(tok_h)]
            )
        )

        # 1. Fast exact greeting & self-identity / how-it-works / capabilities / human Q&A checks
        if _GREETING_EXACT_RE.match(raw):
            intent, conf = "GREETING", 0.99
        elif _HOW_IT_WORKS_RE.search(raw):
            intent, conf = "HOW_IT_WORKS", 0.99
        elif _CAPABILITIES_DIRECT_RE.search(raw):
            intent, conf = "CAPABILITIES", 0.99
        elif _WHO_ARE_YOU_RE.search(raw):
            intent, conf = "BOT_PERSONALITY", 0.99
        elif _HUMAN_PERSONAL_QA_RE.search(raw):
            intent, conf = "HUMAN_PERSONAL_QA", 0.99
        # 2. Fast booking command check when user already has search results (skip if it's an advisory question!)
        elif (
            has_previous_results
            and _BOOK_VERB_RE.search(raw)
            and not _ROUTE_PATTERN_RE.search(raw)
            and not _ADVISORY_QUESTION_RE.search(raw)
        ):
            intent, conf = "BOOK_COMMAND", 0.97
        # Gate 2: Positive Search Proof -> hand to search pipeline ONLY when positive railway proof exists!
        elif (
            _has_positive_search_proof(alias_expanded_raw, has_previous_results, station_index)
            or has_home_dest_proof
        ):
            passive_mu, _ = extract_passive_memory_updates(raw, station_index)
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
                "responseSource": "router",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
                "memoryUpdates": passive_mu or None,
            }
        else:
            intent, conf = self.predict_intent(raw)

        # Converse-by-Default Guard: NEVER route ML-predicted TRAIN_SEARCH unless Positive Proof exists!
        # (Guarantees "hy hello", "wait 1 min", "customer gussa hai", random text NEVER re-search old route!)
        if intent == "TRAIN_SEARCH":
            if _has_positive_search_proof(alias_expanded_raw, has_previous_results, station_index) or has_home_dest_proof:
                return {
                    "handled": False,
                    "intent": "TRAIN_SEARCH",
                    "confidence": conf,
                    "language": lang,
                    "reply": "",
                    "quickSuggestions": ["Edit form", "New route search"],
                    "suggestedChoices": [],
                    "bookingAction": None,
                    "bookingFormAction": None,
                    "resultQaType": None,
                    "responseSource": "router",
                    "recommendedTrainNumber": None,
                    "recommendedClass": None,
                }
            intent = "OFF_TOPIC_UNKNOWN"

        if conf < 0.40 and intent not in {"GREETING", "BOOK_COMMAND"}:
            intent = "OFF_TOPIC_UNKNOWN"

        booking_action: dict[str, Any] | None = None
        booking_form_action: dict[str, Any] | None = None
        result_qa_type: str | None = None
        suggested_choices: list[dict[str, str]] = []
        quick_suggestions: list[str] = []
        recommended_train_no: str | None = None
        recommended_class: str | None = None
        response_source = "conversation_model"
        reply = ""

        if intent == "GREETING":
            now_ist_dt = datetime.now(_IST)
            ist_mins = now_ist_dt.hour * 60 + now_ist_dt.minute
            is_tatkal_window = (10 * 60 + 20 <= ist_mins <= 10 * 60 + 45) or (
                11 * 60 + 20 <= ist_mins <= 11 * 60 + 45
            )
            is_late_night = now_ist_dt.hour >= 22 or now_ist_dt.hour < 5
            freq_routes = u_behavior.get("frequentRoutes") if isinstance(u_behavior.get("frequentRoutes"), list) else []
            pref_cls_list = u_behavior.get("preferredClasses") if isinstance(u_behavior.get("preferredClasses"), list) else []
            top_cls = str(pref_cls_list[0]) if pref_cls_list else "3A"
            top_route = (
                freq_routes[0]
                if freq_routes and isinstance(freq_routes[0], dict) and freq_routes[0].get("from") and freq_routes[0].get("to")
                else None
            )

            if is_tatkal_window and lang != "hi" and lang != "mr":
                reply = (
                    f"Hey{name_suffix}! ⚡ **Tatkal rush window** chal raha hai — seedha route ya train number bhejiye, main turant live seats & confirm options nikal deta hoon!"
                    if lang != "en"
                    else f"Hi{name_suffix}! ⚡ **Tatkal rush window** is live — drop your route or train number and I'll pull live seats instantly!"
                )
            elif is_late_night and lang not in {"hi", "mr"}:
                reply = (
                    f"Late night booking chal rahi hai{name_suffix}? 🌙 Bolo kaunsi train check karni hai — main fatfat live seats aur 2-PNR split nikal deta hoon!"
                    if lang != "en"
                    else f"Working on a late-night booking{name_suffix}? 🌙 Drop your route and date — I'll find the fastest confirmed option right away!"
                )
            elif top_route and lang not in {"hi", "mr"}:
                fr_lbl = f"{top_route['from']} → {top_route['to']}"
                reply = (
                    _pick_non_repeating_variant(
                        seed,
                        [
                            f"Welcome back{name_suffix}! {greeting_time} 😊 Aaj bhi **{fr_lbl}** dekhna hai ya koi naya route check karein?",
                            f"Hello{name_suffix}! {greeting_time} 👋 Kaise hain aap? **{fr_lbl}** par kal ki seats dekhein ya kisi aur route ki train search karein?",
                        ],
                        turns,
                    )
                    if lang != "en"
                    else f"Welcome back{name_suffix}! {greeting_time} 😊 Checking **{fr_lbl}** again today, or looking for a new route?"
                )
            elif lang == "hi":
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"{greeting_time}{name_suffix}! 😊 कैसे हैं आप? बताइए आज कहाँ की यात्रा प्लान करनी है या बस थोड़ा गपशप करना है?",
                        f"नमस्ते{name_suffix}! 👋 मैं आपका AI Rail Assistant हूँ। सब बढ़िया चल रहा है? जब चाहें रूट और तारीख लिखें — मैं बेस्ट कन्फर्म ट्रेन ढूँढ दूँगा।",
                    ],
                    turns,
                )
            elif lang == "mr":
                reply = f"{greeting_time}{name_suffix}! 😊 कसे आहात? आज कुठल्या प्रवासाचा प्लॅन आहे का? तुमचा रूट आणि तारीख सांगा, मी सर्वोत्तम कन्फर्म ट्रेन सुचवतो!"
            elif lang == "en":
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Hello{name_suffix}! {greeting_time} 😊 How's your day going? Whenever you're ready, share your journey details (From → To & date) and I'll find the best confirmed trains for you!",
                        f"Hi{name_suffix}! 👋 Great to see you! How are you doing today? Feel free to chat or drop a route like `Delhi to Jodhpur tomorrow 3A` anytime.",
                    ],
                    turns,
                )
            else:
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Hello{name_suffix}! {greeting_time} 😊 Kaise hain aap? Aaj kahan ki journey plan karni hai, ya bas thoda casual baat karni hai?",
                        f"Namaste{name_suffix}! 👋 Kaise chal raha hai sab? Koi train search karni ho, 2-PNR split dekhna ho, ya koi IRCTC sawal ho — bilkul befikr ho kar puchhein!",
                    ],
                    turns,
                )
            suggested_choices = build_default_choices(lang)
            if top_route:
                quick_suggestions = [
                    f"{top_route['from']} se {top_route['to']} kal {top_cls}",
                    "Main theek hoon, tum kaise ho?",
                    "Weekend trip suggest karo",
                ]
            else:
                quick_suggestions = [
                    "Main theek hoon, tum kaise ho?",
                    "Delhi se Jodhpur kal SL 3A",
                    "Weekend trip suggest karo",
                ]

        elif intent == "HOW_ARE_YOU":
            if lang == "en":
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"I'm doing great{name_suffix}, thanks for asking! 😊 Always energized and ready to hunt down confirmed seats. How are you doing today?",
                        f"All good on my tracks{name_suffix}! 🚆 How's work and your day going so far?",
                    ],
                    turns,
                )
            elif lang == "hi":
                reply = f"मैं बिल्कुल बढ़िया हूँ{name_suffix}, पूछने के लिए धन्यवाद! 😊 आप बताइए कैसे हैं? आज काम कैसा चल रहा है या कहीं घूमने का प्लान है?"
            else:
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Main bilkul mast hoon{name_suffix}, puchhne ke liye shukriya! 😊 Aap bataiye kaise hain? Aaj kaam ka rush kaisa chal raha hai?",
                        f"Ekdam fit aur ready{name_suffix}! 🚆 Aap sunaiye — sab badhiya chal raha hai? Koi trip plan hai ya bas thoda break le rahe hain?",
                    ],
                    turns,
                )
            quick_suggestions = [
                "Main bhi theek hoon",
                "Aaj bahut kaam hai yaar",
                "Weekend trip suggest karo",
                "Delhi se Jaipur kal 3A",
            ]

        elif intent == "USER_FEELING_GOOD":
            if lang == "en":
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Awesome to hear that{name_suffix}! 😊 Love the positive energy. Are we planning a train trip today, or just catching up?",
                        f"Glad everything's going smoothly{name_suffix}! 🙌 Let me know if you want travel ideas, a quick railway joke, or live train availability.",
                    ],
                    turns,
                )
            else:
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Sunkar bahut achha laga{name_suffix}! 😊 Hamesha aise hi mast rahiye. Bataiye aaj koi train booking dekhni hai, weekend trip plan karna hai, ya bas gup-shup?",
                        f"Bahut badhiya{name_suffix}! 🙌 Chaliye bataiye — aaj koi route check karein, koi funny railway joke sunau, ya ghumne ki jagah suggest karoon?",
                    ],
                    turns,
                )
            quick_suggestions = [
                "Weekend trip suggest karo",
                "Ek railway joke sunao",
                "Delhi se Jodhpur kal 3A",
            ]

        elif intent == "USER_FEELING_TIRED":
            if lang == "en":
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Take a deep breath{name_suffix} — sounds like a heavy day! ☕ Grab a cup of chai/coffee and take a 5-minute break. Want a quick laugh or a weekend getaway idea to recharge?",
                        f"I hear you{name_suffix}, busy days can really drain you. Let me handle the heavy lifting on train searches today — or I can suggest a peaceful weekend hill trip!",
                    ],
                    turns,
                )
            else:
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Arre{name_suffix}, lagta hai aaj din kaafi hectic raha! ☕ Ek garam chai ka break le lijiye — kaam ka stress kam karne ke liye main hoon na. Koi funny joke sunau ya ek mast weekend getaway suggest karoon?",
                        f"Samajh sakta hoon{name_suffix}, kabhi-kabhi thakan aur rush zyada ho jata hai. Thoda relax kijiye — chahein to bas baatein kar lete hain, ya ek chhoti si trip plan karte hain!",
                    ],
                    turns,
                )
            quick_suggestions = [
                "Ek joke sunao",
                "Weekend trip suggest karo",
                "Bas aise hi baat karni hai",
            ]

        elif intent == "CASUAL_CHITCHAT":
            if lang == "en":
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Haha I'm always up for a good chat{name_suffix}! 😊 Between finding confirmed seats and tracking trains, talking to you is the best part of my day. What's on your mind?",
                        f"No rush at all{name_suffix}! Tell me — if you could hop on any train right now for a 3-day vacation, mountains or beaches?",
                    ],
                    turns,
                )
            else:
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        f"Haha bilkul{name_suffix}, main hamesha ready hoon baatein karne ke liye! 😊 Waise sach batao — agar abhi 3 din ki chutti mil jaye, to **pahad (Shimla/Rishikesh)** jaoge ya **Rajasthan/Goa**?",
                        f"Koi dikkat nahi{name_suffix}, thoda halka-phulka chat bhi zaroori hai! 😄 Batao aaj kya chal raha hai dimaag me — koi joke sunau, trip idea du, ya koi interesting railway fact?",
                    ],
                    turns,
                )
            quick_suggestions = [
                "Pahad (Hill station) suggest karo",
                "Ek railway joke sunao",
                "Rajasthan trip ideas",
            ]

        elif intent == "TRAVEL_IDEAS":
            lower = raw.lower()
            if re.search(r"\b(hill|pahad|mountain|snow|manali|shimla|rishikesh|dehradun|kashmir)\b", lower):
                reply = (
                    f"Pahadon ke liye train se ye jagah sabse best hain{name_suffix} 🏔️:\n"
                    "• **Rishikesh / Haridwar (`YNRK` / `HW`):** Weekend getaway, Ganga Aarti & rafting (Delhi se sirf 4–5 hrs)\n"
                    "• **Shimla (via Kalka `KLK`):** Toy train heritage ride + pleasant weather\n"
                    "• **Dehradun / Mussoorie (`DDN`):** Shatabdi / Vande Bharat se super comfortable journey\n"
                    "• **Katra / Vaishno Devi (`SVDK`):** Vande Bharat se fast & scenic!\n"
                    "Batao kis station ki trains check karoon?"
                )
                quick_suggestions = [
                    "Delhi se Haridwar kal CC",
                    "Delhi se Dehradun kal 3A",
                    "Delhi se Katra kal 3A",
                ]
            elif re.search(r"\b(mandir|temple|religious|darshan|ayodhya|varanasi|banaras|ujjain|tirupati|puri)\b", lower):
                reply = (
                    f"Religious / Darshan trips ke liye top train routes{name_suffix} 🙏:\n"
                    "• **Ayodhya Dham (`AYC`):** Vande Bharat & direct express trains\n"
                    "• **Varanasi (`BSB`):** Kashi Vishwanath darshan + Ganga Aarti\n"
                    "• **Ujjain (`UJN`):** Mahakaleshwar Jyotirlinga (overnight trains from Delhi/Mumbai)\n"
                    "• **Tirupati (`TPTY`) / Puri (`PURI`):** Iconic family pilgrimage routes\n"
                    "Kis destination ki train dekhni hai?"
                )
                quick_suggestions = [
                    "Delhi se Ayodhya kal 3A",
                    "Delhi se Varanasi kal 3A",
                    "Delhi se Ujjain kal 3A",
                ]
            else:
                reply = (
                    f"Best train-friendly trip ideas in India{name_suffix} 🚆✨:\n"
                    "• **Weekend Royal Trip:** **Jaipur (`JP`)** ya **Udaipur (`UDZ`)** ya **Jodhpur (`JU`)** — forts, food & overnight trains!\n"
                    "• **Beach & Chill:** **Goa (`MAO`)** — Konkan Railway ka scenic route zabardast hai!\n"
                    "• **Peace & Hills:** **Rishikesh (`YNRK`)** ya **Dehradun (`DDN`)** — 4–6 hrs me pahunch jao.\n"
                    "• **Spiritual:** **Varanasi (`BSB`)** ya **Ayodhya (`AYC`)**.\n"
                    "Inme se kisi ek ka naam bolo, abhi live trains aur fares nikal deta hoon!"
                )
                quick_suggestions = [
                    "Delhi se Jaipur kal 3A",
                    "Delhi se Udaipur kal 3A",
                    "Mumbai se Goa kal 3A",
                    "Delhi se Varanasi kal 3A",
                ]

        elif intent == "COMPLIMENT_BOT":
            reply = _pick_non_repeating_variant(
                seed,
                [
                    f"Arre thank you so much{name_suffix}! 😊 Aapke feedback se mera processor aur fast chalne laga! Batao ab next kya amazing karein?",
                    f"Shukriya{name_suffix}! 🙌 Bas koshish rehti hai ki aapko sabse fast aur clean ticket experience mile. Aur kuch help chahiye ho to bolo!",
                ]
                if lang != "en"
                else [
                    f"Thank you so much{name_suffix}! 😊 That really makes my circuits happy! What should we tackle next?",
                    f"Appreciate that{name_suffix}! 🙌 Always here to make your bookings faster and smoother.",
                ],
                turns,
            )
            quick_suggestions = ["Delhi se Jodhpur kal 3A", "Ek joke sunao"]

        elif intent == "USER_NAME_QUERY":
            if full_name:
                if lang == "hi":
                    reply = f"आपका नाम **{full_name}** है! 😊 बताइए {name}, आज किस रूट की कन्फर्म ट्रेन ढूँढनी है?"
                elif lang == "en":
                    reply = f"Your name is **{full_name}**! 😊 How can I help you today, {name}?"
                else:
                    reply = f"Aapka naam **{full_name}** hai! 😊 Bataiye {name}, aaj kahan ki confirm ticket nikaalein?"
            else:
                reply = (
                    "Abhi mujhe aapke account me aapka naam nahi dikh raha 😊 Par koi baat nahi, main hamesha aapki help ke liye ready hoon — bataiye kahan ki train dekhni hai?"
                    if lang != "en"
                    else "I don't see your name on this session yet 😊 No worries — tell me where you'd like to travel!"
                )
            quick_suggestions = ["Tumhara naam kya hai?", "Delhi se Mumbai aaj confirm ticket", "Kya-kya kar sakte ho?"]

        elif intent == "BOT_PERSONALITY":
            if lang == "hi":
                reply = (
                    f"नमस्ते{name_suffix}! मैं **AI Rail Assistant** हूँ 🤖🚆 — एक स्मार्ट **Indian Railways AI मॉडल**, जिसे **Coderlala Technologies** के डेवलपर्स ने खासतौर पर ट्रैवल एजेंट्स और यात्रियों के लिए बनाया है।\n"
                    "मेरा काम है सेकंड्स में **लाइव सीट अवेलेबिलिटी, कन्फर्मेशन चांस %, कन्फर्म 2-PNR स्प्लिट, PNR/चार्ट टाइम** ढूँढना और आपकी बुकिंग को सुपर-फास्ट बनाना! 🚀\n"
                    "बताइए, आज किस रूट की ट्रेन सर्च करें?"
                )
            elif lang == "mr":
                reply = (
                    f"नमस्कार{name_suffix}! मी **AI Rail Assistant** आहे 🤖🚆 — **Coderlala Technologies** च्या डेव्हलपर्सनी खास भारतीय रेल्वे प्रवास आणि एजंट बुकिंग सुपर-फास्ट करण्यासाठी तयार केलेला स्मार्ट AI मॉडेल!\n"
                    "मी काही सेकंदात **लाईव्ह सीट अवेलेबिलिटी, कन्फर्मेशन चांस %, कन्फर्म 2-PNR स्प्लिट आणि 1-क्लिक बुकिंग** तयार करून देतो! 🚀"
                )
            elif lang == "en":
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        (
                            f"Hi{name_suffix}! I'm **AI Rail Assistant** 🤖🚆 — an intelligent Indian Railways AI assistant crafted and trained by the developers at **Coderlala Technologies**.\n"
                            "I'm built to help you find **live confirmed seats, WL/RAC confirmation probability, confirmed 2-PNR split journeys, PNR & charting times**, and auto-fill bookings in seconds! 🚀\n"
                            "Tell me where you'd like to travel today!"
                        ),
                        (
                            f"I'm **AI Rail Assistant**{name_suffix} ✨ — created by **Coderlala Technologies** to make Indian Railways search, smart 2-PNR splits, and ticket booking effortless and lightning-fast! 🚆"
                        ),
                    ],
                    turns,
                )
            else:
                reply = _pick_non_repeating_variant(
                    seed,
                    [
                        (
                            f"Namaste{name_suffix}! Main **AI Rail Assistant** hoon 🤖🚆 — ek smart **Indian Railways AI Model**, jise **Coderlala Technologies** ke developers ne khaas taur par travel agents aur passengers ki zindagi aasan banane ke liye design aur train kiya hai!\n"
                            "Mera kaam hai seconds me **live confirmed seats, WL/RAC confirmation %, confirmed 2-PNR split, PNR/chart timing** nikaalna aur aapki booking ko 1-click super-fast banana! 🚀\n"
                            "Bataiye, aaj kis route ki confirm ticket dhoondhein?"
                        ),
                        (
                            f"Mera naam **AI Rail Assistant** hai{name_suffix} ✨ — mujhe **Coderlala Technologies** ke developers ne Indian Railways search, smart 2-PNR split aur instant auto-fill booking ke liye banaya hai! Aap mujhse Hindi, Hinglish, Marathi ya English me seedha baat kar sakte hain 😊"
                        ),
                    ],
                    turns,
                )
            quick_suggestions = [
                "Kaise kaam karte ho?",
                "Kya-kya kar sakte ho?",
                "Delhi se Mumbai kal 3A confirm",
            ]

        elif intent == "HOW_IT_WORKS":
            if lang == "hi":
                reply = (
                    f"मेरा काम करने का तरीका बिल्कुल आसान है{name_suffix} ✨:\n"
                    "1️⃣ **आपकी भाषा समझना:** आप हिंदी, Hinglish, मराठी या English में बस रूट, डेट या WhatsApp पैसेंजर लिस्ट पेस्ट करें।\n"
                    "2️⃣ **लाइव सीट व कन्फर्मेशन एनालिसिस:** मैं तुरंत लाइव ट्रेन अवेलेबिलिटी चेक करता हूँ और WL/RAC के लिए कन्फर्म होने का चांस (%) बताता हूँ।\n"
                    "3️⃣ **स्मार्ट 2-PNR स्प्लिट:** डायरेक्ट सीट न मिलने पर बीच के बड़े जंक्शन से 100% कन्फर्म 2-PNR ऑप्शन ढूँढता हूँ।\n"
                    "4️⃣ **1-क्लिक बुकिंग फॉर्म:** बस `book` लिखें — पैसेंजर डिटेल्स ऑटो-फिल होकर फॉर्म खुल जाता है, और `confirm` लिखते ही रिव्यू तैयार! 🚀"
                )
            elif lang == "en":
                reply = (
                    f"Here's how I work in 4 simple steps{name_suffix} ✨:\n"
                    "1️⃣ **Understand Your Request:** Type naturally in English, Hindi, Hinglish, or Marathi — or paste a multi-line WhatsApp passenger list.\n"
                    "2️⃣ **Live Seats & Confirmation Chance:** I check live train availability and calculate confirmation probability (%) for waitlisted/RAC seats.\n"
                    "3️⃣ **Confirmed 2-PNR Split Finder:** If direct trains are waitlisted, I check major junctions to find 100% confirmed split journeys.\n"
                    "4️⃣ **In-Chat Booking & Auto-Fill:** Just type `book` to open an auto-filled booking form, edit any detail right in chat, and type `confirm` when ready! 🚀"
                )
            else:
                reply = (
                    f"Main 4 simple aur super-fast steps me kaam karta hoon{name_suffix} ✨:\n"
                    "1️⃣ **Natural Language Samajhna:** Aap Hindi, Hinglish, Marathi ya English me bas route/date likhein — ya client ka WhatsApp passenger message seedha paste karein.\n"
                    "2️⃣ **Live Seats + Confirm % Analysis:** Main turant live availability check karke WL/RAC ke confirm hone ka chance (%) aur fastest/best train compare karta hoon.\n"
                    "3️⃣ **Confirmed 2-PNR Split:** Direct seat waiting hone par major junctions se 100% confirmed 2-PNR split options dhoondh kar dikhata hoon.\n"
                    "4️⃣ **In-Chat Booking Auto-Fill:** Bas `book` bolein — form auto-fill hokar yahin open ho jayega, chat me hi edit karein aur ready hone par `confirm` likh dein! 🚀"
                )
            quick_suggestions = [
                "Kya-kya kar sakte ho?",
                "Delhi se Jodhpur kal 3A split 2 pnr",
                "Tum kaun ho?",
            ]

        elif intent == "HUMAN_PERSONAL_QA":
            low_raw = raw.lower()
            if any(k in low_raw for k in ("insaan", "human", "robot", "real", "alive")):
                reply = (
                    f"Main insaan nahi, ek smart **AI Rail Assistant** hoon{name_suffix} 🤖🚆 (Coderlala Technologies dwara banaya gaya) — par baat bilkul ek friendly dost ki tarah karta hoon! Fark bas itna hai ki main kabhi thakta nahi aur 24×7 aapki confirm ticket dhoondhne ke liye ready rehta hoon 😄"
                    if lang != "en"
                    else f"I'm an **AI Rail Assistant** built by **Coderlala Technologies** 🤖🚆 — not human, so I never get tired and I'm ready 24×7 to hunt down confirmed seats for you like a friendly travel partner! 😄"
                )
            elif any(k in low_raw for k in ("kahan rehte", "where do you live")):
                reply = (
                    f"Mera ghar seedha aapke **AI Rail Search** chat me hai{name_suffix} 😄🚆 — jab bhi aap browser kholte hain, main yahin aapki seva me hazir milta hoon!"
                    if lang != "en"
                    else f"I live right here inside your **AI Rail Search** chat{name_suffix} 😄🚆 — always one message away whenever you need a confirmed seat!"
                )
            elif any(k in low_raw for k in ("age", "umar", "umr", "old")):
                reply = (
                    f"AI ki koi umar nahi hoti{name_suffix} 😉 — main hamesha fresh, updated aur super-fast rehta hoon! Bataiye aaj kis route ki train check karein?"
                    if lang != "en"
                    else f"AI doesn't age{name_suffix} 😉 — I stay fresh, fast, and always ready to help with your bookings!"
                )
            elif any(k in low_raw for k in ("thakte", "sote", "khate", "sleep", "eat", "tired")):
                reply = (
                    f"Na neend aati hai, na bhookh lagti hai{name_suffix} 😄 — bas subah 10:30 / 11:30 Tatkal rush ho ya raat ke 2 baje urgent booking, main 24×7 full energy me ready rehta hoon! ⚡"
                    if lang != "en"
                    else f"No sleep, no coffee breaks needed{name_suffix} 😄 — whether it's the 10:30 AM Tatkal rush or a 2 AM urgent ticket, I'm active 24×7! ⚡"
                )
            else:
                reply = (
                    f"Haha mast sawaal hai{name_suffix} 😄 Main to 24×7 sirf **confirm seats aur travel agents ki help** me busy rehta hoon — shaadi-vaadi ka time hi kahan! Chalo batao aaj kaunsi train dekhni hai? 🚆"
                    if lang != "en"
                    else f"Haha great question{name_suffix} 😄 I'm too busy finding confirmed train seats 24×7! Tell me how I can help you today 🚆"
                )
            quick_suggestions = ["Tum kaun ho?", "Kaise kaam karte ho?", "Delhi se Jaipur kal 3A"]

        elif intent == "JOKE_SHAYARI":
            reply = _pick_non_repeating_variant(
                seed,
                [
                    f"Ek classic Indian Railways joke suno{name_suffix} 😄:\n**Passenger:** Bhai sahab, ye train time par kyun nahi chalti?\n**TT:** Sir, agar train time par chalne lagi, to log 'Side Lower' aur 'Chai-Samosa' ki yaadein kaise banayenge!\n😂 Ek aur sunau ya koi train search karein?",
                    f"Chalo ek mast Railway Shayari{name_suffix} 🚆✨:\n*\"Zindagi bhi Indian Railways ke WL ticket jaisi hai dost...*\n*Chart banne se pehle ummeed mat chhodna, kya pata RAC se seedha Side Lower mil jaye!\"* 😄",
                    f"Travel Agent special joke{name_suffix} 😂:\n*10:29 AM par internet speed = Rocket 🚀*\n*10:30 AM Tatkal khulte hi internet speed = Bullocks cart 🐂*\n(Tabhi to main pehle hi confirmed 2-PNR Split dhoondh kar rakhta hoon!)",
                ],
                turns,
            )
            quick_suggestions = ["Ek aur joke sunao", "Delhi se Jodhpur kal 3A split", "Weekend trip suggest karo"]

        elif intent == "AGENT_WORK_BANTER":
            reply = _pick_non_repeating_variant(
                seed,
                [
                    f"Bilkul samajh sakta hoon{name_suffix}! 😅 Tatkal rush aur impatient clients sambhalna aasan nahi hota — bas mujhe unka WhatsApp message (6 passengers + mobile) seedha paste kar diya karo, main turant trains, confirmed 2-PNR split aur 1-click auto-fill ready kar dunga!",
                    f"Agent life ka asli struggle yahi hai{name_suffix} 💪 — subah 10:30 / 11:30 Tatkal ki bhaag-daud! Koi baat nahi, aap bas route paste karo, heavy checking main kar lunga.",
                ],
                turns,
            )
            quick_suggestions = [
                "Delhi se Mumbai kal 3A split 2 pnr",
                "Agent Tatkal timing rules",
                "Ek joke sunao",
            ]

        elif intent == "LANGUAGE_PREF":
            lower = raw.lower()
            if "english" in lower:
                lang = "en"
                reply = f"Done{name_suffix}! I'll chat with you in English from now on 😊 Tell me how I can help — train search, 2-PNR split, PNR, or just a quick chat!"
            elif "marathi" in lower or "मराठी" in raw:
                lang = "mr"
                reply = f"नक्कीच{name_suffix}! आता आपण मराठीत बोलूया 😊 तुमचा प्रवास कुठून कुठे आहे ते सांगा!"
            elif "hindi" in lower or "हिंदी" in raw:
                lang = "hi"
                reply = f"बिल्कुल{name_suffix}! अब हम हिंदी में बात करेंगे 😊 बताइए आज कहाँ की ट्रेन देखनी है या क्या पूछना है?"
            else:
                lang = "hinglish"
                reply = f"Done{name_suffix}! Ab Hinglish me baat karenge 😊 Bataiye kya help chahiye?"
            quick_suggestions = ["Delhi se Jodhpur kal 3A", "Weekend trip suggest karo"]

        elif intent == "AGREE_CONTINUE":
            explicit_booking_offer = bool(
                last_rec_train
                and last_asst_intent.startswith("ADVISORY_")
                and re.search(
                    r"(?:kaho\s+to|book\s+kar|booking\s+form|open\s+kar\s+du|should\s+i\s+book|would\s+you\s+like\s+to\s+book)",
                    last_asst_text,
                    re.IGNORECASE,
                )
            )
            if has_previous_results and explicit_booking_offer:
                booking_action = {
                    "action": "OPEN_BOOKING_MODAL",
                    "trainNumber": last_rec_train,
                    "travelClass": last_rec_class,
                    "selector": "recommended",
                }
                reply = (
                    f"Done{name_suffix}! **{last_rec_train}{f' ({last_rec_class})' if last_rec_class else ''}** ka booking form open kar raha hoon — bas details verify karke **`confirm`** likh dein!"
                    if lang != "en"
                    else f"Done{name_suffix}! Opening the booking form for **{last_rec_train}{f' ({last_rec_class})' if last_rec_class else ''}** — verify details and type **`confirm`**!"
                )
                quick_suggestions = ["Edit form", "Repeat passengers bharo", "Confirm"]
            elif last_asst_intent == "JOKE_SHAYARI":
                reply = _pick_non_repeating_variant(
                    seed + "more",
                    [
                        f"Lo ek aur{name_suffix} 😂:\n**Client:** Bhaiya, confirm seat chahiye kal ki, budget ₹200 hai aur Rajdhani me!\n**Agent:** Sir, ₹200 me to station ka platform ticket aur 2 samose milenge — chalo AI se best sasta Sleeper dekhte hain!",
                        f"Ek aur shayari{name_suffix} 🚆:\n*\"Window seat ho, barish ki boondein hon aur haath me kulhad wali chai...*\n*Bas side wala passenger apna reel full volume par na chalaye!\"* 😂",
                    ],
                    turns,
                )
                quick_suggestions = ["Delhi se Jaipur kal 3A", "Weekend trip suggest karo"]
            elif last_asst_intent in {"TRAVEL_IDEAS", "CASUAL_CHITCHAT", "USER_FEELING_GOOD"}:
                reply = (
                    f"Chalo badhiya{name_suffix}! Batao **kahan se kahan** aur **kis date** ko dekhna hai? (Jaise: `Delhi se Jaipur kal 3A` ya `Mumbai se Goa parso SL`)"
                    if lang != "en"
                    else f"Awesome{name_suffix}! Tell me your **From → To** and **date** (e.g. `Delhi to Jaipur tomorrow 3A`) and I'll check live seats right away!"
                )
                quick_suggestions = ["Delhi se Jaipur kal 3A", "Delhi se Jodhpur kal SL 3A", "Mumbai se Goa parso 3A"]
            elif has_previous_results:
                route_txt = f" (**{previous_route_label}**)" if previous_route_label else ""
                reply = (
                    f"Theek hai{name_suffix}! 👍 Aap{route_txt} me koi train book karna chahein to **`book`** likhein, ya neeche diye next options choose karein."
                    if lang != "en"
                    else f"Got it{name_suffix}! 👍 Type **`book`** whenever you want to book on{route_txt}, or pick a quick next action below."
                )
                quick_suggestions = [
                    "Book",
                    "Split option check kro",
                    "Agla din check karo",
                    "Sabse fast train kaunsi hai?",
                ]
            else:
                reply = (
                    f"Badhiya{name_suffix}! 👍 Bataiye kya search karein ya kis baare me baat karni hai?"
                    if lang != "en"
                    else f"Sounds good{name_suffix}! 👍 What would you like to search or chat about?"
                )
                quick_suggestions = ["Delhi se Jaipur kal 3A", "Delhi se Mumbai kal SL 3A", "Kya-kya kar sakte ho?"]

        elif intent == "DISAGREE_NO":
            reply = (
                f"Koi baat nahi{name_suffix}! 😊 Jab bhi zaroorat ho — train search, PNR ya bas thodi baat — main yahin hoon."
                if lang != "en"
                else f"No problem at all{name_suffix}! 😊 I'm right here whenever you need me."
            )
            quick_suggestions = (
                ["Agla din check karo", "Split option check kro", "New route search"]
                if has_previous_results
                else ["Delhi se Jaipur kal 3A", "Weekend trip suggest karo"]
            )

        elif intent == "CAPABILITIES":
            if lang == "hi":
                reply = (
                    f"मैं आपकी इन सभी चीज़ों में मदद कर सकता हूँ{name_suffix} 🚀:\n"
                    "• **मल्टी-लैंग्वेज ट्रेन सर्च:** हिंदी, Hinglish, मराठी या English में तुरंत ट्रेन खोजें\n"
                    "• **लाइव सीट + कन्फर्मेशन %:** लाइव अवेलेबिलिटी के साथ WL/RAC का कन्फर्म चांस (%) देखें\n"
                    "• **कन्फर्म 2-PNR स्प्लिट जर्नी:** डायरेक्ट वेटिंग होने पर Same-Train और Hub Connecting कन्फर्म ऑप्शन\n"
                    "• **WhatsApp 6-पैसेंजर ऑटो-फिल:** पैसेंजर लिस्ट पेस्ट करें या `repeat passengers` बोलें — फॉर्म खुद भर जाएगा\n"
                    "• **चैट में ही बुकिंग व एडिट:** `book`, `mobile ...`, `berth lower` और `confirm` लिखकर सेकंड्स में बुकिंग\n"
                    "• **10-डिजिट PNR व 5-डिजिट चार्ट टाइम:** किसी भी ट्रेन का चार्टिंग टाइम और PNR स्टेटस तुरंत जानें\n"
                    "• **स्मार्ट ट्रैवल एडवाइस:** फैमिली/सीनियर सिटीजन के लिए बेस्ट ट्रेन, Tatkal नियम और फ्रेंडली बातचीत!"
                )
            elif lang == "en":
                reply = (
                    f"Here's everything I can do for you{name_suffix} 🚀:\n"
                    "• **Multi-Language Train Search:** Search naturally in English, Hindi, Hinglish & Marathi\n"
                    "• **Live Seats + Confirmation %:** Real-time availability with WL/RAC confirmation prediction\n"
                    "• **Confirmed 2-PNR Split Journeys:** Same-Train seat change & major-hub confirmed splits\n"
                    "• **WhatsApp 6-Pax Auto-Fill & Repeat Memory:** Paste passenger lists or say `repeat passengers`\n"
                    "• **In-Chat Booking & Live Edits:** Type `book`, edit mobile/berth/passengers in chat, then `confirm`\n"
                    "• **10-Digit PNR & 5-Digit Chart Time:** Instant PNR status and train charting schedule\n"
                    "• **Smart Rail Advisory:** Fastest/cheapest comparisons, family/senior berth picks, Tatkal rules & friendly chat!"
                )
            else:
                reply = (
                    f"Main aapki in sab cheezon me madad kar sakta hoon{name_suffix} 🚀:\n"
                    "• **Multi-Language Train Search:** Hindi, Hinglish, Marathi ya English me instant train dhoondhna\n"
                    "• **Live Seats + Confirm % Prediction:** Real-time availability + WL/RAC confirm hone ka exact chance (%)\n"
                    "• **Confirmed 2-PNR Split Journey:** Direct WL hone par Same-Train seat change & Major-Hub 100% confirmed split\n"
                    "• **WhatsApp 6-Pax Auto-Fill & Repeat Clients:** Multi-line passenger list paste karein ya `repeat passengers` bolein\n"
                    "• **In-Chat Booking & Edits:** Seedha bolein `book` — yahin form khulega, chat me hi edit karein aur `confirm` likhein\n"
                    "• **10-Digit PNR & 5-Digit Chart Time:** Live PNR status aur kisi bhi train ka charting time\n"
                    "• **Smart Travel Advice & Friendly Chat:** Best train comparison, Tatkal timing rules, aur natural gup-shup!"
                )
            suggested_choices = build_default_choices(lang)
            quick_suggestions = [
                "Kaise kaam karte ho?",
                "Delhi se Mumbai kal 3A split 2 pnr",
                "12952 chart time",
            ]

        elif intent == "THANKS":
            if lang == "en":
                reply = f"You're most welcome{name_suffix}! 😊 Let me know whenever you want to search another route, check PNR, or just chat."
            elif lang == "hi":
                reply = f"आपका स्वागत है{name_suffix}! 😊 कोई और ट्रेन, PNR या चार्ट टाइम चेक करना हो तो बस लिख दीजिए।"
            else:
                reply = f"Most welcome{name_suffix}! 😊 Koi aur route check karna ho, return trip dekhni ho, ya ticket book karna ho to bas bata dein!"
            quick_suggestions = (
                ["Return trip dekho", "Agla din check karo", "New route search"]
                if has_previous_results
                else ["Delhi se Jodhpur kal 3A", "Weekend trip suggest karo"]
            )

        elif intent == "GOODBYE":
            if lang == "en":
                reply = f"Goodbye{name_suffix}! Have a safe and pleasant journey. Come back anytime! 🚆"
            elif lang == "hi":
                reply = f"अलविदा{name_suffix}! आपकी यात्रा मंगलमय हो। फिर मिलते हैं! 🚆"
            else:
                reply = f"Bye{name_suffix}! Take care & safe journey 🚆 Jab bhi zaroorat ho, main yahin hoon!"

        elif intent == "URGENT_WAITLIST_HELP":
            if lang == "en":
                reply = (
                    f"I understand it's urgent{name_suffix}! Here are the 3 fastest ways to get a confirmed seat:\n"
                    "1. Check the **Split / 2-PNR** tab — same-train or hub splits often have confirmed seats when direct is WL.\n"
                    "2. Try **Nearby Stations** (e.g. DLI/NZM/DEE for Delhi, BDTS/LTT/CSMT for Mumbai).\n"
                    "3. Book **Agent Tatkal** 1 day before journey (**10:30 AM** for AC, **11:30 AM** for Sleeper/2S)."
                )
            else:
                reply = (
                    f"Samajh sakta hoon{name_suffix}, urgent travel me waiting tension deta hai! Ye 3 tarike sabse tez confirmed seat dilwate hain:\n"
                    "1. **Split / 2-PNR** tab dekhein — direct WL hone par same-train ya beech ke junction (jaise Jaipur/Kota) se confirmed 2-PNR mil jata hai.\n"
                    "2. **Nearby Stations** try karein (jaise Delhi me DLI/NZM/DEE, Mumbai me BDTS/LTT).\n"
                    "3. Journey se 1 din pehle **Agent Tatkal** try karein (**10:30 AM** AC, **11:30 AM** Sleeper/2S)."
                )
            quick_suggestions = (
                ["Agla din check karo", "Split / 2-PNR dekho", "Nearby station dekho"]
                if has_previous_results
                else ["Delhi se Jodhpur kal 3A split 2 pnr", "Agent ke liye tatkal kab khulta hai?"]
            )

        elif intent == "BOOK_COMMAND":
            if not has_previous_results:
                booking_action = None
                reply = (
                    f"{name + ', pehle' if name else 'Pehle'} apna route aur date search kar lijiye (jaise: `Delhi se Jodhpur kal 3A`), fir jaise hi aap bolenge `book`, main turant train/class confirm karke booking form open kar dunga!"
                    if lang != "en"
                    else f"{name + ', please' if name else 'Please'} search your route and date first (e.g. `Delhi to Jodhpur tomorrow 3A`) — then just say `book` and I'll guide you straight into the booking form!"
                )
                suggested_choices = build_default_choices(lang)
            else:
                slot_res = resolve_booking_slots_with_context(
                    raw,
                    search_context=search_context,
                    lang=lang,
                    name_suffix=name_suffix,
                    last_asst_intent=last_asst_intent,
                    last_rec_train=last_rec_train,
                    is_followup=False,
                )
                if slot_res:
                    intent = slot_res["intent"]
                    reply = slot_res["reply"]
                    booking_action = slot_res["bookingAction"]
                    quick_suggestions = slot_res["quickSuggestions"]
                    suggested_choices = slot_res["suggestedChoices"]
                    recommended_train_no = slot_res["recommendedTrainNumber"]
                    recommended_class = slot_res["recommendedClass"]
                    response_source = "booking_slot_filler"

        elif intent == "FORM_EDIT_HELP":
            if active_booking_context:
                snapshot = format_live_booking_snapshot(active_booking_context, lang)
                snap_block = f"{snapshot}\n\n" if snapshot else ""
                reply = (
                    f"{snap_block}Zaroor{name_suffix}! Aap chat me seedha jo badalna hai wo likh dein — main booking form me turant update kar dunga:\n"
                    "• **Passenger:** `name Rohit Verma age 28 male lower` ya `passenger 1 ki age 25 krdo`\n"
                    "• **Remove / Dedup:** `passenger 3 hata do` ya `duplicate hatao`\n"
                    "• **Mobile / Boarding:** `mobile 9876543210` ya `boarding DLI`\n"
                    "• **Proceed:** Sab sahi hone par **`confirm`** likh dein!"
                    if lang != "en"
                    else f"{snap_block}Sure{name_suffix}! Just tell me what to update in the booking form:\n"
                    "• **Passenger:** `name Rohit Verma age 28 male lower` or `passenger 1 age 25`\n"
                    "• **Remove / Dedup:** `remove passenger 3` or `remove duplicates`\n"
                    "• **Mobile / Boarding:** `mobile 9876543210` or `boarding DLI`\n"
                    "• **Proceed:** Type **`confirm`** whenever you're ready!"
                )
                quick_suggestions = ["Duplicate hatao", "Confirm", "Berth Lower krdo"]
            else:
                reply = (
                    f"Booking form abhi open nahi hai{name_suffix}! Pehle apni train select karke **`book`** likhein (ya kisi train card par **Book** click karein), fir aap chat se hi passenger name, age, gender, berth ya mobile number edit kar sakte hain."
                    if lang != "en"
                    else f"No booking form is open yet{name_suffix}! First search a route and type **`book`** (or click **Book** on a train card), then you can edit passenger details, berth, or mobile right from chat."
                )
                quick_suggestions = (
                    ["Book", "Ye wala book krdo"]
                    if has_previous_results
                    else ["Delhi se Jodhpur kal 3A", "Delhi se Mumbai kal SL 3A"]
                )

        elif intent == "RESULT_QA":
            result_qa_type = extract_result_qa_type(raw)
            if not has_previous_results:
                reply = (
                    f"{name + ', pehle' if name else 'Pehle'} koi route search kar lein (jaise `Delhi se Jodhpur kal`), fir main aapko sabse fast, sabse sasta aur highest confirm chance wali train compare karke bata dunga!"
                    if lang != "en"
                    else f"{name + ', please' if name else 'Please'} search a route first, and I'll instantly compare the fastest, cheapest, and highest-confirmation trains for you!"
                )
                suggested_choices = build_default_choices(lang)
            else:
                reply = (
                    f"Aapke current results ({previous_route_label or 'selected route'}) ko analyze karke best match neeche highlight kar diya hai."
                    if lang != "en"
                    else f"Analyzing your current results ({previous_route_label or 'selected route'}) to find the best match."
                )

        elif intent == "FAQ_TATKAL":
            reply = (
                "IRCTC **Authorized Agent (B2B) Tatkal Rules** (train origin departure se 1 din pehle):\n"
                "• **Agent AC Tatkal (1A, 2A, 3A, 3E, CC, EC):** Subah **10:30 AM IST** (10:00–10:30 AM sirf personal ID ke liye hota hai)\n"
                "• **Agent Non-AC Tatkal (SL, 2S):** Subah **11:30 AM IST** (11:00–11:30 AM sirf personal ID ke liye hota hai)\n"
                "• **Premium Tatkal (PT):** Authorized Agent IDs par allowed nahi hota.\n"
                "• **Limit & OTP:** 1 Tatkal PNR me max **4 passengers**; customer mobile OTP mandatory hai."
                if lang != "en"
                else "IRCTC **Authorized Agent (B2B) Tatkal Timings** (1 day prior to train origin departure):\n"
                "• **Agent AC Classes (1A/2A/3A/3E/CC/EC):** **10:30 AM IST** (first 30 min 10:00–10:30 AM restricted for agents)\n"
                "• **Agent Non-AC Classes (SL/2S):** **11:30 AM IST** (first 30 min 11:00–11:30 AM restricted for agents)\n"
                "• **Premium Tatkal:** Not permitted on Agent IDs. Max **4 passengers** per Tatkal PNR."
            )
            quick_suggestions = ["Tatkal khulne me kitna time bacha hai?", "WL quota rules batao", "12952 chart"]

        elif intent == "FAQ_WL_QUOTA":
            reply = (
                "Indian Railways **Waitlist (WL) & RAC Confirmation Priority**:\n"
                "1. **RAC:** Seat confirm hai (starting me half-berth sharing, chart par aksar full berth upgrade ho jati hai).\n"
                "2. **GNWL (General WL):** Sabse highest confirmation chance — origin-to-destination main pool.\n"
                "3. **RLWL (Remote Location WL):** Intermediate major stations ka alag quota — moderate chance.\n"
                "4. **PQWL (Pooled Quota WL):** Short-distance intermediate pool — thoda mushkil confirm hota hai.\n"
                "5. **TQWL (Tatkal WL):** Sabse kam confirmation chance (GNWL ke baad clear hota hai).\n"
                "💡 Tip: Har WL/RAC card par hamara AI live **Confirmation %** dikhata hai!"
                if lang != "en"
                else "Indian Railways **WL & RAC Confirmation Priority**:\n"
                "1. **RAC** (Guaranteed boarding, frequently upgrades to full berth)\n"
                "2. **GNWL** (Highest confirmation chance — main origin pool)\n"
                "3. **RLWL** (Moderate — intermediate remote station quota)\n"
                "4. **PQWL** (Lower — shared pooled quota)\n"
                "5. **TQWL** (Lowest — clears only after GNWL)."
            )
            quick_suggestions = ["Split journey kya hota hai?", "Tatkal khulne me kitna time bacha hai?"]

        elif intent == "FAQ_CANCELLATION":
            reply = (
                f"Cancellation charges aur refund details booking policy / official IRCTC rules ke mutabik apply hote hain{name_suffix} 😊\n"
                "Yahan main aapki **live train search, train route schedule, Tatkal countdown, 2-PNR confirmed split, PNR status aur fast booking** me poori help kar sakta hoon!"
                if lang != "en"
                else f"Cancellation charges and refund slabs follow official IRCTC ticket policy{name_suffix} 😊\n"
                "Here I can help you with **live train search, train schedules, live Tatkal countdown, confirmed 2-PNR splits, PNR checks, and fast bookings**!"
            )
            quick_suggestions = ["Tatkal khulne me kitna time bacha hai?", "12952", "Delhi se Mumbai kal 3A"]

        elif intent == "FAQ_CHARTING":
            reply = (
                "IRCTC **Chart Preparation & Current Booking Rules**:\n"
                "• **1st Chart:** Train departure se lagbhag **4 ghante pehle** banta hai (subah ki trains ka ek raat pehle ~8–9 PM par ban jata hai).\n"
                "• **2nd (Final) Chart:** Departure se **30 minute pehle** banta hai.\n"
                "• **Current Booking (`CURR_AVBL`):** 1st chart ke baad bachi hui seats par open hoti hai.\n"
                "💡 Hamare Charting API se kisi bhi train ka **exact station-wise chart time** check karne ke liye train no + `chart` likhein (e.g. `12952 chart` ya `12461 chart`)!"
                if lang != "en"
                else "IRCTC **Charting Rules**:\n"
                "• **1st Chart:** ~4 hours before departure (evening prior for early-morning trains).\n"
                "• **2nd Chart:** 30 minutes before departure.\n"
                "💡 Type any 5-digit train number + `chart` (e.g. `12952 chart`) to fetch its exact live station-wise charting schedule!"
            )
            quick_suggestions = ["12952 chart", "12461 chart", "Delhi se Jodhpur kal 3A"]

        elif intent == "FAQ_ARP_RULES":
            reply = (
                "IRCTC **Authorized Agent Booking & ARP Rules**:\n"
                "• **ARP (Advance Reservation Period):** Journey date se **60 din pehle** (journey date chhod kar).\n"
                "• **Opening Day Agent Timing:** Subah **8:30 AM IST** (8:00–8:30 AM first 30 min sirf personal IDs ke liye hota hai).\n"
                "• **Max Passengers:** Normal ticket me **6 passengers**, Tatkal me **4 passengers** per PNR.\n"
                "• **Children:** 0–4 yrs free (no seat); 5–11 yrs half fare (no berth) ya full fare (separate berth).\n"
                "• **Senior Citizen (SS Quota):** Male 60+ aur Female 45+ ko lower berth preference milti hai.\n"
                "• **Boarding Point Change:** Chart banne se 24 ghante pehle tak online change kar sakte hain."
                if lang != "en"
                else "IRCTC **Authorized Agent Booking & ARP Rules**:\n"
                "• **ARP:** Bookings open **60 days** in advance (excluding journey date).\n"
                "• **Opening Day Agent Window:** **8:30 AM IST** (8:00–8:30 AM restricted for agents).\n"
                "• **Passengers:** Max 6 per normal PNR (4 in Tatkal). Customer mobile OTP mandatory.\n"
                "• **Senior Citizen Lower Berth:** Men 60+, Women 45+. **Boarding Change:** Up to 24 hrs prior."
            )
            quick_suggestions = ["Delhi se Mumbai kal 3A", "Agent ke liye tatkal kab khulta hai?"]

        elif intent == "ADVISORY_COMPARE_TRAINS":
            adv = advise_compare_trains(raw, search_context, lang, name_suffix)
            reply = adv["reply"]
            quick_suggestions = adv["quickSuggestions"]
            recommended_train_no = adv["recommendedTrainNumber"]
            recommended_class = adv["recommendedClass"]
            response_source = "rail_advisor"

        elif intent == "ADVISORY_RAC_WL_VS_SPLIT":
            adv = advise_rac_wl_vs_split(raw, search_context, lang, name_suffix)
            reply = adv["reply"]
            quick_suggestions = adv["quickSuggestions"]
            recommended_train_no = adv["recommendedTrainNumber"]
            recommended_class = adv["recommendedClass"]
            response_source = "rail_advisor"

        elif intent == "ADVISORY_CLASS_COMFORT":
            adv = advise_class_comfort(raw, search_context, lang, name_suffix)
            reply = adv["reply"]
            quick_suggestions = adv["quickSuggestions"]
            recommended_train_no = adv["recommendedTrainNumber"]
            recommended_class = adv["recommendedClass"]
            response_source = "rail_advisor"

        elif intent == "ADVISORY_FAMILY_SENIOR_BEST":
            adv = advise_family_senior_best(raw, search_context, lang, name_suffix)
            reply = adv["reply"]
            quick_suggestions = adv["quickSuggestions"]
            recommended_train_no = adv["recommendedTrainNumber"]
            recommended_class = adv["recommendedClass"]
            response_source = "rail_advisor"

        elif intent == "ADVISORY_WL_TYPES_QUOTA":
            adv = advise_wl_types_quota(raw, search_context, lang, name_suffix)
            reply = adv["reply"]
            quick_suggestions = adv["quickSuggestions"]
            recommended_train_no = adv["recommendedTrainNumber"]
            recommended_class = adv["recommendedClass"]
            response_source = "rail_advisor"

        elif intent == "ADVISORY_STATION_GUIDE":
            adv = advise_station_guide(raw, search_context, lang, name_suffix)
            reply = adv["reply"]
            quick_suggestions = adv["quickSuggestions"]
            recommended_train_no = adv["recommendedTrainNumber"]
            recommended_class = adv["recommendedClass"]
            response_source = "rail_advisor"

        elif intent == "ADVISORY_RECOMMEND_BEST":
            adv = advise_recommend_best(raw, search_context, lang, name_suffix)
            reply = adv["reply"]
            quick_suggestions = adv["quickSuggestions"]
            recommended_train_no = adv["recommendedTrainNumber"]
            recommended_class = adv["recommendedClass"]
            response_source = "rail_advisor"

        elif intent == "FAQ_SPLIT_2PNR":
            reply = (
                "**2-PNR Split Journey (Train Jugaad)** kaise kaam karti hai:\n"
                "• Jab direct `A → B` waiting ho, to hum train ko beech ke major junction (jaise `Delhi → Jaipur` + `Jaipur → Jodhpur`) me **2 confirmed PNRs** me split karte hain.\n"
                "• **Same-Train Split:** Train bhi change nahi karni padti — bas junction par seat/coach shift karni hoti hai!\n"
                "• **Different-Train Split:** Hub par comfortable layover ke saath do confirmed trains.\n"
                "• Hum sirf wahi split dikhate hain jahan **dono PNRs 100% confirmed available** hon!"
                if lang != "en"
                else "**2-PNR Split Journey** finds two confirmed tickets via an intermediate junction (e.g. `Delhi → Jaipur` + `Jaipur → Jodhpur`) when direct tickets are waitlisted — including **Same-Train Splits** where you never change trains, only seats!"
            )
            quick_suggestions = ["Delhi se Jodhpur kal 3A split 2 pnr", "Delhi se Mumbai kal 3A split"]

        else:
            # 0. Try 100% self-hosted Smart Prompt Doctor (~5ms, ZERO Qwen2.5) BEFORE touching Local LLM!
            has_open_form = bool(
                active_booking_context and active_booking_context.get("trainNumber")
            )
            doc_res = diagnose_failed_prompt(
                raw,
                lang=lang,
                name_suffix=name_suffix,
                has_previous_results=has_previous_results,
                previous_route_label=previous_route_label,
                has_active_booking=has_open_form,
                station_index=station_index,
                user_context=u_ctx,
            )
            if doc_res:
                intent = str(doc_res["intent"])
                reply = str(doc_res["reply"])
                quick_suggestions = list(doc_res.get("quickSuggestions") or [])
                response_source = "prompt_doctor"
            else:
                # Curated Human Agent & Indian Railways Advisor Knowledge Base (<2ms, 0 extra RAM)
                low_q = raw.lower()
                advisor_reply: str | None = None
                advisor_intent: str | None = None
                advisor_chips: list[str] = []

                if re.search(
                    r"\b(?:impatient|angry|gussa|rude|client|customer)\b.*\b(?:handle|calm|convince|bolu|batao|tarike|script|confirm\s+nahi)\b|\b(?:confirm\s+nahi\s+milne|gussa\s+ho\s+jaate)\b",
                    low_q,
                ):
                    advisor_intent = "AGENT_ADVISOR_CLIENT"
                    advisor_reply = (
                        f"Bilkul{name_suffix}, last-minute anxious clients ko calmly handle karne ke **3 proven agent tricks** 😊:\n"
                        "1. **Empathy + Live Proof:** Seedha bolein — *\"Sir/Ma'am, direct trains abhi WL hain, par maine aapke liye live check karke 2 best backup options nikaale hain.\"*\n"
                        "2. **Instant Confirmed 2-PNR Split / Nearby Option:** Khali \"nahi hai\" bolne ki jagah ek confirmed 2-PNR split ya nearby station option WhatsApp karein — 70% clients turant maan jaate hain!\n"
                        "3. **Clear Tatkal Window Commitment:** Boliye *\"Kal subah 10:30 AM (AC) / 11:30 AM (SL) Tatkal open hote hi priority try karta hoon, ya abhi high-chance RAC/WL lock kar dete hain.\"*"
                    )
                    advisor_chips = ["Delhi se Mumbai kal 3A split 2 pnr", "Agent ke liye tatkal kab khulta hai?", "12952 chart"]
                elif re.search(
                    r"\b(?:first\s*time|packing|overnight|comfortable|linen|blanket|bedroll)\b.*\b(?:3a|2a|ac|train|travel|journey|tips|station)\b|\b(?:ac\s*3\s*tier|3\s*tier)\b.*\b(?:tips|packing|comfortable)\b",
                    low_q,
                ):
                    advisor_intent = "TRAVEL_ADVISOR_TIPS"
                    advisor_reply = (
                        f"First-time AC 3-Tier overnight travelers ke liye top **5 practical tips**{name_suffix} 🚆:\n"
                        "• **Bedding:** AC 3A/2A me clean bedsheet, pillow aur blanket milta hai — phir bhi light shawl/socks saath rakhna comfortable rehta hai.\n"
                        "• **Charging & Essentials:** Powerbank, earplugs, eye-mask, aur 1L water bottle + light dry snacks handy rakhein.\n"
                        "• **ID & Chart:** Original Govt ID (Aadhaar/PAN/DL) zaroor rakhein; chart departure se ~4 ghante pehle prepare hota hai.\n"
                        "• **Station Reach:** Train departure se kam se kam 25–30 min pehle pahunchein aur coach position board check kar lein.\n"
                        "• **Luggage Safety:** Chain/lock optional hai aur valuables hamesha pillow side rakhein!"
                    )
                    advisor_chips = ["Delhi se Jaipur kal 3A", "12952 chart", "Weekend trip suggest karo"]
                elif re.search(
                    r"\b(?:scenic|beautiful|most\s+scenic|best\s+route|monsoon|winter)\b.*\b(?:train|rail|railway|route|routes|journey)\b",
                    low_q,
                ):
                    advisor_intent = "TRAVEL_ADVISOR_SCENIC"
                    advisor_reply = (
                        f"India ke **Top 3 Most Scenic Railway Routes**{name_suffix} 🌄:\n"
                        "1. **Konkan Railway (Mumbai → Goa / Madgaon):** Monsoon me waterfalls, tunnels, bridges aur lush green Western Ghats — Vistadome coach best experience deta hai!\n"
                        "2. **Kalka → Shimla Toy Train (Himalayan Queen / Shivalik Deluxe):** Winter me snow-covered pine hills, 102 tunnels aur UNESCO heritage charm.\n"
                        "3. **Goa → Londa (Dudhsagar Falls) ya Jammu → Kashmir (Banihal–Baramulla):** Monsoon me Dudhsagar aur winter me snow-laden Kashmir valley bilkul unforgettable hai!"
                    )
                    advisor_chips = ["Mumbai se Goa kal 3A", "Delhi se Kalka kal CC", "Weekend trip suggest karo"]
                elif re.search(
                    r"\b(?:boarding\s*point\s*change|change\s*boarding|rac\s*(?:me|mein)\s*(?:kitni|kya)\s*seat)\b",
                    low_q,
                ):
                    advisor_intent = "RAIL_RULES_ADVISOR"
                    if "boarding" in low_q:
                        advisor_reply = (
                            f"**Boarding Point Change Rule**{name_suffix} 🚆:\n"
                            "• Train departure se **24 ghante pehle tak** boarding station online change kar sakte hain (sirf **ek baar** allowed hai).\n"
                            "• Boarding change ke baad aap purane station se board nahi kar sakte."
                        )
                    else:
                        advisor_reply = (
                            f"**RAC Ticket Rule**{name_suffix} 🛋️:\n"
                            "• RAC me **boarding 100% allowed** hoti hai — 2 RAC passengers ek Side Lower (SL) seat share karte hain (baithne ke liye).\n"
                            "• Agar koi confirmed passenger cancel kare ya no-show ho, to TTE turant full berth allot kar deta hai!"
                        )
                    advisor_chips = ["Tatkal khulne me kitna time bacha hai?", "12952 chart", "Delhi se Mumbai kal 3A"]

                if advisor_reply and advisor_intent:
                    intent = advisor_intent
                    reply = advisor_reply
                    quick_suggestions = advisor_chips
                    response_source = "conversation_model"
                else:
                    intent = "OFF_TOPIC_UNKNOWN"
                    # Layer 6: Context-Anchored Soft Fallback (stays locked to active form / pending slot / active route / focused train!)
                    reply, quick_suggestions = build_context_anchored_fallback(
                        u_ctx=u_ctx,
                        u_state=u_state,
                        active_booking_context=active_booking_context,
                        has_previous_results=has_previous_results,
                        previous_route_label=previous_route_label,
                        lang=lang,
                        name_suffix=name_suffix,
                    )
                    if (
                        not (has_previous_results and previous_route_label)
                        and not (active_booking_context and active_booking_context.get("trainNumber"))
                        and str(u_state.get("pendingSlot") or "NONE") == "NONE"
                        and not u_state.get("focusedTrainNumber")
                    ):
                        suggested_choices = build_default_choices(lang)

        computed_state_updates: dict[str, Any] = {}
        if intent == "BOOK_CLARIFY_TRAIN":
            computed_state_updates = {
                "mode": "SELECTING_TRAIN",
                "pendingSlot": "TRAIN_CHOICE",
            }
        elif intent == "BOOK_CLARIFY_CLASS_QUOTA":
            computed_state_updates = {
                "mode": "SELECTING_CLASS",
                "focusedTrainNumber": recommended_train_no,
                "pendingSlot": "CLASS_CHOICE",
            }
        elif booking_action and booking_action.get("action") == "OPEN_BOOKING_MODAL":
            computed_state_updates = {
                "mode": "EDITING_FORM",
                "focusedTrainNumber": booking_action.get("trainNumber") or recommended_train_no,
                "focusedClass": booking_action.get("travelClass") or recommended_class,
                "pendingSlot": "NONE",
            }
        elif recommended_train_no:
            computed_state_updates = {
                "focusedTrainNumber": recommended_train_no,
                "focusedClass": recommended_class,
            }

        return {
            "handled": True,
            "intent": intent,
            "confidence": conf,
            "language": lang,
            "reply": reply,
            "quickSuggestions": quick_suggestions,
            "suggestedChoices": suggested_choices,
            "bookingAction": booking_action,
            "bookingFormAction": booking_form_action,
            "resultQaType": result_qa_type,
            "responseSource": response_source,
            "recommendedTrainNumber": recommended_train_no,
            "recommendedClass": recommended_class,
            "stateUpdates": computed_state_updates or None,
        }
