from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from app.portable_nlp import PortableLinearClassifier, PortableWordCharVectorizer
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
    r"\b(namaste|namaskar|kaise|kya|haal|bhai|yaar|shukriya|dhanyawad|krdo|kardo|karo|btao|batao|dikhao|chahiye|sabse|sasta|tez|wala|wali|pehli|dusri|teesri|kal|parso|aaj|se|tak|me|mein|kitne|baje|hota|hai|ho|karu|karna|mujhe|hum|aap|milte|alvida|kuch|bhi|samajh|nahi|nhi|theek|thik|mast|badhiya|bore|thak|ghumne|jaun|sunao|baan|haan|rehne|chhodo|kaam|rush)\b",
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
_GREETING_EXACT_RE = re.compile(
    r"^(?:h+i+|h+e+y+|h+e+l+o+|hlo|hii+|namaste|namaskar|namaskaar|pranam|ram\s*ram|radhe\s*radhe|jai\s*shree\s*ram|good\s*(?:morning|afternoon|evening|night)|gm|gn|yo|sup|नमस्ते|नमस्कार|हेलो|हाय|प्रणाम|राम\s*राम|सुप्रभात)[\s!.,?🙏😊👋]*$",
    re.IGNORECASE,
)
_ROUTE_PATTERN_RE = re.compile(
    r"(?:\b(?!(?:me|mein|inme|unme|dono|sab|sabhi|kis|kahan|pehle|aaj|kal|parso|subah|raat|how|want|need|try|able|used|going|ready|best|good|safe|better)\b)[a-z\u0900-\u097F]{2,}\s+(?:to|se|from|->|→|ते|से)\s+(?!(?:kaunsi|konsi|kaunsa|konsa|kya|kaise|kitna|zyada|jyada|kam|pehle|baad|behtar|better|best|confirm|book|check|karna|karu|karun|lena|lu|milega|hota|hai|ho|me|mein)\b)[a-z\u0900-\u097F]{2,}\b|\b\d{10}\b|\b\d{5}\s*(?:chart|चार्ट)\b)",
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


def _clean_user_name(user_name: str | None) -> str:
    if not user_name:
        return ""
    raw = str(user_name).strip()
    # Reject agent/login IDs like "HR7042TR" so we never address user as "Hr"
    if not raw or re.search(r"\d", raw):
        return ""
    cleaned = re.sub(r"[^A-Za-z\u0900-\u097F\s]", " ", raw).strip()
    if not cleaned:
        return ""
    first = cleaned.split()[0]
    if len(first) < 2 or first.lower() in {"user", "agent", "anonymous", "system", "admin"}:
        return ""
    return first[0].upper() + first[1:].lower() if first.isascii() else first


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


def extract_booking_action(prompt: str) -> dict[str, Any] | None:
    text = prompt.strip()
    if not _BOOK_VERB_RE.search(text):
        return None
    if _ROUTE_PATTERN_RE.search(text):
        return None

    lower = text.lower()
    train_no_m = re.search(r"\b(\d{5})\b", text)
    train_number = train_no_m.group(1) if train_no_m else None

    travel_class: str | None = None
    for pat, code in _CLASS_PATTERNS:
        if re.search(pat, lower, re.IGNORECASE):
            travel_class = code
            break

    ordinal: int | None = None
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
    elif re.search(r"\b(fourth|4th|chauthi|chautha|चौथी)\b", lower):
        ordinal = 4
    elif re.search(r"\b(third|3rd|teesri|tisri|teesra|तीसरी)\b", lower):
        ordinal = 3
    elif re.search(r"\b(second|2nd|dusri|doosri|dusra|दूसरी)\b", lower):
        ordinal = 2
    elif re.search(
        r"\b(first|1st|pehli|pahli|pehla|ye\s*wala|yeh\s*wala|ye\s*wali|yeh\s*wali|this\s*one|this\s*train|iski|iska|best|top|पहली|ये\s*वाला|यह\s*वाला)\b",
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
            r"\b(book|booking|krdo|kardo|kar\s*do|karo|kro|kr|kar\s*de|please|pls|bhai|yaar|train|ticket|wala|wali|ka|ki|ke|me|mein|for|1a|2a|3a|3e|sl|cc|ec|2s|sleeper|confirm|proceed)\b",
            " ",
            lower,
        )
        cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) >= 3:
            name_hint = cleaned

    if not train_number and not ordinal and not selector and not name_hint:
        ordinal = 1
        selector = "highlighted_or_best"

    return {
        "action": "OPEN_BOOKING_MODAL",
        "trainNumber": train_number,
        "trainNameHint": name_hint,
        "ordinal": ordinal,
        "selector": selector,
        "travelClass": travel_class,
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
                "title": "Agent Tatkal timings, WL & refunds",
                "subtitle": "Instant answers on 10:30/11:30 Tatkal & charting",
                "prompt": "What are IRCTC Agent Tatkal timings?",
            },
        ]
    return [
        {
            "category": "Train Search",
            "title": "Delhi se Jodhpur kal SL / 3A",
            "subtitle": "Direct trains, live seat availability aur exact fare dekhein",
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
            "category": "IRCTC Agent Help",
            "title": "Agent Tatkal timing, Chart & WL rules",
            "subtitle": "10:30/11:30 Tatkal, GNWL/RLWL aur cancellation refund",
            "prompt": "Agent ke liye tatkal kab khulta hai?",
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
        local_llm_client: Any = None,
    ) -> dict[str, Any]:
        raw = (prompt or "").strip()
        turns = recent_turns or []
        lang = _detect_language(raw, turns)
        name = _clean_user_name(user_name)
        name_suffix = f" {name}" if name else ""
        greeting_time = _ist_greeting_phrase(lang)
        turn_count = len(turns)
        seed = f"{raw.lower()}|{name}|{turn_count}"

        last_asst_turn = next(
            (t for t in reversed(turns) if t.get("role") == "assistant"),
            None,
        )
        last_asst_intent = str((last_asst_turn or {}).get("intent") or "")
        last_asst_text = str((last_asst_turn or {}).get("text") or "").lower()
        last_rec_train = str((last_asst_turn or {}).get("recommendedTrainNumber") or "").strip() or None
        last_rec_class = str((last_asst_turn or {}).get("recommendedClass") or "").strip().upper() or None
        if not last_rec_train and last_asst_text:
            m_offer = re.search(r"kaho\s+to\s+\*\*(\d{5})(?:\s*\(([a-z0-9]{2})\))?\*\*|booking\s+form\s+for\s+\*\*(\d{5})(?:\s*\(([a-z0-9]{2})\))?\*\*", last_asst_text, re.IGNORECASE)
            if m_offer:
                last_rec_train = m_offer.group(1) or m_offer.group(3)
                last_rec_class = (m_offer.group(2) or m_offer.group(4) or "").upper() or None

        # 1. Fast exact greeting check
        if _GREETING_EXACT_RE.match(raw):
            intent, conf = "GREETING", 0.99
        # 2. Fast booking command check when user already has search results (skip if it's an advisory question!)
        elif (
            has_previous_results
            and _BOOK_VERB_RE.search(raw)
            and not _ROUTE_PATTERN_RE.search(raw)
            and not _ADVISORY_QUESTION_RE.search(raw)
        ):
            intent, conf = "BOOK_COMMAND", 0.97
        # 3. Clear route / 10-digit PNR / 5-digit chart / split-search action -> hand directly to search pipeline
        elif _ROUTE_PATTERN_RE.search(raw) or (
            _SPLIT_ACTION_RE.search(raw) and not _SPLIT_FAQ_QUESTION_RE.search(raw)
        ):
            return {
                "handled": False,
                "intent": "TRAIN_SEARCH",
                "confidence": 0.99,
                "language": lang,
                "reply": "",
                "quickSuggestions": [],
                "suggestedChoices": [],
                "bookingAction": None,
                "resultQaType": None,
                "responseSource": "router",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
            }
        else:
            intent, conf = self.predict_intent(raw)

        if intent == "TRAIN_SEARCH" and conf >= 0.45:
            return {
                "handled": False,
                "intent": "TRAIN_SEARCH",
                "confidence": conf,
                "language": lang,
                "reply": "",
                "quickSuggestions": [],
                "suggestedChoices": [],
                "bookingAction": None,
                "resultQaType": None,
                "responseSource": "router",
                "recommendedTrainNumber": None,
                "recommendedClass": None,
            }

        if conf < 0.40 and intent not in {"GREETING", "BOOK_COMMAND"}:
            intent = "OFF_TOPIC_UNKNOWN"

        booking_action: dict[str, Any] | None = None
        result_qa_type: str | None = None
        suggested_choices: list[dict[str, str]] = []
        quick_suggestions: list[str] = []
        recommended_train_no: str | None = None
        recommended_class: str | None = None
        response_source = "conversation_model"
        reply = ""

        if intent == "GREETING":
            if lang == "hi":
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
            llm_reply = (
                local_llm_client.generate_casual_reply(
                    prompt=raw,
                    user_name=name,
                    language=lang,
                    recent_turns=turns,
                )
                if local_llm_client is not None and getattr(local_llm_client, "enabled", False)
                else None
            )
            if llm_reply:
                reply = llm_reply
                response_source = "local_llm"
            elif lang == "en":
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

        elif intent == "BOT_PERSONALITY":
            reply = _pick_non_repeating_variant(
                seed,
                [
                    f"Main hoon aapka **AI Rail Assistant**{name_suffix} 🤖🚆 — Indian Railways ka smart travel dost! Neend nahi aati, chai nahi peeta, bas 24×7 confirmed seats, 2-PNR split aur live PNR dhoondhta rehta hoon. Aap bataiye kya seva karoon?",
                    f"Naam: **AI Rail Assistant**, Kaam: Confirmed seats, 2-PNR split, PNR status aur charting time seconds me nikaal kar aapki booking aasan banana! 😄",
                ]
                if lang != "en"
                else [
                    f"I'm your **AI Rail Assistant**{name_suffix} 🤖🚆 — a 24×7 Indian Railways smart companion built to find confirmed seats, 2-PNR splits, live PNR & charting times in milliseconds!",
                ],
                turns,
            )
            quick_suggestions = ["Kya-kya kar sakte ho?", "Ek railway joke sunao", "Delhi se Mumbai kal 3A"]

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
            if has_previous_results and last_rec_train:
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
            elif "confirm" in last_asst_text or has_previous_results:
                reply = (
                    f"Done{name_suffix}! Agar upar wali train book karni hai to seedha likhein **`ye wala book krdo`**, ya naya route batayein."
                    if lang != "en"
                    else f"Got it{name_suffix}! Say **`book this one`** to open booking for the top train, or share a new route."
                )
                quick_suggestions = ["Ye wala book krdo", "Agla din check karo"]
            else:
                reply = (
                    f"Badhiya{name_suffix}! 👍 Bataiye kya search karein ya kis baare me baat karni hai?"
                    if lang != "en"
                    else f"Sounds good{name_suffix}! 👍 What would you like to search or chat about?"
                )

        elif intent == "DISAGREE_NO":
            reply = (
                f"Koi baat nahi{name_suffix}! 😊 Jab bhi zaroorat ho — train search, PNR ya bas thodi baat — main yahin hoon."
                if lang != "en"
                else f"No problem at all{name_suffix}! 😊 I'm right here whenever you need me."
            )

        elif intent == "CAPABILITIES":
            if lang == "en":
                reply = (
                    f"Here's how I can help you{name_suffix}:\n"
                    "• Instant Train Search in English, Hindi, Hinglish & Marathi\n"
                    "• Live IRCTC Seat Availability + ML Confirmation Probability for WL/RAC\n"
                    "• Confirmed 2-PNR Split Journey (Same-Train seat change & Hub connecting)\n"
                    "• Auto-fill up to 6 passengers + mobile directly into Booking\n"
                    "• 10-digit PNR Status & 5-digit Train Charting Time lookup\n"
                    "• Chat commands like `book first train`, travel ideas, & friendly conversation!"
                )
            else:
                reply = (
                    f"Main aapki in sab cheezon me madad kar sakta hoon{name_suffix}:\n"
                    "• Hindi, Hinglish, Marathi ya English me instant Train Search\n"
                    "• Live IRCTC Seats + WL/RAC ke liye AI Confirmation % prediction\n"
                    "• Confirmed 2-PNR Split Journey (Same-Train & Hub Connecting)\n"
                    "• 6 Passengers tak details paste karein — booking form me 1-click auto-fill\n"
                    "• 10-digit PNR Status aur 5-digit Train Charting Time\n"
                    "• Seedha bolein `ye wala book krdo` — booking modal khud khul jayega, aur normal gup-shup bhi!"
                )
            suggested_choices = build_default_choices(lang)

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
            booking_action = extract_booking_action(raw) or {
                "action": "OPEN_BOOKING_MODAL",
                "trainNumber": None,
                "trainNameHint": None,
                "ordinal": 1,
                "selector": "highlighted_or_best",
                "travelClass": None,
            }
            if not has_previous_results:
                booking_action = None
                reply = (
                    f"{name + ', pehle' if name else 'Pehle'} apna route aur date search kar lijiye (jaise: `Delhi se Jodhpur kal 3A`), fir jaise hi aap bolenge `ye wala book krdo`, main turant booking modal open kar dunga!"
                    if lang != "en"
                    else f"{name + ', please' if name else 'Please'} search your route and date first (e.g. `Delhi to Jodhpur tomorrow 3A`) — then just say `book the first one` and I'll open booking immediately!"
                )
                suggested_choices = build_default_choices(lang)
            else:
                reply = (
                    f"Bilkul{name_suffix}! Main aapke liye selected train ka booking modal open kar raha hoon — details verify karke bas **Continue to Booking** dabaiye."
                    if lang != "en"
                    else f"Sure{name_suffix}! Opening the booking confirmation modal for your selected train — just review and click **Continue to Booking**."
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
                "• **Limit & OTP:** 1 Tatkal PNR me max **4 passengers**; customer mobile OTP mandatory hai.\n"
                "• **Refund:** Confirmed Tatkal cancel karne par refund nahi milta (sirf train >3 hrs late/cancelled par TDR full refund)."
                if lang != "en"
                else "IRCTC **Authorized Agent (B2B) Tatkal Timings** (1 day prior to train origin departure):\n"
                "• **Agent AC Classes (1A/2A/3A/3E/CC/EC):** **10:30 AM IST** (first 30 min 10:00–10:30 AM restricted for agents)\n"
                "• **Agent Non-AC Classes (SL/2S):** **11:30 AM IST** (first 30 min 11:00–11:30 AM restricted for agents)\n"
                "• **Premium Tatkal:** Not permitted on Agent IDs. Max **4 passengers** per Tatkal PNR; no refund on confirmed Tatkal cancellations."
            )
            quick_suggestions = ["WL quota rules batao", "12952 chart", "Cancellation charges batao"]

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
            quick_suggestions = ["Split journey kya hota hai?", "Cancellation charges batao"]

        elif intent == "FAQ_CANCELLATION":
            reply = (
                "IRCTC **Agent Ticket Cancellation & Refund Rules** (per passenger):\n"
                "• **OTP Mandatory:** Agent booking cancel/refund ke liye customer ke registered mobile par OTP verify karna zaroori hai.\n"
                "• **48+ ghante pehle (Confirmed):** Flat ₹240 (1A/EC), ₹200 (2A/FC), ₹180 (3A/3E/CC), ₹120 (SL), ₹60 (2S) + GST.\n"
                "• **48 se 12 ghante pehle:** 25% of base fare (min flat charge).\n"
                "• **12 se 4 ghante pehle (chart se pehle):** 50% of base fare.\n"
                "• **Chart banne ke baad (Confirmed):** Koi refund nahi.\n"
                "• **RAC / Waitlist (e-Ticket):** Chart se 30 min pehle tak ₹60 clerkage; chart ke baad pure WL e-ticket **auto-cancel & full refund** ho jata hai!"
                if lang != "en"
                else "IRCTC **Agent Cancellation Rules (per passenger)**:\n"
                "• **OTP Required:** Customer mobile OTP verification is mandatory for agent cancellations & refunds.\n"
                "• **>48 hrs before departure:** Flat ₹240 (1A/EC), ₹200 (2A), ₹180 (3A/3E/CC), ₹120 (SL), ₹60 (2S) + GST.\n"
                "• **48–12 hrs:** 25% fare | **12–4 hrs (before chart):** 50% fare.\n"
                "• **RAC/WL e-Ticket:** ₹60 clerkage up to 30 mins before departure; unconfirmed WL e-tickets auto-refund after charting."
            )
            quick_suggestions = ["12952 chart", "Agent ke liye tatkal kab khulta hai?"]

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
            # OFF_TOPIC_UNKNOWN: Try Level 2 local CPU LLM (Qwen2.5-1.5B) if configured & free;
            # otherwise show friendly Level 1 response + interactive selectable choices!
            intent = "OFF_TOPIC_UNKNOWN"
            llm_reply = (
                local_llm_client.generate_casual_reply(
                    prompt=raw,
                    user_name=name,
                    language=lang,
                    recent_turns=turns,
                )
                if local_llm_client is not None and getattr(local_llm_client, "enabled", False)
                else None
            )
            if llm_reply:
                reply = llm_reply
                response_source = "local_llm"
                quick_suggestions = [
                    "Delhi se Jodhpur kal SL 3A",
                    "Weekend trip suggest karo",
                    "Ek railway joke sunao",
                ]
            else:
                if lang == "hi":
                    reply = (
                        f"माफ़ कीजिए{name_suffix}, मैं आपका यह सवाल पूरी तरह समझ नहीं पाया 😊 "
                        "मैं आपका **Indian Railways AI Assistant** हूँ — नीचे दिए गए विकल्पों में से चुनें कि आप क्या पूछना चाहते हैं:"
                    )
                elif lang == "en":
                    reply = (
                        f"Hmm{name_suffix}, I didn't quite catch that 😊 "
                        "I'm your **Indian Railways AI Assistant** — pick one of these options or tell me what's on your mind:"
                    )
                else:
                    reply = (
                        f"Sorry{name_suffix}, ye prompt mujhe clearly samajh nahi aaya 😊 "
                        "Main aapka **Indian Railways AI Assistant** hoon — neeche diye gaye options me se choose karein ki aap kya puchna chahte hain:"
                    )
                suggested_choices = build_default_choices(lang)
                quick_suggestions = [
                    "Delhi se Jodhpur kal SL 3A",
                    "Weekend trip suggest karo",
                    "12952 chart",
                    "Agent ke liye tatkal kab khulta hai?",
                ]

        return {
            "handled": True,
            "intent": intent,
            "confidence": conf,
            "language": lang,
            "reply": reply,
            "quickSuggestions": quick_suggestions,
            "suggestedChoices": suggested_choices,
            "bookingAction": booking_action,
            "resultQaType": result_qa_type,
            "responseSource": response_source,
            "recommendedTrainNumber": recommended_train_no,
            "recommendedClass": recommended_class,
        }
