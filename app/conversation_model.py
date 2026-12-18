from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from app.portable_nlp import PortableLinearClassifier, PortableWordCharVectorizer

try:
    from zoneinfo import ZoneInfo

    _IST: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    _IST = timezone(timedelta(hours=5, minutes=30))

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_MARKERS = re.compile(
    r"\b(namaste|namaskar|kaise|kya|haal|bhai|yaar|shukriya|dhanyawad|krdo|kardo|karo|btao|batao|dikhao|chahiye|sabse|sasta|tez|wala|wali|pehli|dusri|teesri|kal|parso|aaj|se|tak|me|mein|kitne|baje|hota|hai|ho|karu|karna|mujhe|hum|aap|milte|alvida|kuch|bhi|samajh|nahi|nhi)\b",
    re.IGNORECASE,
)
_MARATHI_MARKERS = re.compile(
    r"(?:नमस्कार|कसा आहेस|कसे आहात|मला|पुणे|बुक करा|कोणती|(?:^|\s)ते(?:\s|$)|(?:^|\s)पासून(?:\s|$))",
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
_BOOK_TARGET_RE = re.compile(
    r"\b(ye\s*wala|yeh\s*wala|ye\s*wali|yeh\s*wali|this\s*one|this\s*train|iski|iska|first|1st|pehli|pahli|pehla|second|2nd|dusri|doosri|dusra|third|3rd|teesri|tisri|fourth|4th|chauthi|best|top|cheapest|sasta|sasti|fastest|tez|earliest|split|pnr\s*1|pnr\s*2|\d{5}|पहली|दूसरी|यह\s*वाला|ये\s*वाला)\b",
    re.IGNORECASE,
)
_GREETING_EXACT_RE = re.compile(
    r"^(?:h+i+|h+e+y+|h+e+l+o+|hlo|hii+|namaste|namaskar|namaskaar|pranam|ram\s*ram|radhe\s*radhe|jai\s*shree\s*ram|good\s*(?:morning|afternoon|evening|night)|gm|gn|yo|sup|नमस्ते|नमस्कार|हेलो|हाय|प्रणाम|राम\s*राम|सुप्रभात)[\s!.,?🙏😊]*$",
    re.IGNORECASE,
)
_ROUTE_PATTERN_RE = re.compile(
    r"(?:\b[a-z\u0900-\u097F]{2,}\s+(?:to|se|from|->|→|ते|से)\s+[a-z\u0900-\u097F]{2,}\b|\b\d{10}\b|\b\d{5}\s*chart\b)",
    re.IGNORECASE,
)


def _detect_language(text: str) -> str:
    if _MARATHI_MARKERS.search(text):
        return "mr"
    if _DEVANAGARI_RE.search(text):
        return "hi"
    if _HINGLISH_MARKERS.search(text):
        return "hinglish"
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
    cleaned = re.sub(r"[^A-Za-z\u0900-\u097F\s]", " ", str(user_name)).strip()
    if not cleaned:
        return ""
    first = cleaned.split()[0]
    if len(first) < 2 or first.lower() in {"user", "agent", "anonymous", "system", "admin"}:
        return ""
    return first[0].upper() + first[1:].lower() if first.isascii() else first


def _pick_variant(seed_text: str, options: list[str]) -> str:
    if not options:
        return ""
    h = int(hashlib.md5(seed_text.encode("utf-8", errors="ignore")).hexdigest()[:8], 16)
    return options[h % len(options)]


def extract_booking_action(prompt: str) -> dict[str, Any] | None:
    """Extract structured auto-booking intent from prompts like:
    'ye wala book krdo', 'first train 3A book karo', '12952 sleeper book krdo', 'sabse sasta book krdo'."""
    text = prompt.strip()
    if not _BOOK_VERB_RE.search(text):
        return None
    # Do not treat a full route search ("Delhi se Jodhpur kal 3A book karna hai") as direct book-of-existing-card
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
    elif re.search(r"\b(split|2\s*pnr|pnr\s*1)\b", lower):
        selector = "split_pnr1"
    elif re.search(r"\b(pnr\s*2)\b", lower):
        selector = "split_pnr2"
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
        selector = "best" if re.search(r"\b(best|top|ye\s*wala|yeh\s*wala|this\s*one|ये\s*वाला|यह\s*वाला)\b", lower) else None

    # Extract optional train name fragment if user named a train (e.g., "ranikhet book krdo")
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
        # Generic "book krdo" / "book this" defaults to top best train
        ordinal = 1
        selector = "best"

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
                "category": "IRCTC नियम व मदद",
                "title": "तत्काल टाइमिंग और WL नियम जानें",
                "subtitle": "Tatkal, GNWL/RLWL, चार्ट टाइम व रिफंड",
                "prompt": "Tatkal kitne baje khulta hai?",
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
                "category": "IRCTC Rules & FAQs",
                "title": "Tatkal timings, WL chances & refund rules",
                "subtitle": "Instant answers on Tatkal, charting & GNWL/RLWL",
                "prompt": "What are IRCTC Tatkal booking timings?",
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
            "category": "IRCTC Rules & Help",
            "title": "Tatkal timing, Chart time & WL rules",
            "subtitle": "Tatkal, GNWL/RLWL/PQWL aur cancellation refund jankari",
            "prompt": "Tatkal kitne baje khulta hai?",
        },
    ]


class RailConversationModel:
    """100% local, CPU-fast (~1-2 ms), zero-sklearn portable conversational intent model."""

    def __init__(self) -> None:
        self.vectorizer_: PortableWordCharVectorizer | None = None
        self.intent_clf_: PortableLinearClassifier | None = None
        self.model_version: str = "conv-v1"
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
    ) -> dict[str, Any]:
        raw = (prompt or "").strip()
        lang = _detect_language(raw)
        name = _clean_user_name(user_name)
        name_suffix = f" {name}" if name else ""
        greeting_time = _ist_greeting_phrase(lang)

        # 1. Fast exact greeting check
        if _GREETING_EXACT_RE.match(raw):
            intent, conf = "GREETING", 0.99
        # 2. Fast booking command check when user already has search results
        elif has_previous_results and _BOOK_VERB_RE.search(raw) and not _ROUTE_PATTERN_RE.search(raw):
            intent, conf = "BOOK_COMMAND", 0.97
        # 3. Clear route / 10-digit PNR / 5-digit chart query -> hand directly to search pipeline
        elif _ROUTE_PATTERN_RE.search(raw):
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
            }
        else:
            intent, conf = self.predict_intent(raw)

        # If model thinks it's a train search with reasonable confidence, pass to search_nlu_model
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
            }

        # Low-confidence ambiguous input -> treat as UNKNOWN and show friendly selectable examples!
        if conf < 0.42 and intent not in {"GREETING", "BOOK_COMMAND"}:
            intent = "OFF_TOPIC_UNKNOWN"

        booking_action: dict[str, Any] | None = None
        result_qa_type: str | None = None
        suggested_choices: list[dict[str, str]] = []
        quick_suggestions: list[str] = []
        reply = ""

        if intent == "GREETING":
            if lang == "hi":
                reply = _pick_variant(
                    raw + name,
                    [
                        f"{greeting_time}{name_suffix}! 😊 मैं आपका AI Rail Assistant हूँ। कृपया अपनी यात्रा की जानकारी लिखें (जैसे: कहाँ से कहाँ, तारीख और क्लास) — मैं आपके लिए सबसे अच्छी कन्फर्म ट्रेन और 2-PNR स्प्लिट ऑप्शन ढूँढ दूँगा।",
                        f"नमस्ते{name_suffix}! 👋 बताइए कहाँ से कहाँ की ट्रेन देखनी है? आप तारीख, क्लास या पैसेंजर डिटेल्स एक साथ लिख सकते हैं — मैं तुरंत बेस्ट कन्फर्म टिकट सुझाऊँगा।",
                    ],
                )
            elif lang == "mr":
                reply = f"{greeting_time}{name_suffix}! 😊 मी तुमचा AI Rail Assistant आहे. कृपया तुमचा प्रवास सांगा (कुठून कुठे, तारीख आणि क्लास) — मी तुम्हाला सर्वोत्तम कन्फर्म ट्रेन सुचवतो!"
            elif lang == "en":
                reply = _pick_variant(
                    raw + name,
                    [
                        f"Hello{name_suffix}! {greeting_time} 😊 Please share your journey details (From → To, travel date & preferred class) — I'll recommend the best confirmed trains and 2-PNR split options for you!",
                        f"Hi{name_suffix}! 👋 Ready to plan a train trip? Just type your route and date (e.g. 'Delhi to Jodhpur tomorrow 3A') and I'll find the best confirmed seats right away.",
                    ],
                )
            else:
                reply = _pick_variant(
                    raw + name,
                    [
                        f"Hello{name_suffix}! {greeting_time} 😊 Apni journey details batayein (From → To, date aur class) — main aapke liye best confirmed trains aur 2-PNR split options recommend kar dunga!",
                        f"Namaste{name_suffix}! 👋 Kahan se kahan jana hai aur kis date ko? Bas apna route type karein, main turant live confirmed seats aur best train options nikal deta hoon.",
                    ],
                )
            suggested_choices = build_default_choices(lang)
            quick_suggestions = [
                "Delhi se Jodhpur kal SL 3A",
                "Delhi se Mumbai kal 3A split",
                "Tatkal kitne baje khulta hai?",
            ]

        elif intent == "HOW_ARE_YOU":
            if lang == "en":
                reply = f"I'm doing great{name_suffix}, thanks for asking! 😊 Tell me where you're travelling next — I can find confirmed trains, 2-PNR split tickets, PNR status, or charting times in seconds."
            elif lang == "hi":
                reply = f"मैं बिल्कुल बढ़िया हूँ{name_suffix}, पूछने के लिए धन्यवाद! 😊 बताइए आज कहाँ की ट्रेन चेक करनी है? मैं लाइव कन्फर्म सीट, 2-PNR स्प्लिट और PNR स्टेटस तुरंत बता सकता हूँ।"
            else:
                reply = f"Main bilkul mast hoon{name_suffix}, puchhne ke liye shukriya! 😊 Bataiye aaj kahan ki train check karni hai? Route aur date likhein, abhi best confirmed tickets nikal deta hoon."
            quick_suggestions = [
                "Delhi se Jaipur kal 3A",
                "Delhi se Jodhpur parso SL",
                "Kya-kya kar sakte ho?",
            ]

        elif intent == "CAPABILITIES":
            if lang == "en":
                reply = (
                    f"Here's how I can help you{name_suffix}:\n"
                    "• Instant Train Search in English, Hindi, Hinglish & Marathi\n"
                    "• Live IRCTC Seat Availability + ML Confirmation Probability for WL/RAC\n"
                    "• Confirmed 2-PNR Split Journey (Same-Train seat change & Hub connecting)\n"
                    "• Auto-fill up to 6 passengers + mobile directly into Booking\n"
                    "• 10-digit PNR Status & 5-digit Train Charting Time lookup\n"
                    "• Voice/Chat commands like 'book first train' to open booking instantly!"
                )
            else:
                reply = (
                    f"Main aapki in sab cheezon me madad kar sakta hoon{name_suffix}:\n"
                    "• Hindi, Hinglish, Marathi ya English me instant Train Search\n"
                    "• Live IRCTC Seats + WL/RAC ke liye AI Confirmation % prediction\n"
                    "• Confirmed 2-PNR Split Journey (Same-Train & Hub Connecting)\n"
                    "• 6 Passengers tak details paste karein — booking form me 1-click auto-fill\n"
                    "• 10-digit PNR Status aur 5-digit Train Charting Time\n"
                    "• Seedha bolein 'ye wala book krdo' ya 'first train book karo' — booking modal khud khul jayega!"
                )
            suggested_choices = build_default_choices(lang)

        elif intent == "THANKS":
            if lang == "en":
                reply = f"You're most welcome{name_suffix}! 😊 Let me know whenever you want to search another route, check PNR, or book a ticket."
            elif lang == "hi":
                reply = f"आपका स्वागत है{name_suffix}! 😊 कोई और ट्रेन, PNR या चार्ट टाइम चेक करना हो तो बस लिख दीजिए।"
            else:
                reply = f"Most welcome{name_suffix}! 😊 Koi aur route check karna ho, return trip dekhni ho, ya ticket book karna ho to bas bata dein!"
            quick_suggestions = (
                ["Return trip dekho", "Agla din check karo", "New route search"]
                if has_previous_results
                else ["Delhi se Jodhpur kal 3A", "Delhi se Mumbai kal SL"]
            )

        elif intent == "GOODBYE":
            if lang == "en":
                reply = f"Goodbye{name_suffix}! Have a safe and pleasant journey. Come back anytime you need train tickets! 🚆"
            elif lang == "hi":
                reply = f"अलविदा{name_suffix}! आपकी यात्रा मंगलमय हो। जब भी ट्रेन टिकट देखना हो, वापस ज़रूर आइएगा! 🚆"
            else:
                reply = f"Bye{name_suffix}! Safe & happy journey 🚆 Jab bhi train search ya confirmed ticket chahiye ho, main yahin hoon!"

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
                ["Tatkal me dekho", "Agla din check karo", "Nearby station dekho"]
                if has_previous_results
                else ["Delhi se Jodhpur kal 3A split 2 pnr", "Tatkal kitne baje khulta hai?"]
            )

        elif intent == "BOOK_COMMAND":
            booking_action = extract_booking_action(raw) or {
                "action": "OPEN_BOOKING_MODAL",
                "trainNumber": None,
                "trainNameHint": None,
                "ordinal": 1,
                "selector": "best",
                "travelClass": None,
            }
            if not has_previous_results:
                booking_action = None
                reply = (
                    f"{name + ', pehle' if name else 'Pehle'} apna route aur date search kar lijiye (jaise: 'Delhi se Jodhpur kal 3A'), fir jaise hi aap bolenge 'ye wala book krdo', main turant booking modal open kar dunga!"
                    if lang != "en"
                    else f"{name + ', please' if name else 'Please'} search your route and date first (e.g. 'Delhi to Jodhpur tomorrow 3A') — then just say 'book the first one' and I'll open booking immediately!"
                )
                suggested_choices = build_default_choices(lang)
            else:
                reply = (
                    f"Bilkul{name_suffix}! Main aapke liye selected train ka booking modal open kar raha hoon — details verify karke bas Confirm dabaiye aur aage badhiye."
                    if lang != "en"
                    else f"Sure{name_suffix}! Opening the booking confirmation modal for your selected train — just review and click Continue to Booking."
                )

        elif intent == "RESULT_QA":
            result_qa_type = extract_result_qa_type(raw)
            if not has_previous_results:
                reply = (
                    f"{name + ', pehle' if name else 'Pehle'} koi route search kar lein (jaise 'Delhi se Jodhpur kal'), fir main aapko sabse fast, sabse sasta aur highest confirm chance wali train compare karke bata dunga!"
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
            quick_suggestions = ["Tatkal me dekho", "WL quota rules batao", "12952 chart"]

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
            quick_suggestions = ["Split / 2-PNR kya hota hai?", "Cancellation charges batao"]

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
            quick_suggestions = ["12952 chart", "Agent Tatkal timing kya hai?"]

        elif intent == "FAQ_CHARTING":
            reply = (
                "IRCTC **Chart Preparation & Current Booking Rules**:\n"
                "• **1st Chart:** Train departure se lagbhag **4 ghante pehle** banta hai (subah ki trains ka ek raat pehle ~8–9 PM par ban jata hai).\n"
                "• **2nd (Final) Chart:** Departure se **30 minute pehle** banta hai.\n"
                "• **Current Booking (`CURR_AVBL`):** 1st chart ke baad bachi hui seats par open hoti hai.\n"
                "💡 Hamare Charting API se kisi bhi train ka **exact station-wise chart time** check karne ke liye train no + `chart` likhein (e.g. **`12952 chart`** ya **`12461 chart`**)!"
                if lang != "en"
                else "IRCTC **Charting Rules**:\n"
                "• **1st Chart:** ~4 hours before departure (evening prior for early-morning trains).\n"
                "• **2nd Chart:** 30 minutes before departure.\n"
                "💡 Type any 5-digit train number + `chart` (e.g. **`12952 chart`**) to fetch its exact live station-wise charting schedule from our Charting API!"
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
            quick_suggestions = ["Delhi se Mumbai kal 3A", "Agent Tatkal timing kya hai?"]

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
            # OFF_TOPIC_UNKNOWN: Friendly human fallback + interactive selectable examples!
            intent = "OFF_TOPIC_UNKNOWN"
            if lang == "hi":
                reply = (
                    f"माफ़ कीजिए{name_suffix}, मैं आपका यह सवाल पूरी तरह समझ नहीं पाया 😊 "
                    "मैं आपका **Indian Railways AI Assistant** हूँ — कृपया नीचे दिए गए विकल्पों में से चुनें कि आप क्या पूछना चाहते हैं:"
                )
            elif lang == "en":
                reply = (
                    f"Hmm{name_suffix}, I didn't quite catch that 😊 "
                    "I specialize in Indian Railways trains, confirmed seats, 2-PNR splits, PNR & charting. "
                    "Pick one of these options to tell me what you'd like to do:"
                )
            else:
                reply = (
                    f"Sorry{name_suffix}, ye prompt mujhe clearly samajh nahi aaya 😊 "
                    "Main aapka **Indian Railways AI Assistant** hoon — neeche diye gaye options me se choose karein ki aap kya puchna chahte hain:"
                )
            suggested_choices = build_default_choices(lang)
            quick_suggestions = [
                "Delhi se Jodhpur kal SL 3A",
                "Delhi se Mumbai kal 3A split",
                "12952 chart",
                "Tatkal kitne baje khulta hai?",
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
        }
