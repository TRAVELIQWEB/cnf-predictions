"""10-Lakh (1,000,000+) Streaming Multilingual Indian Railways Mega-Dataset Generator & Trainer.

Generates 1,000,000+ diverse, realistic Hinglish / Hindi / Marathi / English prompts covering:
- All 39 conversation intents (including new HOW_IT_WORKS, HUMAN_PERSONAL_QA, SEARCH_GUIDE)
- In-chat booking form edits: No Food / Veg / Non-Veg / Jain, Clear All Passengers,
  Switch Train, Change Class, Change Quota, Boarding, Mobile, Berth, Auto-Upgrade, Undo, Repeat Pax
- Real Indian Railway stations (from station_master.json) + real trains (from trains.json)
- Realistic Indian keyboard typos (decemver, confrim, sliper, tatkl, jodhpoor, 30 tarikh, 25/12)
- Massive hard-negative non-rail conversational corpus (OFF_TOPIC_UNKNOWN) so false train searches drop near 0%
- Streams mini-batches through SGDClassifier(loss='log_loss').partial_fit() -> exports 100% portable
  pure-NumPy PortableWordCharVectorizer + PortableLinearClassifier (sklearn_objs=0!).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.conversation_model import RailConversationModel  # noqa: E402
from app.portable_nlp import PortableLinearClassifier, PortableWordCharVectorizer  # noqa: E402
from scripts.train_conversation_model import INTENT_SEEDS, _audit_zero_sklearn  # noqa: E402

# Extra rich intents added beyond base 36
EXTRA_INTENT_SEEDS: dict[str, list[str]] = {
    "HOW_IT_WORKS": [
        "kaise kaam karte ho",
        "tum kaise kam krte ho",
        "kase kam krte ho",
        "ye ai kaise kaam karta hai",
        "how do you work",
        "how does this rail ai work",
        "tumhara working process kya hai",
        "explain how you find confirmed seats",
        "तुम कैसे काम करते हो",
        "तुम्ही कसे काम करता",
    ],
    "HUMAN_PERSONAL_QA": [
        "tum insaan ho ya robot",
        "are you human or robot",
        "tum kahan rehte ho",
        "where do you live",
        "tumhari age kya hai",
        "how old are you",
        "kya tum thakte ho",
        "do you sleep or eat",
        "kya tum real ho",
        "tumhari shaadi hui kya",
    ],
    "SEARCH_GUIDE": [
        "search",
        "search karo",
        "train search",
        "new search",
        "new route search",
        "find trains",
        "check trains",
        "trains khojo",
    ],
}

# Expanded rich seed additions for existing intents (food, clear all, train/class/quota edits, etc.)
AUGMENTED_SEEDS: dict[str, list[str]] = {
    "FORM_EDIT_HELP": [
        "mujhe food nhi lena hai",
        "food nahi chahiye",
        "no food krdo",
        "khana mat lo",
        "meal hata do",
        "veg food chahiye",
        "non veg meal krdo",
        "jain food lga do",
        "sare passenger clear krdo",
        "sab passenger hata do",
        "clear all passengers",
        "sabko delete krdo",
        "form khali krdo",
        "train change kro",
        "dusri train select kro",
        "train 12958 krdo",
        "2nd train lga do",
        "class change kro",
        "class 2A krdo",
        "sleeper class krdo",
        "3A me change kro",
        "quota change kro",
        "quota tatkal krdo",
        "quata change kro",
        "senior citizen quota lga do",
        "ladies quota krdo",
        "general quota krdo",
        "auto upgrade on krdo",
        "book if confirm on krdo",
        "insurance hata do",
        "boarding station DLI krdo",
        "mobile 9876543210 krdo",
        "passenger 2 ko hata do",
        "duplicate hatao",
        "undo krdo",
        "pichle booking wale passengers bhar do",
        "repeat passengers",
    ],
    "BOT_PERSONALITY": [
        "tum koun ho",
        "tum kon ho",
        "aap kaun ho",
        "who are you",
        "tell me about yourself",
        "apna introduction do",
        "tumhe kisne banaya",
        "coderlala technologies ka ai ho kya",
        "तुम कौन हो",
    ],
    "CAPABILITIES": [
        "kya kya kr skte ho",
        "tum kya kya kar sakte ho",
        "what all can you do",
        "apne features batao",
        "kya madad kar sakte ho",
        "तुम्ही काय करू शकता",
    ],
    "OFF_TOPIC_UNKNOWN": [
        "can u convert time ist to indian time zone",
        "convert 500 usd to inr",
        "monday to friday office timings kya rakhu",
        "9am to 6pm shift me neend aati hai",
        "subah se shaam tak kaam chal raha hai",
        "compare iphone to samsung konsa lu",
        "tell me a story from ramayana to mahabharata",
        "ghar se office bhot door hai yaar",
        "listen to arijit singh songs",
        "step by step guide from zero to hero",
        "how to handle angry customer politely",
        "ratio 2 to 5 ka percentage kya hoga",
        "send email to boss for sick leave",
        "explain quantum physics in simple words",
        "aaj cricket match ka kya scene hai",
        "python me async await kaise kaam karta hai",
        "best diet plan for weight loss",
        "yaar aaj office me kaafi stress ho gaya hai koi idea do",
        "mera client first time ac 3 tier me overnight travel kar raha hai packing tips do",
        "top 3 scenic railway routes in india monsoon winter",
    ],
}

_TYPO_SWAPS = [
    ("confirm", ["confrim", "confrm", "cnfrm", "confirmd", "cnf"]),
    ("sleeper", ["sliper", "sleper", "slpr", "sleepr"]),
    ("tatkal", ["tatkl", "ttkal", "tatkaal"]),
    ("december", ["decemver", "decmber", "decembr", "dec"]),
    ("february", ["feburary", "febuary", "februry", "feb"]),
    ("november", ["novmber", "novembr", "nov"]),
    ("january", ["janury", "januray", "jan"]),
    ("october", ["octber", "octobr", "oct"]),
    ("september", ["septmber", "setember", "sep"]),
    ("available", ["availble", "avalable", "avilable", "avl"]),
    ("passenger", ["pasenger", "passanger", "pax"]),
    ("quota", ["quata", "qota", "qouta"]),
    ("change", ["chnge", "chng", "badal", "badlo"]),
    ("karo", ["kro", "krdo", "kardo", "kr"]),
    ("nahi", ["nhi", "nai", "na"]),
    ("batao", ["btao", "bta", "btaiye"]),
    ("dekho", ["dkho", "dikhao", "dikha"]),
]

_PREFIXES = [
    "", "", "", "",
    "bhai ", "yaar ", "sir ", "please ", "plz ", "pls ", "ji ",
    "sun ", "suno ", "hey ", "arre ", "ek kaam karo ", "zara ",
    "mujhko ", "mujhe ", "bro ", "boss ",
]
_SUFFIXES = [
    "", "", "", "",
    " please", " plz", " bhai", " yaar", " sir", " ji",
    " jaldi", " turant", " abhi", " fast", " asap", " ?", "!",
]

_MONTHS_WITH_TYPOS = [
    "jan", "january", "janury", "feb", "february", "feburary",
    "mar", "march", "apr", "april", "may", "jun", "june",
    "jul", "july", "aug", "august", "sep", "september", "septmber",
    "oct", "october", "octber", "nov", "november", "novmber",
    "dec", "december", "decemver", "tarikh", "tareekh", "ko",
    "दिसंबर", "जनवरी", "फरवरी", "डिसेंबर",
]

_NON_RAIL_TOPICS = [
    "office stress", "gym routine", "diet plan", "weekend movie", "cricket match",
    "stock market", "mutual fund", "iphone vs samsung", "laptop recommendation",
    "python code", "sql query", "email draft", "leave application", "boss meeting",
    "impatient client handling", "travel agency growth", "marketing tips",
    "whatsapp status", "instagram reels", "weather forecast", "currency usd to inr",
    "time zone ist to utc", "english grammar", "hindi translation", "packing checklist",
    "scenic hill stations", "monsoon photography", "chai vs coffee", "sleep tips",
    "morning walk", "yoga poses", "resume tips", "interview prep", "sales pitch",
    "customer feedback", "gst calculation", "excel formula", "pdf merge", "wifi slow",
]
_NON_RAIL_TEMPLATES = [
    "yaar {topic} ke baare me kuch smart tips batao",
    "can you help me with {topic} in simple points",
    "{topic} kaise improve kar sakte hain batao",
    "mujhe {topic} par 3 best ideas chahiye",
    "aajkal {topic} bahut chal raha hai, tumhara kya opinion hai",
    "tell me something useful about {topic}",
    "{topic} ke liye koi acha sa plan suggest karo",
    "how to handle {topic} calmly without stress",
    "bhai {topic} me sabse badi galti kya hoti hai",
    "explain {topic} in short hinglish",
    "monday to friday {topic} kaise manage karein",
    "9am to 6pm shift me {topic} ka time nahi milta",
    "subah se shaam tak {topic} chal raha hai yaar",
    "compare {topic} with normal routine",
]

_PAX_FIRST = [
    "Rohit", "Amit", "Rahul", "Priya", "Neha", "Ramesh", "Sunita", "Ankit",
    "Pooja", "Suresh", "Kiran", "Manish", "Kavita", "Deepak", "Meena", "Vikas",
    "Nitin", "Anjali", "Sanjay", "Rekha", "Arjun", "Divya", "Pankaj", "Gaurav",
]
_PAX_LAST = [
    "Verma", "Sharma", "Gupta", "Patel", "Singh", "Joshi", "Mehta", "Nair",
    "Yadav", "Jain", "Agarwal", "Kumar", "Devi", "Rao", "Mishra", "Chauhan",
]


def _inject_typo(text: str, rng: random.Random, prob: float = 0.25) -> str:
    if rng.random() > prob:
        return text
    low = text.lower()
    for word, variants in _TYPO_SWAPS:
        if word in low and rng.random() < 0.55:
            repl = rng.choice(variants)
            idx = low.find(word)
            return text[:idx] + repl + text[idx + len(word) :]
    # Subtle character drop/swap on a long word
    words = text.split()
    cands = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha() and w.isascii()]
    if cands:
        wi = rng.choice(cands)
        w = words[wi]
        pos = rng.randint(1, len(w) - 2)
        if rng.random() < 0.5:
            words[wi] = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
        else:
            words[wi] = w[:pos] + w[pos + 1 :]
        return " ".join(words)
    return text


def _load_rail_vocab() -> tuple[list[str], list[str], list[str]]:
    major_cities = [
        "Delhi", "New Delhi", "NDLS", "DLI", "NZM", "ANVT", "Mumbai", "MMCT", "CSMT", "LTT", "BDTS",
        "Jaipur", "JP", "Jodhpur", "JU", "Ahmedabad", "ADI", "Pune", "PUNE", "Patna", "PNBE",
        "Lucknow", "LKO", "Varanasi", "BSB", "Kanpur", "CNB", "Prayagraj", "PRYJ", "Agra", "AGC",
        "Howrah", "HWH", "Kolkata", "KOAA", "Chennai", "MAS", "Bangalore", "SBC", "Hyderabad", "SC",
        "Surat", "ST", "Nagpur", "NGP", "Indore", "INDB", "Bhopal", "BPL", "Udaipur", "UDZ",
        "Bikaner", "BKN", "Ajmer", "AII", "Kota", "KOTA", "Amritsar", "ASR", "Chandigarh", "CDG",
        "Dehradun", "DDN", "Haridwar", "HW", "Gorakhpur", "GKP", "Samastipur", "SPJ", "Gaya", "GAYA",
        "Ranchi", "RNC", "Bhubaneswar", "BBS", "Guwahati", "GHY", "Goa", "MAO", "Kochi", "ERS",
        "दिल्ली", "मुंबई", "जयपुर", "जोधपुर", "जोधपूर", "पुणे", "पटना", "लखनऊ", "अहमदाबाद", "बनारस",
    ]
    station_names: list[str] = list(major_cities)
    station_path = PROJECT_ROOT / "data" / "station_master.json"
    if station_path.is_file():
        try:
            raw = json.loads(station_path.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("stations") or []
            for st in items:
                if isinstance(st, dict):
                    nm = str(st.get("stationName") or st.get("name") or "").strip()
                    cd = str(st.get("stationCode") or st.get("code") or "").strip()
                    if nm and len(nm) >= 3:
                        station_names.append(nm.title())
                    if cd and 2 <= len(cd) <= 5:
                        station_names.append(cd.upper())
        except Exception:
            pass

    train_names = [
        "Rajdhani Express", "Shatabdi Express", "Vande Bharat", "Duronto Express",
        "Ranikhet Express", "Swarn Nagari", "Mandore Express", "Garib Rath",
        "August Kranti", "Golden Temple Mail", "Paschim Express", "Punjab Mail",
        "12952", "12958", "12461", "22482", "12951", "12301", "12002", "12249",
    ]
    trains_path = PROJECT_ROOT / "data" / "trains.json"
    if trains_path.is_file():
        try:
            raw_t = json.loads(trains_path.read_text(encoding="utf-8"))
            t_list = raw_t if isinstance(raw_t, list) else raw_t.get("trains") or []
            for tr in t_list[:2000]:
                if isinstance(tr, dict):
                    tno = str(tr.get("trainNumber") or tr.get("number") or "").strip()
                    tnm = str(tr.get("trainName") or tr.get("name") or "").strip()
                    if tno and len(tno) == 5:
                        train_names.append(tno)
                    if tnm and len(tnm) >= 4:
                        train_names.append(tnm.title())
        except Exception:
            pass

    return major_cities, station_names, train_names


def build_merged_seeds() -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for k, vals in INTENT_SEEDS.items():
        merged[k] = list(vals)
    for k, vals in EXTRA_INTENT_SEEDS.items():
        merged[k] = list(vals)
    for k, vals in AUGMENTED_SEEDS.items():
        merged.setdefault(k, []).extend(vals)
    return merged


class MegaPromptStream:
    """Streams balanced, high-diversity synthetic prompts up to 1,000,000+ samples in tiny RAM."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.seeds = build_merged_seeds()
        self.intents = sorted(self.seeds.keys())
        self.major_cities, self.all_stations, self.trains = _load_rail_vocab()

        # Assign realistic production weights (TRAIN_SEARCH, FORM_EDIT_HELP, BOOK_COMMAND, OFF_TOPIC_UNKNOWN get extra richness!)
        self.weights: list[float] = []
        for intent in self.intents:
            if intent == "TRAIN_SEARCH":
                self.weights.append(18.0)
            elif intent == "OFF_TOPIC_UNKNOWN":
                self.weights.append(11.0)
            elif intent == "FORM_EDIT_HELP":
                self.weights.append(8.0)
            elif intent == "BOOK_COMMAND":
                self.weights.append(5.5)
            elif intent in {"GREETING", "BOT_PERSONALITY", "HOW_IT_WORKS", "CAPABILITIES", "HUMAN_PERSONAL_QA", "SEARCH_GUIDE"}:
                self.weights.append(2.5)
            else:
                self.weights.append(1.5)

    def _gen_train_search(self) -> str:
        r = self.rng
        kind = r.random()
        if kind < 0.58:
            # Full route with rich variation (major + all stations, dates, typos, classes, quotas, splits)
            pool = self.major_cities if r.random() < 0.72 else self.all_stations
            c1 = r.choice(pool)
            c2 = r.choice(pool)
            while c2 == c1:
                c2 = r.choice(pool)
            conn = r.choice([" se ", " to ", " -> ", " → ", " से ", " ते "])
            date_part = r.choice([
                "", " kal", " parso", " aaj", " tomorrow", " today",
                f" {r.randint(1, 28)} {r.choice(_MONTHS_WITH_TYPOS)}",
                f" {r.randint(1, 28)}/{r.randint(1, 12)}",
                f" {r.randint(1, 28)}-{r.randint(1, 12)}-2026",
            ])
            cls_part = r.choice(["", " SL", " 3A", " 2A", " 1A", " 3E", " CC", " sleeper", " ac"])
            extra = r.choice([
                "", " confirm", " confirmed", " confirm ticket", " split 2 pnr",
                " tatkal", " only available", " train", " fastest", " morning", " night",
            ])
            txt = f"{r.choice(_PREFIXES)}{c1}{conn}{c2}{date_part}{cls_part}{extra}{r.choice(_SUFFIXES)}".strip()
            return _inject_typo(txt, r, 0.30)
        if kind < 0.78:
            # Follow-up date / class / quota / split refinement
            day = r.randint(1, 30)
            mon = r.choice(_MONTHS_WITH_TYPOS)
            tmpl = r.choice([
                f"{day} {mon} dekho",
                f"{day} {mon} check kro",
                f"{day}/{r.randint(1, 12)} trains dikhao",
                f"agla din check karo",
                f"parso {r.choice(['SL', '3A', '2A', '1A'])} dekho",
                f"tatkal me check kro",
                f"only confirm dikhao",
                f"split option check kro",
                f"2 pnr split dikhao",
                f"from {r.choice(['DLI', 'NZM', 'ANVT', 'DEE', 'BDTS', 'LTT'])} dekho",
                f"to {r.choice(['CSMT', 'LTT', 'BDTS', 'GADJ', 'DLI'])} check karo",
                f"return trip dikhao",
            ])
            return _inject_typo(f"{r.choice(_PREFIXES)}{tmpl}{r.choice(_SUFFIXES)}".strip(), r, 0.25)
        if kind < 0.90:
            # Train name / 5-digit chart / 10-digit PNR
            sub = r.random()
            if sub < 0.45:
                return f"{r.choice(self.trains)} {r.choice(['kal', 'tomorrow', '3A', 'SL', 'availability', 'chart'])}"
            if sub < 0.75:
                return f"{r.randint(11001, 22999)} {r.choice(['chart', 'chart time', 'charting time', 'kab chalti hai'])}"
            return str(r.randint(2100000000, 8999999999))
        # WhatsApp multi-line passenger + route paste
        c1, c2 = r.sample(self.major_cities[:30], 2)
        p1 = f"{r.choice(_PAX_FIRST)} {r.choice(_PAX_LAST)} {r.randint(18, 72)} {r.choice(['M', 'F'])} {r.choice(['LB', 'UB', 'SL', ''])}"
        p2 = f"{r.choice(_PAX_FIRST)} {r.choice(_PAX_LAST)} {r.randint(18, 72)} {r.choice(['M', 'F'])}"
        mob = f"9{r.randint(100000000, 999999999)}"
        return f"From: {c1}\nTo: {c2}\nDOJ: {r.randint(1,28)} {r.choice(['Dec', 'Jan', 'Feb'])}\nClass: {r.choice(['3A', '2A', 'SL'])}\n1. {p1}\n2. {p2}\nMob: {mob}"

    def _gen_form_edit(self) -> str:
        r = self.rng
        kind = r.random()
        if kind < 0.22:
            # Food / Meal commands
            txt = r.choice([
                "mujhe food nhi lena hai",
                "food nahi chahiye",
                "no food krdo",
                "khana mat lo",
                "meal hata do",
                "bina food ke book kro",
                "without food",
                "veg food krdo",
                "non veg meal chahiye",
                "jain food lga do",
                "food chahiye veg",
                "no meal please",
            ])
        elif kind < 0.40:
            # Clear / Remove / Dedup / Undo / Repeat
            txt = r.choice([
                "sare passenger clear krdo",
                "sab passenger hata do",
                "clear all passengers",
                "sabko delete krdo",
                "form khali krdo",
                f"passenger {r.randint(1, 6)} hata do",
                f"remove passenger {r.randint(1, 6)}",
                "duplicate hatao",
                "remove duplicates",
                "undo krdo",
                "pichle booking wale passengers bhar do",
                "repeat passengers",
            ])
        elif kind < 0.62:
            # Train / Class / Quota change
            txt = r.choice([
                "train change kro",
                "dusri train select kro",
                f"train {r.randint(12001, 22999)} krdo",
                f"{r.choice(['2nd', '3rd', 'dusri', 'pehli'])} train lga do",
                "class change kro",
                f"class {r.choice(['SL', '3E', '3A', '2A', '1A', 'CC'])} krdo",
                f"{r.choice(['sleeper', '2A', '3A', '1A'])} me change kro",
                "quota change kro",
                "quata change kro",
                f"quota {r.choice(['GN', 'TQ', 'SS', 'LD', 'tatkal', 'ladies', 'senior citizen', 'general'])} krdo",
                "auto upgrade on krdo",
                "book if confirm on krdo",
                "insurance hata do",
                f"boarding {r.choice(['DLI', 'NZM', 'NDLS', 'DEE', 'BVI', 'KYN'])} krdo",
                f"mobile 9{r.randint(100000000, 999999999)}",
            ])
        else:
            # Passenger add / patch / replace
            fn1, ln1 = r.choice(_PAX_FIRST), r.choice(_PAX_LAST)
            fn2, ln2 = r.choice(_PAX_FIRST), r.choice(_PAX_LAST)
            age1, age2 = r.randint(18, 70), r.randint(18, 70)
            g1, g2 = r.choice(["M", "F", "male", "female"]), r.choice(["M", "F"])
            berth = r.choice(["lower", "upper", "side lower", "middle", "LB", "UB", "SL"])
            txt = r.choice([
                f"name {fn1} {ln1} age {age1} {g1} {berth}",
                f"sirf {fn1} {ln1} {age1} {g1} aur {fn2} {ln2} {age2} {g2} rakho",
                f"passenger {r.randint(1, 5)} ka naam {fn1} {ln1} krdo",
                f"{fn1} ka berth {berth} krdo",
                f"{fn1} ki age {age1} krdo",
                f"add passenger {fn1} {ln1} {age1} {g1}",
                r.choice(self.seeds["FORM_EDIT_HELP"]),
            ])
        return _inject_typo(f"{r.choice(_PREFIXES)}{txt}{r.choice(_SUFFIXES)}".strip(), r, 0.28)

    def _gen_off_topic(self) -> str:
        r = self.rng
        if r.random() < 0.72:
            topic = r.choice(_NON_RAIL_TOPICS)
            tmpl = r.choice(_NON_RAIL_TEMPLATES)
            txt = tmpl.format(topic=topic)
        else:
            txt = r.choice(self.seeds["OFF_TOPIC_UNKNOWN"])
        return _inject_typo(f"{r.choice(_PREFIXES)}{txt}{r.choice(_SUFFIXES)}".strip(), r, 0.22)

    def sample_batch(self, batch_size: int) -> tuple[list[str], list[str]]:
        r = self.rng
        chosen_intents = r.choices(self.intents, weights=self.weights, k=batch_size)
        texts: list[str] = []
        for intent in chosen_intents:
            if intent == "TRAIN_SEARCH":
                texts.append(self._gen_train_search())
            elif intent == "FORM_EDIT_HELP":
                texts.append(self._gen_form_edit())
            elif intent == "OFF_TOPIC_UNKNOWN":
                texts.append(self._gen_off_topic())
            else:
                base = r.choice(self.seeds[intent])
                txt = f"{r.choice(_PREFIXES)}{base}{r.choice(_SUFFIXES)}".strip()
                texts.append(_inject_typo(txt, r, 0.24))
        return texts, chosen_intents


def main() -> None:
    parser = argparse.ArgumentParser(description="Train portable conversation_model on 1,000,000+ samples.")
    parser.add_argument("--total-samples", type=int, default=1_000_000, help="Total training samples (default: 1,000,000)")
    parser.add_argument("--batch-size", type=int, default=25_000, help="Mini-batch size for partial_fit")
    parser.add_argument("--vocab-samples", type=int, default=60_000, help="Stratified samples to fit TF-IDF vocabulary")
    parser.add_argument("--val-samples", type=int, default=25_000, help="Fresh unseen validation samples")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "conversation_model.joblib")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "data" / "mega_1m_training_report.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[MEGA-1M] Starting 10-Lakh ({args.total_samples:,}) dataset generation & training...")

    vocab_stream = MegaPromptStream(seed=101)
    vocab_texts, _ = vocab_stream.sample_batch(args.vocab_samples)
    # Guarantee every canonical seed string is in the vocabulary
    for vals in vocab_stream.seeds.values():
        vocab_texts.extend(vals)

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=7500,
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=9500,
        sublinear_tf=True,
        lowercase=True,
    )
    union = FeatureUnion([("word", word_vec), ("char", char_vec)])
    union.fit(vocab_texts)
    n_feats = len(word_vec.vocabulary_) + len(char_vec.vocabulary_)
    print(f"[MEGA-1M] Vocabulary fitted on {len(vocab_texts):,} prompts -> {n_feats:,} features in {time.perf_counter() - t0:.1f}s")

    # Fresh unseen held-out validation set (independent seed=9999)
    val_stream = MegaPromptStream(seed=9999)
    X_val_texts, y_val = val_stream.sample_batch(args.val_samples)
    X_val = union.transform(X_val_texts)

    # Stream 1,000,000+ training samples through out-of-core SGDClassifier(loss='log_loss')
    train_stream = MegaPromptStream(seed=42)
    all_classes = np.array(train_stream.intents)
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=8e-6,
        learning_rate="optimal",
        random_state=42,
    )

    label_counts: Counter[str] = Counter()
    seen_total = 0
    batch_num = 0
    while seen_total < args.total_samples:
        cur_bs = min(args.batch_size, args.total_samples - seen_total)
        bx_texts, by = train_stream.sample_batch(cur_bs)
        # Anchor canonical seed phrases in first & final batch for rock-solid exact recall
        if batch_num == 0 or seen_total + cur_bs >= args.total_samples:
            for intent_k, vals in train_stream.seeds.items():
                bx_texts.extend(vals * 4)
                by.extend([intent_k] * (len(vals) * 4))
        X_b = union.transform(bx_texts)
        if batch_num == 0:
            clf.partial_fit(X_b, by, classes=all_classes)
        else:
            clf.partial_fit(X_b, by)
        label_counts.update(by)
        seen_total += cur_bs
        batch_num += 1
        if batch_num % 10 == 0 or seen_total >= args.total_samples:
            elapsed = time.perf_counter() - t0
            print(f"[MEGA-1M] Trained {seen_total:,}/{args.total_samples:,} samples ({elapsed:.1f}s elapsed)")

    # Evaluate on 25,000 unseen validation samples
    val_preds = clf.predict(X_val)
    val_acc = float(accuracy_score(y_val, val_preds))
    val_macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
    print(f"[MEGA-1M] Validation ({args.val_samples:,} unseen): acc={val_acc:.4f} | macro_f1={val_macro_f1:.4f}")

    # Convert to 100% pure-NumPy portable model (zero sklearn objects!)
    model = RailConversationModel()
    model.vectorizer_ = PortableWordCharVectorizer.from_sklearn_feature_union(union)
    model.intent_clf_ = PortableLinearClassifier.from_sklearn(clf)
    now_iso = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model.model_version = f"conv-1m-{now_iso}"
    model.trained_at = datetime.now(timezone.utc).isoformat()
    model.metrics = {
        "train_samples": int(sum(label_counts.values())),
        "requested_samples": args.total_samples,
        "val_samples": args.val_samples,
        "num_intents": len(all_classes),
        "num_features": n_feats,
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_macro_f1, 4),
    }

    bad = _audit_zero_sklearn(model)
    if bad:
        raise RuntimeError(f"Non-portable sklearn objects found: {bad[:5]}")

    # Atomic save to models/conversation_model.joblib
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".conv1m.", suffix=".tmp", dir=args.output.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        joblib.dump(model, tmp_path, compress=3)
        tmp_path.replace(args.output)
    finally:
        tmp_path.unlink(missing_ok=True)

    size_kb = args.output.stat().st_size / 1024.0
    total_sec = time.perf_counter() - t0

    report = {
        "model_version": model.model_version,
        "trained_at": model.trained_at,
        "output_path": str(args.output),
        "artifact_size_kb": round(size_kb, 1),
        "training_seconds": round(total_sec, 1),
        "metrics": model.metrics,
        "sklearn_objects_in_artifact": 0,
        "intent_sample_counts": dict(sorted(label_counts.items())),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[MEGA-1M] DONE! Saved {args.output} ({size_kb:.1f} KB) | "
        f"samples={model.metrics['train_samples']:,} | intents={len(all_classes)} | "
        f"val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f} | sklearn_objs=0 | time={total_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
