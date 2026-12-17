from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.portable_nlp import PortableCharTfidfIndex


# Expand common IRCTC uppercase abbreviations so natural user queries ("ranikhet express",
# "kalka shatabdi", "goa sampark kranti", "mandore superfast") match abbreviated IRCTC names
_IRCTC_ABBREV_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bEXP(?:RESS)?\b", re.IGNORECASE), "express"),
    (re.compile(r"\bEX\b", re.IGNORECASE), "express"),
    (re.compile(r"\bSF\b", re.IGNORECASE), "superfast"),
    (re.compile(r"\bSUP(?:ER)?\b", re.IGNORECASE), "superfast"),
    (re.compile(r"\bSHTBDI\b", re.IGNORECASE), "shatabdi"),
    (re.compile(r"\bSHATABDI\b", re.IGNORECASE), "shatabdi"),
    (re.compile(r"\bSMPRK\b", re.IGNORECASE), "sampark"),
    (re.compile(r"\bSAMPARK\b", re.IGNORECASE), "sampark"),
    (re.compile(r"\bKRANTHI\b", re.IGNORECASE), "kranti"),
    (re.compile(r"\bKRANTI\b", re.IGNORECASE), "kranti"),
    (re.compile(r"\bRJDHNI\b", re.IGNORECASE), "rajdhani"),
    (re.compile(r"\bSPL\b", re.IGNORECASE), "special"),
    (re.compile(r"\bPASS(?:ENGER)?\b", re.IGNORECASE), "passenger"),
    (re.compile(r"\bINT(?:ERCITY)?\b", re.IGNORECASE), "intercity"),
    (re.compile(r"\bJNSHTBDI\b", re.IGNORECASE), "jan shatabdi"),
    (re.compile(r"\bGARIBRATH\b", re.IGNORECASE), "garib rath"),
    (re.compile(r"\bVANDEBHARAT\b", re.IGNORECASE), "vande bharat"),
    (re.compile(r"\bDOUBLE\s*DECKER\b", re.IGNORECASE), "double decker"),
    (re.compile(r"\bDURONTO\b", re.IGNORECASE), "duronto"),
    (re.compile(r"\bHUMSAFAR\b", re.IGNORECASE), "humsafar"),
)

_GENERIC_TRAIN_SUFFIXES = frozenset(
    {
        "express", "exp", "ex", "mail", "superfast", "sf", "sup", "passenger",
        "pass", "special", "spl", "train", "trains", "local", "memu", "demu",
        "fast", "link", "slip", "ac", "एक्सप्रेस", "मेल", "सुपरफास्ट", "ट्रेन",
    }
)

_GENERIC_TRAIN_CATEGORIES = frozenset(
    {
        "rajdhani", "shatabdi", "vande bharat", "duronto", "garib rath",
        "tejas", "humsafar", "sampark kranti", "jan shatabdi", "superfast",
        "double decker", "intercity",
    }
)

# Common Hindi/Devanagari popular train names -> English/canonical equivalent
_HI_TRAIN_TRANSLIT: dict[str, str] = {
    "रानीखेत": "ranikhet",
    "मंडोर": "mandore",
    "आश्रम": "ashram",
    "अरावली": "aravali",
    "राजधानी": "rajdhani",
    "शताब्दी": "shatabdi",
    "वंदे भारत": "vande bharat",
    "दुरंतो": "duronto",
    "गरीब रथ": "garib rath",
    "तेजस": "tejas",
    "हमसफर": "humsafar",
    "संपर्क क्रांति": "sampark kranti",
    "संपूर्ण क्रांति": "sampoorna kranti",
    "पश्चिम": "paschim",
    "मरुधर": "marudhar",
    "इंटरसिटी": "intercity",
    "पूजा": "pooja",
    "पुष्पक": "pushpak",
    "गोल्डन टेंपल": "golden temple",
    "कालका": "kalka",
    "चेतक": "chetak",
    "मेवाड़": "mewar",
    "अवध": "avadh",
    "काशी": "kashi",
    "शिवगंगा": "shiv ganga",
    "महाबोधि": "mahabodhi",
    "पूर्व": "poorva",
    "मगध": "magadh",
    "विक्रमशिला": "vikramshila",
    "स्वर्ण जयंती": "swarna jayanti",
}


def normalize_train_text(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).strip().lower()
    for hi_term, en_term in _HI_TRAIN_TRANSLIT.items():
        if hi_term in s:
            s = s.replace(hi_term, f" {en_term} ")
    s = re.sub(r"[^\w\s]", " ", s)
    for rx, repl in _IRCTC_ABBREV_MAP:
        s = rx.sub(repl, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_train_suffixes(norm_text: str) -> str:
    words = [w for w in norm_text.split() if w not in _GENERIC_TRAIN_SUFFIXES]
    return " ".join(words).strip()


@dataclass(frozen=True)
class TrainRecord:
    number: str
    name: str
    norm_name: str
    core_name: str
    classes: tuple[str, ...]


class TrainNameIndex:
    """Fast fuzzy + abbreviation-aware index over all IRCTC trains (5,159+ trains)."""

    def __init__(self, trains: list[TrainRecord]) -> None:
        self.trains: list[TrainRecord] = trains
        self.by_number: dict[str, TrainRecord] = {t.number: t for t in trains}

        # Group direction pairs / same-name trains under core_name & norm_name
        exact_map: dict[str, list[str]] = {}
        corpus_terms: list[str] = []
        corpus_numbers: list[list[str]] = []

        core_groups: dict[str, list[str]] = {}
        norm_groups: dict[str, list[str]] = {}
        for t in trains:
            if t.norm_name and len(t.norm_name) >= 3:
                norm_groups.setdefault(t.norm_name, []).append(t.number)
            if t.core_name and len(t.core_name) >= 3:
                core_groups.setdefault(t.core_name, []).append(t.number)

        for key, nums in norm_groups.items():
            exact_map[key] = nums
            corpus_terms.append(key)
            corpus_numbers.append(nums)

        for key, nums in core_groups.items():
            if key not in exact_map:
                exact_map[key] = nums
                corpus_terms.append(key)
                corpus_numbers.append(nums)
            else:
                # Merge any extra direction pair numbers
                merged = list(dict.fromkeys([*exact_map[key], *nums]))
                exact_map[key] = merged

        self.exact_map: dict[str, list[str]] = exact_map
        self.known_train_words: frozenset[str] = frozenset(
            w
            for term in core_groups
            for w in term.split()
            if len(w) >= 4 and w not in _GENERIC_TRAIN_SUFFIXES
        )

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            sublinear_tf=True,
            dtype=np.float32,
        )
        tfidf_matrix = vectorizer.fit_transform(corpus_terms)
        self._tfidf_index = PortableCharTfidfIndex.from_sklearn_vectorizer(
            vectorizer, tfidf_matrix
        )
        self._corpus_terms: tuple[str, ...] = tuple(corpus_terms)
        self._corpus_numbers: tuple[tuple[str, ...], ...] = tuple(
            tuple(nums) for nums in corpus_numbers
        )

    @classmethod
    def from_json_file(cls, path: Path) -> "TrainNameIndex":
        raw_list = json.loads(path.read_text(encoding="utf-8"))
        trains: list[TrainRecord] = []
        seen: set[str] = set()
        for raw in raw_list:
            num = str(raw.get("trainNumber") or raw.get("trainNo") or "").strip()
            name = str(raw.get("trainName") or raw.get("name") or "").strip()
            if not num or not name or num in seen:
                continue
            seen.add(num)
            norm = normalize_train_text(name)
            core = strip_train_suffixes(norm)
            classes = tuple(
                str(c).strip().upper()
                for c in (raw.get("avlClasses") or [])
                if str(c).strip()
            )
            trains.append(
                TrainRecord(
                    number=num,
                    name=name,
                    norm_name=norm,
                    core_name=core,
                    classes=classes,
                )
            )
        return cls(trains)

    def resolve_train_query(
        self,
        query: str,
        *,
        max_matches: int = 8,
    ) -> dict[str, Any] | None:
        """Resolve a user train name mention (e.g. 'ranikhet express', 'mandor exp', 'रानीखेत')
        to canonical hint, display name, and matching IRCTC train numbers."""
        norm = normalize_train_text(query)
        core = strip_train_suffixes(norm)
        if not core or len(core) < 3:
            return None

        # Check generic category first ("rajdhani", "shatabdi", "vande bharat", etc.)
        if core in _GENERIC_TRAIN_CATEGORIES:
            return {
                "trainNameHint": core,
                "matchedTrainName": core.title(),
                "matchedTrainNumbers": [],
                "isCategory": True,
                "score": 0.99,
            }

        # 1. Exact match on core or full normalized name
        for key in (core, norm):
            if key in self.exact_map:
                nums = self.exact_map[key][:max_matches]
                rep = self.by_number[nums[0]]
                return {
                    "trainNameHint": core,
                    "matchedTrainName": rep.name,
                    "matchedTrainNumbers": list(nums),
                    "isCategory": False,
                    "score": 0.99,
                }

        # 2. Substring word match for distinctive single/multi-word core names (e.g. "ranikhet" -> "RANIKHET EXP")
        core_words = core.split()
        if len(core_words) >= 1 and len(core) >= 4:
            sub_matches: list[tuple[float, str]] = []
            for t in self.trains:
                if not t.core_name:
                    continue
                if all(w in t.core_name.split() for w in core_words):
                    # Exact token subset match (e.g. "mandore" in "mandore superfast", "ranikhet" in "ranikhet")
                    ratio = len(core) / max(len(t.core_name), 1)
                    sub_matches.append((0.88 + 0.10 * min(1.0, ratio), t.number))
            if 1 <= len(sub_matches) <= 12:
                sub_matches.sort(key=lambda x: x[0], reverse=True)
                nums = [num for _, num in sub_matches[:max_matches]]
                rep = self.by_number[nums[0]]
                return {
                    "trainNameHint": core,
                    "matchedTrainName": rep.name,
                    "matchedTrainNumbers": nums,
                    "isCategory": False,
                    "score": round(sub_matches[0][0], 4),
                }

        # 3. Char n-gram TF-IDF + SequenceMatcher fuzzy retrieval (handles typos like "raniket", "mandore" vs "mandor")
        scores = self._tfidf_index.cosine_similarities(core)
        if scores is None:
            return None
        top_k = min(20, len(scores))
        top_indices = np.argpartition(-scores, top_k - 1)[:top_k]

        best_score = 0.0
        best_nums: tuple[str, ...] = ()
        best_term = ""
        for idx in top_indices:
            tfidf_sim = float(scores[idx])
            if tfidf_sim < 0.25:
                continue
            term = self._corpus_terms[idx]
            term_core = strip_train_suffixes(term) or term
            seq_sim = SequenceMatcher(None, core, term_core).ratio()
            len_ratio = min(len(core), len(term_core)) / max(len(core), len(term_core), 1)
            combined = 0.45 * tfidf_sim + 0.47 * seq_sim + 0.08 * len_ratio
            if combined > best_score and seq_sim >= 0.72:
                best_score = combined
                best_nums = self._corpus_numbers[idx]
                best_term = term_core

        if best_nums and best_score >= 0.66:
            rep = self.by_number[best_nums[0]]
            return {
                "trainNameHint": best_term or core,
                "matchedTrainName": rep.name,
                "matchedTrainNumbers": list(best_nums[:max_matches]),
                "isCategory": False,
                "score": round(min(0.97, best_score), 4),
            }
        return None
