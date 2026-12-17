from __future__ import annotations

import argparse
import json
import logging
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from app.search_nlu import RailSearchNLUModel, tokenize_prompt
from app.station_geo import StationGeoIndex, StationRecord, strip_station_suffix
from app.train_index import TrainNameIndex, TrainRecord


LOGGER = logging.getLogger("train_search_model")

_DATE_PHRASES_EN = [
    "today", "tomorrow", "towmrow", "tommorow", "tmrw", "for tomorrow", "for towmrow",
    "day after tomorrow", "on 20 dec", "25 dec", "on 15 jan", "next monday", "next friday", "",
]
_DATE_PHRASES_HINGLISH = [
    "aaj", "aaj ki", "kal", "kal ki", "kl ki", "parso", "parso ki", "narso",
    "20 dec ko", "25 dec ki", "agla somwar", "next day", "",
]
_DATE_PHRASES_HI = [
    "आज", "आज की", "कल", "कल की", "परसों", "परसों की", "20 दिसंबर", "25 दिसंबर", "",
]

_CLASS_PHRASES_EN = [
    ("SL", ["sleeper", "only sleeper", "sliper", "sl", "in sl"]),
    ("3A", ["3A", "3ac", "third ac", "in 3A"]),
    ("3E", ["3E", "3ac economy", "economy"]),
    ("2A", ["2A", "2ac", "second ac"]),
    ("1A", ["1A", "1ac", "first ac"]),
    ("CC", ["CC", "chair car"]),
    ("2S", ["2S", "second sitting"]),
    ("AC", ["AC", "ac train"]),
    ("", ["", "", ""]),
]
_CLASS_PHRASES_HI = [
    ("SL", ["स्लीपर", "सिर्फ स्लीपर"]),
    ("3A", ["थर्ड एसी", "3A", "3AC"]),
    ("2A", ["सेकंड एसी", "2A"]),
    ("AC", ["एसी"]),
    ("", ["", ""]),
]

_CONFIRM_POS_EN = [
    "only confirmed", "only confiremed", "only available", "confirmed only",
    "available seat", "availble only", "only cnf", "cnf ticket",
]
_CONFIRM_POS_HINGLISH = [
    "sirf confirmed", "sirf confiremed", "only confiremed", "sirf cnf",
    "pakka ticket", "sirf available", "khali seat", "available wali",
]
_CONFIRM_POS_HI = ["सिर्फ कन्फर्म", "केवल कन्फर्म", "पक्का टिकट", "उपलब्ध सीट", "खाली सीट"]
_CONFIRM_NEG = ["", "", "", "", "all trains", "sab dikhao", "wl bhi", "show all"]

_TIME_MAP: list[tuple[str, list[str], list[str]]] = [
    ("ANY", ["", "", "", "", ""], ["", "", ""]),
    ("MORNING", ["morning", "mrng", "subah", "subah ki", "savere"], ["सुबह", "सुबह की"]),
    ("AFTERNOON", ["afternoon", "dopahar", "dopahar ki"], ["दोपहर", "दोपहर की"]),
    ("EVENING", ["evening", "evng", "shaam", "shaam ki", "sham"], ["शाम", "शाम की"]),
    ("NIGHT", ["night", "overnight", "raat", "raat ki", "rat"], ["रात", "रात की"]),
]

_SORT_MAP: list[tuple[str, list[str], list[str]]] = [
    ("AVAILABILITY", ["", "", "", "", ""], ["", "", ""]),
    ("FASTEST", ["fastest", "fast", "sabse tez", "tez", "jaldi"], ["सबसे तेज", "तेज"]),
    ("CHEAPEST", ["cheapest", "cheap", "sasta", "sasti", "lowest fare", "kam kiraya"], ["सस्ता", "सबसे सस्ता"]),
    ("EARLIEST", ["earliest", "first train", "sabse pehle"], ["सबसे पहले"]),
]

_QUOTA_MAP: list[tuple[str, list[str], list[str]]] = [
    ("GN", ["", "", "", "", "", "general"], ["", "", ""]),
    ("TQ", ["tatkal", "tatkl", "tq", "tatkal quota"], ["तत्काल", "तत्काल कोटा"]),
    ("PT", ["premium tatkal", "pt"], ["प्रीमियम तत्काल"]),
    ("LD", ["ladies", "ladies quota", "ld"], ["लेडीज कोटा"]),
    ("SS", ["senior citizen", "lower berth quota", "ss"], ["सीनियर सिटीजन"]),
]

_ALT_PHRASES_POS = [
    "nearby station bhi dekho", "with nearby stations", "connecting train bhi",
    "jugaad option", "alternate station", "ya connecting train", "change train option",
    "नजदीकी स्टेशन भी", "कनेक्टिंग ट्रेन भी",
]


def _inject_typo(word: str, rng: random.Random) -> str:
    """Introduce a realistic single-character typo (drop/swap/replace) in ASCII words >= 5 chars."""
    if len(word) < 5 or not word.isascii() or not word.isalpha():
        return word
    op = rng.choice(["drop", "swap", "dup"])
    idx = rng.randint(1, len(word) - 2)
    if op == "drop":
        return word[:idx] + word[idx + 1 :]
    if op == "swap":
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
    return word[:idx] + word[idx] + word[idx:]


def _station_mention(st: StationRecord, lang: str, rng: random.Random, allow_typo: bool) -> str:
    if lang == "hi":
        hi_cands = [st.name_hi] if st.name_hi else []
        hi_cands.extend([a for a in st.aliases if any("\u0900" <= ch <= "\u097f" for ch in a)])
        if hi_cands:
            chosen = strip_station_suffix(rng.choice(hi_cands)) or hi_cands[0]
            return chosen.strip()

    en_cands = [strip_station_suffix(st.full_name) or st.full_name]
    en_cands.extend([a for a in st.aliases if a.isascii() and len(a) >= 2])
    if rng.random() < 0.18:
        return st.code
    chosen = rng.choice(en_cands).strip()
    if allow_typo and rng.random() < 0.22:
        parts = chosen.split()
        if parts:
            parts[0] = _inject_typo(parts[0], rng)
            chosen = " ".join(parts)
    return chosen


def _label_chunks(chunks: list[tuple[str, str]]) -> tuple[str, list[str], list[str]]:
    """Build prompt text and exact token-level slot labels ('FROM' | 'TO' | 'O')."""
    text_parts: list[str] = []
    tokens: list[str] = []
    labels: list[str] = []
    for chunk_text, slot in chunks:
        clean = chunk_text.strip()
        if not clean:
            continue
        text_parts.append(clean)
        chunk_toks = tokenize_prompt(clean)
        tokens.extend(chunk_toks)
        labels.extend([slot] * len(chunk_toks))
    return " ".join(text_parts), tokens, labels


def generate_synthetic_dataset(
    station_index: StationGeoIndex,
    *,
    train_index: TrainNameIndex | None = None,
    n_samples: int = 24000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    valid_stations = [st for st in station_index.stations if st.tier >= 1]
    major_stations = [st for st in valid_stations if st.tier >= 3]
    top_stations = [st for st in valid_stations if st.tier >= 4]
    hi_stations = [st for st in major_stations if st.name_hi]
    named_trains: list[TrainRecord] = (
        [t for t in train_index.trains if t.core_name and len(t.core_name) >= 4]
        if train_index is not None
        else []
    )
    hi_train_mentions = [
        "रानीखेत एक्सप्रेस", "मंडोर एक्सप्रेस", "आश्रम एक्सप्रेस", "अरावली एक्सप्रेस",
        "राजधानी एक्सप्रेस", "शताब्दी एक्सप्रेस", "वंदे भारत", "पश्चिम एक्सप्रेस",
        "मरुधर एक्सप्रेस", "गरीब रथ", "दुरंतो एक्सप्रेस", "संपर्क क्रांति",
    ]

    def pick_station(lang: str) -> StationRecord:
        r = rng.random()
        if lang == "hi" and hi_stations and r < 0.85:
            return rng.choice(hi_stations)
        if r < 0.55 and top_stations:
            return rng.choice(top_stations)
        if r < 0.85 and major_stations:
            return rng.choice(major_stations)
        return rng.choice(valid_stations)

    dataset: list[dict[str, Any]] = []
    for _ in range(n_samples):
        lang_roll = rng.random()
        lang = "en" if lang_roll < 0.38 else "hinglish" if lang_roll < 0.82 else "hi"

        src = pick_station(lang)
        dst = pick_station(lang)
        while dst.code == src.code:
            dst = pick_station(lang)

        from_txt = _station_mention(src, lang, rng, allow_typo=(lang != "hi"))
        to_txt = _station_mention(dst, lang, rng, allow_typo=(lang != "hi"))

        # Pick intents
        only_avail = 1 if rng.random() < 0.34 else 0
        if only_avail:
            confirm_txt = rng.choice(
                _CONFIRM_POS_HI if lang == "hi" else _CONFIRM_POS_HINGLISH if lang == "hinglish" else _CONFIRM_POS_EN
            )
        else:
            confirm_txt = rng.choice(_CONFIRM_NEG) if lang != "hi" else ""

        td_label, td_en, td_hi = rng.choice(_TIME_MAP)
        td_txt = rng.choice(td_hi if lang == "hi" else td_en)

        sb_label, sb_en, sb_hi = rng.choice(_SORT_MAP)
        sb_txt = rng.choice(sb_hi if lang == "hi" else sb_en)

        q_label, q_en, q_hi = rng.choice(_QUOTA_MAP)
        q_txt = rng.choice(q_hi if lang == "hi" else q_en)

        cls_choices = _CLASS_PHRASES_HI if lang == "hi" else _CLASS_PHRASES_EN
        _, cls_list = rng.choice(cls_choices)
        cls_txt = rng.choice(cls_list)

        date_txt = rng.choice(
            _DATE_PHRASES_HI if lang == "hi" else _DATE_PHRASES_HINGLISH if lang == "hinglish" else _DATE_PHRASES_EN
        )

        want_alt = 1 if rng.random() < 0.14 else 0
        alt_txt = rng.choice(_ALT_PHRASES_POS) if want_alt else ""

        # Include named train mentions in ~26% of generated training examples
        train_txt = ""
        if rng.random() < 0.26:
            if lang == "hi":
                train_txt = rng.choice(hi_train_mentions)
            elif named_trains:
                tr = rng.choice(named_trains)
                base_name = tr.core_name
                if rng.random() < 0.72:
                    suffix = rng.choice(["express", "exp", "sf", "superfast", "mail"])
                    train_txt = f"{base_name} {suffix}"
                else:
                    train_txt = base_name
            else:
                train_txt = rng.choice(["rajdhani express", "shatabdi express", "vande bharat", "ranikhet express"])

        # Choose diverse sentence templates (including inverted Hinglish/Hindi word orders & named trains!)
        if lang == "en":
            tpl = rng.randint(0, 5)
            if tpl == 0:
                chunks = [
                    (from_txt, "FROM"), ("to", "O"), (to_txt, "TO"),
                    (train_txt, "TRAIN") if train_txt else (rng.choice(["train", "trains", ""]), "O"),
                    (date_txt, "O"), (cls_txt, "O"), (q_txt, "O"),
                    (confirm_txt, "O"), (td_txt, "O"), (sb_txt, "O"), (alt_txt, "O"),
                ]
            elif tpl == 1:
                chunks = [
                    (rng.choice(["find", "show", "book", "search"]), "O"),
                    (td_txt, "O"), (sb_txt, "O"), (cls_txt, "O"),
                    (train_txt, "TRAIN") if train_txt else ("train", "O"),
                    ("from", "O"), (from_txt, "FROM"), ("to", "O"), (to_txt, "TO"),
                    (date_txt, "O"), (q_txt, "O"), (confirm_txt, "O"), (alt_txt, "O"),
                ]
            elif tpl == 2:
                chunks = [
                    (from_txt, "FROM"), ("->", "O"), (to_txt, "TO"),
                    (train_txt, "TRAIN"), (cls_txt, "O"), (confirm_txt, "O"), (date_txt, "O"),
                    (q_txt, "O"), (td_txt, "O"), (sb_txt, "O"),
                ]
            elif tpl == 3:
                chunks = [
                    (from_txt, "FROM"), ("to", "O"), (to_txt, "TO"),
                    (train_txt, "TRAIN") if train_txt else ("train", "O"),
                    (cls_txt, "O"), ("and", "O"), (confirm_txt, "O"),
                    (date_txt, "O"), (alt_txt, "O"),
                ]
            elif tpl == 4:
                chunks = [
                    (train_txt, "TRAIN"), ("from", "O"), (from_txt, "FROM"), ("to", "O"), (to_txt, "TO"),
                    (date_txt, "O"), (cls_txt, "O"), (confirm_txt, "O"), (q_txt, "O"),
                ]
            else:
                chunks = [
                    (date_txt, "O"), (td_txt, "O"), ("train from", "O"),
                    (from_txt, "FROM"), ("to", "O"), (to_txt, "TO"),
                    (train_txt, "TRAIN"), (cls_txt, "O"), (q_txt, "O"), (confirm_txt, "O"), (sb_txt, "O"),
                ]
        elif lang == "hinglish":
            tpl = rng.randint(0, 5)
            if tpl == 0:
                chunks = [
                    (from_txt, "FROM"), ("se", "O"), (to_txt, "TO"),
                    (train_txt, "TRAIN") if train_txt else (rng.choice(["train", "trains", "gadi", ""]), "O"),
                    (cls_txt, "O"), ("and" if (cls_txt and confirm_txt and rng.random() < 0.4) else "", "O"),
                    (confirm_txt, "O"), (date_txt, "O"), (q_txt, "O"),
                    (td_txt, "O"), (sb_txt, "O"), (alt_txt, "O"),
                ]
            elif tpl == 1:
                # Inverted order: "kal ki jaipur wali train delhi se sirf sleeper"
                chunks = [
                    (date_txt, "O"), (to_txt, "TO"), ("wali train", "O"),
                    (from_txt, "FROM"), ("se", "O"), (train_txt, "TRAIN"), (cls_txt, "O"),
                    (confirm_txt, "O"), (q_txt, "O"), (td_txt, "O"), (sb_txt, "O"),
                ]
            elif tpl == 2:
                # Inverted order: "mumbai jana hai dilli se parso 3ac tatkal"
                chunks = [
                    (to_txt, "TO"), ("jana hai", "O"),
                    (from_txt, "FROM"), ("se", "O"), (train_txt, "TRAIN"), (date_txt, "O"),
                    (cls_txt, "O"), (q_txt, "O"), (confirm_txt, "O"), (alt_txt, "O"),
                ]
            elif tpl == 3:
                chunks = [
                    (td_txt, "O"), (sb_txt, "O"),
                    (train_txt, "TRAIN") if train_txt else ("train", "O"),
                    (from_txt, "FROM"), ("se", "O"), (to_txt, "TO"),
                    (date_txt, "O"), (cls_txt, "O"), (confirm_txt, "O"), (q_txt, "O"),
                    (rng.choice(["dikhao", "btao", "chahiye", ""]), "O"),
                ]
            elif tpl == 4:
                chunks = [
                    (from_txt, "FROM"), ("se", "O"), (to_txt, "TO"),
                    (train_txt, "TRAIN"), (date_txt, "O"), (cls_txt, "O"), (confirm_txt, "O"),
                ]
            else:
                chunks = [
                    (from_txt, "FROM"), ("se", "O"), (to_txt, "TO"), ("tak", "O"),
                    (train_txt, "TRAIN"), (date_txt, "O"), (cls_txt, "O"), (confirm_txt, "O"),
                    (q_txt, "O"), (td_txt, "O"), (sb_txt, "O"), (alt_txt, "O"),
                ]
        else:  # Hindi Devanagari
            tpl = rng.randint(0, 2)
            if tpl == 0:
                chunks = [
                    (from_txt, "FROM"), ("से", "O"), (to_txt, "TO"),
                    (train_txt, "TRAIN"), (date_txt, "O"), (cls_txt, "O"), (confirm_txt, "O"),
                    (q_txt, "O"), (td_txt, "O"), (sb_txt, "O"), ("ट्रेन", "O"), (alt_txt, "O"),
                ]
            elif tpl == 1:
                chunks = [
                    (date_txt, "O"), (from_txt, "FROM"), ("से", "O"), (to_txt, "TO"),
                    (train_txt, "TRAIN"), (td_txt, "O"), (sb_txt, "O"), ("ट्रेन", "O"),
                    (cls_txt, "O"), (confirm_txt, "O"), (q_txt, "O"), ("दिखाओ", "O"),
                ]
            else:
                chunks = [
                    (to_txt, "TO"), ("जाना है", "O"), (from_txt, "FROM"), ("से", "O"),
                    (train_txt, "TRAIN"), (date_txt, "O"), (cls_txt, "O"), (confirm_txt, "O"), (q_txt, "O"),
                ]

        prompt_text, toks, slot_labels = _label_chunks(chunks)
        if not prompt_text or "FROM" not in slot_labels or "TO" not in slot_labels:
            continue

        dataset.append(
            {
                "prompt": prompt_text,
                "tokens": toks,
                "slot_labels": slot_labels,
                "from_code": src.code,
                "to_code": dst.code,
                "only_available": only_avail,
                "time_of_day": td_label,
                "sort_by": sb_label,
                "quota": q_label,
                "want_alt": want_alt,
                "lang": lang,
            }
        )
    return dataset


def train_search_nlu(
    station_master_path: Path,
    output_path: Path,
    *,
    trains_path: Path | None = None,
    n_samples: int = 20000,
    seed: int = 42,
) -> dict[str, Any]:
    LOGGER.info("Loading station master from %s ...", station_master_path)
    station_index = StationGeoIndex.from_json_file(station_master_path)
    LOGGER.info("Loaded %d stations into StationGeoIndex", len(station_index.stations))

    train_index: TrainNameIndex | None = None
    if trains_path is not None and trains_path.is_file():
        LOGGER.info("Loading train master from %s ...", trains_path)
        train_index = TrainNameIndex.from_json_file(trains_path)
        LOGGER.info("Loaded %d trains into TrainNameIndex", len(train_index.trains))

    LOGGER.info("Generating %d multilingual training/evaluation examples ...", n_samples)
    dataset = generate_synthetic_dataset(
        station_index,
        train_index=train_index,
        n_samples=n_samples,
        seed=seed,
    )

    # Strict 80/20 train/test split BEFORE fitting vectorizers & classifiers
    train_rows, test_rows = train_test_split(
        dataset,
        test_size=0.2,
        random_state=seed,
        stratify=[r["lang"] for r in dataset],
    )
    LOGGER.info("Split dataset: train=%d, test=%d", len(train_rows), len(test_rows))

    eval_model = RailSearchNLUModel(station_index, train_index=train_index)
    eval_model.fit_slot_tagger(
        [r["tokens"] for r in train_rows],
        [r["slot_labels"] for r in train_rows],
    )
    eval_model.fit_intent_classifiers(
        [r["prompt"] for r in train_rows],
        y_only_available=[r["only_available"] for r in train_rows],
        y_time_of_day=[r["time_of_day"] for r in train_rows],
        y_sort_by=[r["sort_by"] for r in train_rows],
        y_quota=[r["quota"] for r in train_rows],
        y_want_alt=[r["want_alt"] for r in train_rows],
    )

    # Evaluate on held-out test set
    y_tok_true: list[str] = []
    y_tok_pred: list[str] = []
    for r in test_rows:
        pred_tags, _ = eval_model.predict_token_slots(r["tokens"])
        y_tok_true.extend(r["slot_labels"])
        y_tok_pred.extend(pred_tags)

    test_prompts = [r["prompt"] for r in test_rows]
    X_test_text = eval_model.transform_intent_prompts(test_prompts)
    oa_pred = eval_model.only_available_clf_.predict(X_test_text)  # type: ignore[union-attr]
    td_pred = eval_model.time_of_day_clf_.predict(X_test_text)  # type: ignore[union-attr]
    sb_pred = eval_model.sort_by_clf_.predict(X_test_text)  # type: ignore[union-attr]
    q_pred = eval_model.quota_clf_.predict(X_test_text)  # type: ignore[union-attr]
    wa_pred = eval_model.want_alt_clf_.predict(X_test_text)  # type: ignore[union-attr]

    # End-to-end route resolution accuracy on a 300-example slice of held-out test set
    e2e_slice = test_rows[:300]
    e2e_exact = 0
    for r in e2e_slice:
        parsed = eval_model.parse(r["prompt"])
        if parsed["fromStationCode"] == r["from_code"] and parsed["toStationCode"] == r["to_code"]:
            e2e_exact += 1

    metrics: dict[str, Any] = {
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "token_slot_accuracy": round(float(accuracy_score(y_tok_true, y_tok_pred)), 4),
        "token_slot_macro_f1": round(float(f1_score(y_tok_true, y_tok_pred, average="macro")), 4),
        "end_to_end_route_accuracy": round(e2e_exact / max(1, len(e2e_slice)), 4),
        "only_available_f1": round(float(f1_score([r["only_available"] for r in test_rows], oa_pred)), 4),
        "time_of_day_accuracy": round(float(accuracy_score([r["time_of_day"] for r in test_rows], td_pred)), 4),
        "sort_by_accuracy": round(float(accuracy_score([r["sort_by"] for r in test_rows], sb_pred)), 4),
        "quota_accuracy": round(float(accuracy_score([r["quota"] for r in test_rows], q_pred)), 4),
        "wants_alternatives_f1": round(float(f1_score([r["want_alt"] for r in test_rows], wa_pred)), 4),
    }
    LOGGER.info("Held-out evaluation metrics: %s", json.dumps(metrics, sort_keys=True))

    # Refit final production model on full dataset
    final_model = RailSearchNLUModel(station_index, train_index=train_index)
    final_model.fit_slot_tagger(
        [r["tokens"] for r in dataset],
        [r["slot_labels"] for r in dataset],
    )
    final_model.fit_intent_classifiers(
        [r["prompt"] for r in dataset],
        y_only_available=[r["only_available"] for r in dataset],
        y_time_of_day=[r["time_of_day"] for r in dataset],
        y_sort_by=[r["sort_by"] for r in dataset],
        y_quota=[r["quota"] for r in dataset],
        y_want_alt=[r["want_alt"] for r in dataset],
    )

    bundle = {
        "model": final_model,
        "model_version": datetime.now(timezone.utc).strftime("search-nlu-%Y%m%dT%H%M%SZ"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "station_count": len(station_index.stations),
        "train_count": len(train_index.trains) if train_index is not None else 0,
        "metrics": metrics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        joblib.dump(bundle, tmp_path, compress=3)
        tmp_path.replace(output_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    LOGGER.info("Saved Search NLU model bundle to %s", output_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train local CPU multilingual (Hindi/Hinglish/English) railway search NLU + Geo model."
    )
    parser.add_argument(
        "--stations",
        type=Path,
        default=Path("data/station_master.json"),
        help="Path to station_master.json",
    )
    parser.add_argument(
        "--trains",
        type=Path,
        default=Path("data/trains.json"),
        help="Path to IRCTC trains.json (optional, enables 5,159+ named-train resolution)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/search_nlu_model.joblib"),
        help="Output joblib model path",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=20000,
        help="Number of synthetic multilingual prompts to generate (default: 20000)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_search_nlu(
        args.stations,
        args.output,
        trains_path=args.trains if args.trains.is_file() else None,
        n_samples=args.samples,
    )


if __name__ == "__main__":
    main()
