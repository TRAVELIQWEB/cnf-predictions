from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.portable_nlp import PortableCharTfidfIndex


_EARTH_RADIUS_KM = 6371.0088

_NON_RAIL_RE = re.compile(r"\b(RRTS|METRO|MONORAIL|TRAM)\b", re.IGNORECASE)
_JUNCTION_RE = re.compile(
    r"\b(JN|JUNCTION|TERMINUS|TERMINAL|CENTRAL|CANTT|CANTONMENT|TOWN|CITY)\b",
    re.IGNORECASE,
)
_HALT_RE = re.compile(r"\b(HALT|PH|CABIN|FLAG|BLOCK HUT|SIDING)\b", re.IGNORECASE)
_STRIP_SUFFIX_RE = re.compile(
    r"\b(RAILWAY STATION|STATION|JN\.?|JUNCTION|TERMINUS|TERMINAL|CANTT\.?|CANTONMENT)\b",
    re.IGNORECASE,
)
_HI_STRIP_SUFFIX_RE = re.compile(
    r"(रेलवे स्टेशन|स्टेशन|जंक्शन|टर्मिनस|टर्मिनल|कैंट|सेंट्रल)"
)

# Canonical major Indian city primary station preference & well-known rail hubs
_PRIMARY_CITY_STATION: dict[str, str] = {
    "delhi": "NDLS",
    "new delhi": "NDLS",
    "dilli": "NDLS",
    "nayi dilli": "NDLS",
    "दिल्ली": "NDLS",
    "नई दिल्ली": "NDLS",
    "old delhi": "DLI",
    "purani dilli": "DLI",
    "पुरानी दिल्ली": "DLI",
    "mumbai": "MMCT",
    "bombay": "MMCT",
    "मुंबई": "MMCT",
    "बॉम्बे": "MMCT",
    "kolkata": "HWH",
    "calcutta": "HWH",
    "howrah": "HWH",
    "कोलकाता": "HWH",
    "हावड़ा": "HWH",
    "chennai": "MAS",
    "madras": "MAS",
    "चेन्नई": "MAS",
    "bangalore": "SBC",
    "bengaluru": "SBC",
    "बेंगलुरु": "SBC",
    "बंगलौर": "SBC",
    "hyderabad": "SC",
    "secunderabad": "SC",
    "हैदराबाद": "SC",
    "jaipur": "JP",
    "जयपुर": "JP",
    "jodhpur": "JU",
    "जोधपुर": "JU",
    "ahmedabad": "ADI",
    "अहमदाबाद": "ADI",
    "patna": "PNBE",
    "पटना": "PNBE",
    "lucknow": "LKO",
    "लखनऊ": "LKO",
    "pune": "PUNE",
    "पुणे": "PUNE",
    "bhopal": "BPL",
    "भोपाल": "BPL",
    "varanasi": "BSB",
    "banaras": "BSB",
    "benaras": "BSB",
    "kashi": "BSB",
    "वाराणसी": "BSB",
    "बनारस": "BSB",
    "kanpur": "CNB",
    "कानपुर": "CNB",
    "agra": "AGC",
    "आगरा": "AGC",
    "surat": "ST",
    "सूरत": "ST",
    "nagpur": "NGP",
    "नागपुर": "NGP",
    "indore": "INDB",
    "इंदौर": "INDB",
    "chandigarh": "CDG",
    "चंडीगढ़": "CDG",
    "amritsar": "ASR",
    "अमृतसर": "ASR",
    "guwahati": "GHY",
    "गुवाहाटी": "GHY",
    "bhubaneswar": "BBS",
    "भुवनेश्वर": "BBS",
    "kota": "KOTA",
    "कोटा": "KOTA",
    "udaipur": "UDZ",
    "उदयपुर": "UDZ",
    "ajmer": "AII",
    "अजमेर": "AII",
    "bikaner": "BKN",
    "बीकानेर": "BKN",
    "gorakhpur": "GKP",
    "गोरखपुर": "GKP",
    "ranchi": "RNC",
    "रांची": "RNC",
    "dehradun": "DDN",
    "देहरादून": "DDN",
    "haridwar": "HW",
    "हरिद्वार": "HW",
    "jammu": "JAT",
    "जम्मू": "JAT",
    "katra": "SVDK",
    "कटरा": "SVDK",
    "goa": "MAO",
    "madgaon": "MAO",
    "गोवा": "MAO",
    "kochi": "ERS",
    "ernakulam": "ERS",
    "coimbatore": "CBE",
    "vadodara": "BRC",
    "baroda": "BRC",
    "वडोदरा": "BRC",
    "rajkot": "RJT",
    "राजकोट": "RJT",
    "ludhiana": "LDH",
    "लुधियाना": "LDH",
    "jalandhar": "JUC",
    "prayagraj": "PRYJ",
    "allahabad": "PRYJ",
    "प्रयागराज": "PRYJ",
    "इलाहाबाद": "PRYJ",
    "gwalior": "GWL",
    "ग्वालियर": "GWL",
    "jabalpur": "JBP",
    "जबलपुर": "JBP",
    "raipur": "R",
    "रायपुर": "R",
    "bilaspur": "BSP",
    "visakhapatnam": "VSKP",
    "vizag": "VSKP",
    "vijayawada": "BZA",
    "dhanbad": "DHN",
    "muzaffarpur": "MFP",
    "bhagalpur": "BGP",
    "jamshedpur": "TATA",
    "siliguri": "NJP",
    "trivandrum": "TVC",
    "thiruvananthapuram": "TVC",
    "mathura": "MTJ",
    "मथुरा": "MTJ",
    "alwar": "AWR",
    "अलवर": "AWR",
    "rewari": "RE",
    "रेवाड़ी": "RE",
    "ratlam": "RTM",
    "रतलाम": "RTM",
    "jhansi": "VGLJ",
    "झांसी": "VGLJ",
    "itarsi": "ET",
    "इटारसी": "ET",
    "bhusaval": "BSL",
    "manmad": "MMR",
    "kalyan": "KYN",
    "mughalsarai": "DDU",
    "deendayal upadhyaya": "DDU",
}

# Well-known major rail interchange junctions across India for corridor hub boosting
_MAJOR_JUNCTION_CODES: frozenset[str] = frozenset(
    {
        "NDLS", "DLI", "NZM", "ANVT", "GZB", "DEC", "DEE",
        "MMCT", "CSMT", "BDTS", "LTT", "KYN", "DR", "BVI", "PNVL",
        "HWH", "SDAH", "KOAA", "SHM", "KGP", "ASN", "BWN",
        "MAS", "MS", "TBM", "AJJ", "JTJ", "SA", "ED", "CBE", "MDU", "TPJ",
        "SBC", "YPR", "SMVB", "KJM", "MYS", "UBL", "GTL", "DMM",
        "SC", "HYB", "KCG", "KZJ", "BZA", "GNT", "RJY", "VSKP", "TPTY", "RU",
        "JP", "GADJ", "DPA", "AII", "JU", "BKN", "UDZ", "KOTA", "SWM", "RE", "AWR", "ABR", "MJ", "FL", "COR", "BHL",
        "ADI", "BRC", "ST", "RJT", "BVP", "GIMB", "PNU", "MSH", "UDN", "VAPI", "BL", "BH",
        "BPL", "RKMP", "ET", "JBP", "KTE", "STA", "GWL", "BINA", "INDB", "UJN", "RTM", "NAD", "KPG",
        "NGP", "BSL", "AK", "BD", "WR", "MMR", "NK", "PUNE", "DD", "SUR", "KOP", "MRJ",
        "LKO", "LJN", "CNB", "PRYJ", "ALD", "BSB", "DDU", "GKP", "AGC", "MTJ", "TDL", "ALJN", "MB", "BE", "SRE", "LKU", "JHS", "VGLJ", "SLN", "PBH", "AYC", "FD", "GD", "BUI",
        "PNBE", "DNR", "RJPB", "PPTA", "GAYA", "MFP", "SPJ", "BJU", "KIUL", "BGP", "KIR", "NJP", "MLDT",
        "DHN", "GMO", "TATA", "RNC", "BKSC", "CKP", "ROU", "JSG", "BSP", "R", "DURG", "G",
        "BBS", "CTC", "PURI", "KUR", "BAM", "VZM",
        "CDG", "UMB", "LDH", "JUC", "ASR", "JAT", "PTKC", "FZR", "BTI", "ROK", "PNP", "KKDE", "HW", "DDN", "LRJ",
        "GHY", "KYQ", "NBQ", "RNY", "LMG", "DBRG", "DMV",
        "MAO", "KRMI", "THVM", "RN", "UD", "MAJN", "MAQ", "CLT", "SRR", "TCR", "ERS", "ERN", "KTYM", "QLN", "TVC", "NCJ",
    }
)

_MAJOR_CITY_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("NDLS", "DLI", "NZM", "ANVT", "DEE", "DEC", "GZB"),
    ("MMCT", "CSMT", "BDTS", "LTT", "DR", "BVI", "KYN", "TNA", "PNVL"),
    ("HWH", "SDAH", "KOAA", "SHM", "SRC"),
    ("MAS", "MS", "TBM", "PER"),
    ("SBC", "YPR", "SMVB", "BNC", "KJM"),
    ("SC", "HYB", "KCG", "LPI"),
    ("JP", "GADJ", "DPA", "DJP"),
    ("JU", "BGKT"),
    ("ADI", "SBIB", "MAN"),
    ("LKO", "LJN", "ASH", "GTNR"),
    ("PNBE", "RJPB", "DNR", "PPTA"),
    ("BSB", "BSBS", "DDU"),
    ("PUNE", "SVJR", "HDP", "CCH"),
    ("BPL", "RKMP", "SHRN"),
    ("CNB", "CPA"),
    ("PRYJ", "ALD", "PRG", "NYN", "PCOI"),
    ("VGLJ", "JHS"),
    ("MAO", "KRMI", "THVM", "VSG"),
)

# Remap legacy/renamed codes to current IRCTC station codes when present in master
_CODE_ALIAS_REMAP: dict[str, str] = {
    "BCT": "MMCT",
    "CSTM": "CSMT",
    "CST": "CSMT",
    "VT": "CSMT",
    "MGS": "DDU",
    "HBJ": "RKMP",
    "MUV": "BSBS",
    "FAZ": "AYC",
}


_DEVANAGARI_DIGITS_TABLE = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize_text(text: str) -> str:
    """Normalize English/Hinglish/Devanagari (Hindi + Marathi) text while preserving Devanagari."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).translate(_DEVANAGARI_DIGITS_TABLE).strip().lower()
    # Keep ASCII letters/digits, Devanagari (\u0900-\u097F), and spaces
    s = re.sub(r"[^\w\s\u0900-\u097F]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_station_suffix(text: str) -> str:
    s = _STRIP_SUFFIX_RE.sub("", text)
    s = _HI_STRIP_SUFFIX_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


@dataclass(frozen=True)
class StationRecord:
    code: str
    name: str
    full_name: str
    name_hi: str
    state: str
    latitude: float
    longitude: float
    tier: int  # 4=top hub, 3=junction/terminus/city, 2=regular datameet, 1=minor/halt, 0=non-rail/RRTS
    aliases: tuple[str, ...]
    search_terms: tuple[str, ...]


def _compute_station_tier(raw: dict[str, Any], code: str) -> int:
    name = str(raw.get("stationName") or "")
    full_name = str(raw.get("fullName") or name)
    combined = f"{name} {full_name}"
    if _NON_RAIL_RE.search(combined):
        return 0
    if code in _MAJOR_JUNCTION_CODES:
        return 4
    if _HALT_RE.search(combined):
        return 1
    aliases = raw.get("aliases") or []
    is_jn = bool(_JUNCTION_RE.search(combined))
    if is_jn or len(aliases) >= 2:
        return 3
    if raw.get("source") == "datameet" or len(aliases) == 1:
        return 2
    return 1


class StationGeoIndex:
    """Fast multilingual station resolver + geospatial BallTree for nearby stations and corridor hubs."""

    def __init__(self, stations: list[StationRecord]) -> None:
        self.stations: list[StationRecord] = stations
        self.by_code: dict[str, StationRecord] = {st.code: st for st in stations}

        # Exact normalized name/alias -> list of candidate station codes sorted by tier desc
        exact_map: dict[str, list[str]] = {}
        corpus_terms: list[str] = []
        corpus_codes: list[str] = []
        seen_term_code: set[tuple[str, str]] = set()

        def _register(term: str, code: str) -> None:
            norm = normalize_text(term)
            if not norm or len(norm) < 2:
                return
            exact_map.setdefault(norm, [])
            if code not in exact_map[norm]:
                exact_map[norm].append(code)
            pair = (norm, code)
            if pair not in seen_term_code:
                seen_term_code.add(pair)
                corpus_terms.append(norm)
                corpus_codes.append(code)

        for st in stations:
            if st.tier == 0:
                continue  # Skip RRTS/Metro from IRCTC railway lookup
            _register(st.code, st.code)
            _register(st.name, st.code)
            _register(st.full_name, st.code)
            stripped_en = strip_station_suffix(st.full_name)
            if stripped_en and stripped_en.lower() != st.full_name.lower():
                _register(stripped_en, st.code)
            if st.name_hi:
                _register(st.name_hi, st.code)
                stripped_hi = strip_station_suffix(st.name_hi)
                if stripped_hi:
                    _register(stripped_hi, st.code)
            for alias in st.aliases:
                _register(alias, st.code)
            for kw in st.search_terms:
                _register(kw, st.code)

        # Ensure canonical primary city names point to preferred primary code first
        for city_key, pref_code in _PRIMARY_CITY_STATION.items():
            resolved_code = pref_code
            if resolved_code not in self.by_code:
                # e.g. PRYJ may be stored under ALD alias in datameet
                for st in stations:
                    if pref_code in [a.upper() for a in st.aliases]:
                        resolved_code = st.code
                        break
            if resolved_code in self.by_code:
                norm_city = normalize_text(city_key)
                codes = exact_map.setdefault(norm_city, [])
                if resolved_code in codes:
                    codes.remove(resolved_code)
                codes.insert(0, resolved_code)
                pair = (norm_city, resolved_code)
                if pair not in seen_term_code:
                    seen_term_code.add(pair)
                    corpus_terms.append(norm_city)
                    corpus_codes.append(resolved_code)

        # Sort non-primary entries by station tier descending
        for term, codes in exact_map.items():
            if term in _PRIMARY_CITY_STATION:
                head = codes[0]
                rest = sorted(codes[1:], key=lambda c: self.by_code[c].tier, reverse=True)
                exact_map[term] = [head, *rest]
            else:
                codes.sort(key=lambda c: (self.by_code[c].tier, len(self.by_code[c].aliases)), reverse=True)

        self.exact_map: dict[str, list[str]] = exact_map
        self.known_tokens: frozenset[str] = frozenset(
            tok
            for term in exact_map
            for tok in term.split()
            if len(tok) >= 2
        )

        # Portable char n-gram TF-IDF index (pure NumPy/SciPy arrays — zero sklearn pickle objects)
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
        self._corpus_codes: tuple[str, ...] = tuple(corpus_codes)

        # Pure NumPy float64 Haversine arrays (100% Windows <-> Linux portable; avoids Cython BallTree pickle bug)
        geo_stations = [
            st
            for st in stations
            if st.tier >= 1
            and -90.0 <= st.latitude <= 90.0
            and -180.0 <= st.longitude <= 180.0
            and not (st.latitude == 0.0 and st.longitude == 0.0)
        ]
        self._geo_stations: list[StationRecord] = geo_stations
        self._geo_lat_rad = np.radians(
            np.array([st.latitude for st in geo_stations], dtype=np.float64)
        )
        self._geo_lon_rad = np.radians(
            np.array([st.longitude for st in geo_stations], dtype=np.float64)
        )
        self._geo_cos_lat = np.cos(self._geo_lat_rad)

        # Separate index of major hubs (tier >= 3) for fast corridor hub discovery
        self._hub_stations: list[StationRecord] = [
            st for st in geo_stations if st.tier >= 3
        ]

    @classmethod
    def from_json_file(cls, path: Path) -> "StationGeoIndex":
        raw_list = json.loads(path.read_text(encoding="utf-8"))
        stations: list[StationRecord] = []
        seen_codes: set[str] = set()

        for raw in raw_list:
            code = str(raw.get("stationCode") or "").strip().upper()
            if not code or code in seen_codes:
                continue
            lat = raw.get("latitude")
            lon = raw.get("longitude")
            if lat is None or lon is None:
                continue
            try:
                lat_f = float(lat)
                lon_f = float(lon)
            except (TypeError, ValueError):
                continue

            seen_codes.add(code)
            name = str(raw.get("stationName") or code).strip()
            full_name = str(raw.get("fullName") or name).strip()
            name_hi = str(raw.get("stationNameHiShort") or raw.get("stationNameHi") or "").strip()
            state = str(raw.get("state") or "").strip()
            aliases = tuple(
                str(a).strip() for a in (raw.get("aliases") or []) if str(a).strip()
            )
            search_kw = tuple(
                str(k).strip()
                for k in (raw.get("searchKeywords") or [])
                if str(k).strip()
            )
            tier = _compute_station_tier(raw, code)
            stations.append(
                StationRecord(
                    code=code,
                    name=name,
                    full_name=full_name,
                    name_hi=name_hi,
                    state=state,
                    latitude=lat_f,
                    longitude=lon_f,
                    tier=tier,
                    aliases=aliases,
                    search_terms=search_kw,
                )
            )
        return cls(stations)

    def canonical_code(self, code: str) -> str | None:
        upper = code.strip().upper()
        if upper in _CODE_ALIAS_REMAP:
            remapped = _CODE_ALIAS_REMAP[upper]
            if remapped in self.by_code:
                return remapped
        if upper in self.by_code and self.by_code[upper].tier > 0:
            return upper
        # Check alias match (e.g. PRYJ -> ALD if stored as alias)
        norm = normalize_text(upper)
        if norm in self.exact_map:
            return self.exact_map[norm][0]
        return None

    def resolve_station(self, query: str) -> tuple[StationRecord | None, float]:
        """Resolve an English/Hinglish/Hindi/typo station mention to (StationRecord, score in [0, 1])."""
        if not query or not query.strip():
            return None, 0.0

        # 0. Canonical major city names MUST take precedence over obscure 2-5 letter station code collisions
        # (e.g. "Goa" -> MAO Madgaon, NOT GOA Gohad Road Halt in Madhya Pradesh!)
        norm = normalize_text(query)
        if not norm:
            return None, 0.0

        if norm in _PRIMARY_CITY_STATION:
            pref_code = _PRIMARY_CITY_STATION[norm]
            if pref_code in self.by_code:
                return self.by_code[pref_code], 1.0

        raw_upper = query.strip().upper()
        if re.fullmatch(r"[A-Z0-9]{2,5}", raw_upper):
            canon = self.canonical_code(raw_upper)
            if canon and canon in self.by_code:
                return self.by_code[canon], 1.0

        # 1. Exact lookup on normalized text or stripped suffix
        for candidate_key in (norm, strip_station_suffix(norm)):
            if candidate_key and candidate_key in self.exact_map:
                code = self.exact_map[candidate_key][0]
                return self.by_code[code], 0.99

        # 2. Fast char n-gram TF-IDF top-K fuzzy retrieval + SequenceMatcher + tier rerank
        scores = self._tfidf_index.cosine_similarities(norm)
        if scores is None:
            return None, 0.0
        top_k = min(25, len(scores))
        top_indices = np.argpartition(-scores, top_k - 1)[:top_k]

        best_code: str | None = None
        best_score = 0.0
        for idx in top_indices:
            tfidf_sim = float(scores[idx])
            if tfidf_sim < 0.28:
                continue
            term = self._corpus_terms[idx]
            code = self._corpus_codes[idx]
            st = self.by_code[code]
            seq_sim = SequenceMatcher(None, norm, term).ratio()
            # Guard against short random words falsely matching long station names
            len_ratio = min(len(norm), len(term)) / max(len(norm), len(term), 1)
            combined = 0.52 * tfidf_sim + 0.40 * seq_sim + 0.08 * len_ratio
            # Prefer canonical primary city station when fuzzy match lands on a shared city alias (e.g. "mubai" -> MMCT over LTT)
            primary_pref = _PRIMARY_CITY_STATION.get(term)
            primary_bonus = 0.02 if primary_pref == code else 0.0
            # Slight preference for major hubs/cities on near-ties
            tier_bonus = 0.035 * max(0, st.tier - 2)
            final_score = min(0.98, combined + tier_bonus + primary_bonus)
            if final_score > best_score and seq_sim >= 0.52:
                best_score = final_score
                best_code = code

        if best_code and best_score >= 0.62:
            return self.by_code[best_code], round(best_score, 4)
        return None, 0.0

    def find_nearby_stations(
        self,
        station_code: str,
        *,
        radius_km: float = 65.0,
        limit: int = 5,
        exclude_codes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Find nearby meaningful railway stations using Haversine BallTree + city clusters."""
        canon = self.canonical_code(station_code)
        if not canon or canon not in self.by_code:
            return []

        origin = self.by_code[canon]
        excluded = {canon, *_CODE_ALIAS_REMAP.keys()}
        if exclude_codes:
            excluded.update(c.upper() for c in exclude_codes)

        results_by_code: dict[str, dict[str, Any]] = {}

        # 1. Include major city cluster siblings first (e.g. NDLS -> DLI, NZM, ANVT, DEC, DEE, GZB)
        for cluster in _MAJOR_CITY_CLUSTERS:
            if canon in cluster:
                for pos_idx, sibling in enumerate(cluster):
                    if sibling in excluded or sibling not in self.by_code:
                        continue
                    st = self.by_code[sibling]
                    dist = haversine_km(origin.latitude, origin.longitude, st.latitude, st.longitude)
                    if dist < 0.5:
                        continue
                    if dist <= max(radius_km, 45.0):
                        results_by_code[st.code] = {
                            "stationCode": st.code,
                            "stationName": st.full_name,
                            "stationNameHi": st.name_hi or None,
                            "state": st.state or None,
                            "distanceKm": round(dist, 1),
                            "isMajor": st.tier >= 3,
                            "_rank": (0, pos_idx, dist),
                        }

        # 2. Vectorized pure-NumPy Haversine radius query across all India railway stations (~0.25 ms, OS-independent)
        lat0 = math.radians(origin.latitude)
        lon0 = math.radians(origin.longitude)
        cos_lat0 = math.cos(lat0)
        dlat = self._geo_lat_rad - lat0
        dlon = self._geo_lon_rad - lon0
        a = (
            np.sin(dlat * 0.5) ** 2
            + cos_lat0 * self._geo_cos_lat * (np.sin(dlon * 0.5) ** 2)
        )
        dists_km = 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))
        within_idx = np.flatnonzero(dists_km <= radius_km)
        if len(within_idx) > 0:
            order = np.argsort(dists_km[within_idx])
            for pos in order:
                idx = int(within_idx[pos])
                dist_km = float(dists_km[idx])
                st = self._geo_stations[idx]
                if st.code in excluded or st.code in results_by_code:
                    continue
                if dist_km < 0.5:
                    continue
                # Prefer real/major stations (tier >= 2); skip tiny halts when far
                if st.tier <= 1 and dist_km > 15.0:
                    continue
                # Score balances proximity with station importance (prefer major junctions within radius)
                rank_score = dist_km - (18.0 if st.tier == 4 else 10.0 if st.tier == 3 else 0.0)
                results_by_code[st.code] = {
                    "stationCode": st.code,
                    "stationName": st.full_name,
                    "stationNameHi": st.name_hi or None,
                    "state": st.state or None,
                    "distanceKm": round(dist_km, 1),
                    "isMajor": st.tier >= 3,
                    "_rank": (1 if st.tier >= 3 else 2, rank_score, dist_km),
                }

        ranked = sorted(results_by_code.values(), key=lambda x: x["_rank"])[:limit]
        return [{k: v for k, v in item.items() if k != "_rank"} for item in ranked]

    def find_corridor_hubs(
        self,
        from_code: str,
        to_code: str,
        *,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Find major railway junction hubs along the geographic corridor between from_code and to_code."""
        f_canon = self.canonical_code(from_code)
        t_canon = self.canonical_code(to_code)
        if not f_canon or not t_canon or f_canon == t_canon:
            return []

        src = self.by_code[f_canon]
        dst = self.by_code[t_canon]
        direct_km = haversine_km(src.latitude, src.longitude, dst.latitude, dst.longitude)
        if direct_km < 90.0:
            return []

        # Exclude stations belonging to the same city cluster as origin or destination
        excluded = {f_canon, t_canon}
        for cluster in _MAJOR_CITY_CLUSTERS:
            if f_canon in cluster or t_canon in cluster:
                excluded.update(cluster)

        min_leg_km = max(40.0, direct_km * 0.14)
        max_detour_ratio = 1.24 if direct_km >= 350.0 else 1.32

        candidates: list[dict[str, Any]] = []
        for hub in self._hub_stations:
            if hub.code in excluded:
                continue
            d1 = haversine_km(src.latitude, src.longitude, hub.latitude, hub.longitude)
            d2 = haversine_km(hub.latitude, hub.longitude, dst.latitude, dst.longitude)
            if d1 < min_leg_km or d2 < min_leg_km:
                continue
            total_km = d1 + d2
            detour_ratio = total_km / direct_km
            if detour_ratio > max_detour_ratio:
                continue

            detour_km = total_km - direct_km
            # Prefer tier-4 major interchange hubs near the middle of the route with tiny detour
            balance_penalty = abs(d1 / total_km - 0.5) * 40.0
            score = detour_km + balance_penalty - (45.0 if hub.tier == 4 else 0.0)
            candidates.append(
                {
                    "stationCode": hub.code,
                    "stationName": hub.full_name,
                    "stationNameHi": hub.name_hi or None,
                    "state": hub.state or None,
                    "leg1Km": round(d1, 1),
                    "leg2Km": round(d2, 1),
                    "detourKm": round(detour_km, 1),
                    "isMajor": hub.tier >= 4,
                    "_score": score,
                    "_lat": hub.latitude,
                    "_lon": hub.longitude,
                }
            )

        candidates.sort(key=lambda c: c["_score"])

        # Diversify hubs so we don't pick two hubs 10 km apart in the same city
        selected: list[dict[str, Any]] = []
        for cand in candidates:
            too_close = any(
                haversine_km(cand["_lat"], cand["_lon"], s["_lat"], s["_lon"]) < 45.0
                for s in selected
            )
            if too_close:
                continue
            selected.append(cand)
            if len(selected) >= limit:
                break

        return [
            {k: v for k, v in item.items() if not k.startswith("_")}
            for item in selected
        ]
