from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import joblib

from app.config import MODEL_RELOAD_INTERVAL_SECONDS


logger = logging.getLogger(__name__)


class SearchModelStore:
    """Thread-safe hot-reloading store for the trained RailSearchNLUModel artifact."""

    def __init__(
        self,
        model_path: Path,
        *,
        reload_interval_seconds: float = MODEL_RELOAD_INTERVAL_SECONDS,
    ) -> None:
        self.model_path = model_path
        self.reload_interval_seconds = max(0.0, reload_interval_seconds)
        self._bundle: dict[str, Any] | None = None
        self._loaded_mtime_ns: int | None = None
        self._loaded_size: int | None = None
        self._last_check_at: float = 0.0
        self._lock = threading.RLock()

    @property
    def ready(self) -> bool:
        self.reload_if_needed()
        return self._bundle is not None

    @property
    def model_version(self) -> str | None:
        self.reload_if_needed()
        bundle = self._bundle
        if bundle is None:
            return None
        return str(bundle.get("model_version") or "")

    def _validate_bundle(self, bundle: Any) -> dict[str, Any]:
        if not isinstance(bundle, dict):
            raise RuntimeError("Search NLU artifact must be a dictionary bundle")
        model = bundle.get("model")
        if not callable(getattr(model, "parse", None)):
            raise RuntimeError("Search NLU artifact does not provide a parse() method")
        if not isinstance(bundle.get("model_version"), str):
            raise RuntimeError("Search NLU artifact is missing model_version")
        return bundle

    def load(self) -> None:
        with self._lock:
            self._last_check_at = time.monotonic()
            if not self.model_path.is_file():
                logger.warning("Search NLU model artifact not found at %s", self.model_path)
                return
            stat_result = self.model_path.stat()
            raw_bundle = joblib.load(self.model_path)
            bundle = self._validate_bundle(raw_bundle)
            self._bundle = bundle
            self._loaded_mtime_ns = stat_result.st_mtime_ns
            self._loaded_size = stat_result.st_size
            logger.info("Loaded search NLU model version %s", bundle["model_version"])

    def reload_if_needed(self, *, force: bool = False) -> bool:
        now = time.monotonic()
        if (
            not force
            and self._last_check_at > 0.0
            and (now - self._last_check_at) < self.reload_interval_seconds
        ):
            return False

        with self._lock:
            now = time.monotonic()
            if (
                not force
                and self._last_check_at > 0.0
                and (now - self._last_check_at) < self.reload_interval_seconds
            ):
                return False
            self._last_check_at = now

            if not self.model_path.is_file():
                return False
            try:
                stat_result = self.model_path.stat()
            except OSError:
                return False

            if (
                not force
                and self._bundle is not None
                and stat_result.st_mtime_ns == self._loaded_mtime_ns
                and stat_result.st_size == self._loaded_size
            ):
                return False

            try:
                raw_bundle = joblib.load(self.model_path)
                bundle = self._validate_bundle(raw_bundle)
            except Exception:
                if self._bundle is not None:
                    logger.exception("Failed to hot-reload search NLU model from %s", self.model_path)
                    return False
                raise

            changed = (
                self._bundle is None
                or stat_result.st_mtime_ns != self._loaded_mtime_ns
                or stat_result.st_size != self._loaded_size
                or bundle.get("model_version") != self._bundle.get("model_version")
            )
            self._bundle = bundle
            self._loaded_mtime_ns = stat_result.st_mtime_ns
            self._loaded_size = stat_result.st_size
            if changed:
                logger.info("Hot-reloaded search NLU model version %s", bundle["model_version"])
            return changed

    def metadata(self) -> dict[str, Any]:
        self.reload_if_needed()
        bundle = self._bundle
        if bundle is None:
            return {"ready": False, "model_version": None, "metrics": {}}
        return {
            "ready": True,
            "model_version": bundle.get("model_version"),
            "trained_at": bundle.get("trained_at"),
            "station_count": bundle.get("station_count"),
            "metrics": bundle.get("metrics", {}),
        }

    def parse(
        self,
        prompt: str,
        *,
        previous_context: dict[str, Any] | None = None,
        nearby_radius_km: float = 65.0,
        nearby_limit: int = 5,
        corridor_hub_limit: int = 3,
    ) -> dict[str, Any]:
        self.reload_if_needed()
        bundle = self._bundle
        if bundle is None:
            raise RuntimeError("Search NLU model is not loaded")
        model = bundle["model"]
        result = model.parse(
            prompt,
            previous_context=previous_context,
            nearby_radius_km=nearby_radius_km,
            nearby_limit=nearby_limit,
            corridor_hub_limit=corridor_hub_limit,
        )
        result["modelVersion"] = bundle.get("model_version")
        return result

    def is_authentic_route_pair(
        self,
        prompt: str,
        parsed_search: dict[str, Any] | None,
        *,
        previous_context: dict[str, Any] | None = None,
    ) -> bool:
        """Zero-false-positive Station-Authenticity Gate for /v1/chat/dispatch.
        Ensures random non-rail sentences ('monday to friday', 'compare iphone to samsung',
        'dil se shukriya', 'can u convert time ist to indian time zone', 'story from ramayana to mahabharata')
        NEVER hit IRCTC train search even if 2-4 letter words collide with obscure railway halts!
        """
        import re
        from app.station_geo import _PRIMARY_CITY_STATION, normalize_text, strip_station_suffix

        if not isinstance(parsed_search, dict):
            return False

        # 1. Explicit 10-digit PNR, 5-digit train/chart, or resolved train name -> always authentic rail query
        if (
            parsed_search.get("pnrNumber")
            or parsed_search.get("trainNumber")
            or parsed_search.get("trainNameHint")
            or re.search(r"(?<!\d)\d{10}(?!\d)", prompt)
            or re.search(r"\b\d{5}\s*(?:chart|चार्ट)\b", prompt, re.IGNORECASE)
        ):
            return True

        from_code = str(parsed_search.get("fromStationCode") or "").strip().upper()
        to_code = str(parsed_search.get("toStationCode") or "").strip().upper()
        if not from_code or not to_code:
            return False

        # 2. Follow-up refinement on an already active route (e.g. "kal", "30 decemver dekho", "parso 3A", "split", "return")
        if previous_context:
            prev_f = str(
                previous_context.get("fromStation")
                or previous_context.get("fromStationCode")
                or ""
            ).strip().upper()
            prev_t = str(
                previous_context.get("toStation")
                or previous_context.get("toStationCode")
                or ""
            ).strip().upper()
            if prev_f and prev_t and (
                (from_code == prev_f and to_code == prev_t)
                or (from_code == prev_t and to_code == prev_f)
                or from_code == prev_f
                or to_code == prev_t
            ):
                return True

        self.reload_if_needed()
        bundle = self._bundle
        if bundle is None:
            return True
        model = bundle.get("model")
        station_index = getattr(model, "station_index", None)
        if station_index is None:
            return True

        from app.messy_normalizer import normalize_messy_rail_prompt

        norm_for_cue = normalize_messy_rail_prompt(prompt)
        has_rail_cue = bool(
            re.search(
                r"(?:\b(?:train|trains|gadi|gaadi|rail|railway|irctc|ticket|tickets|seat|seats|sleeper|sliper|3a|2a|1a|3e|sl|cc|ec|2s|tatkal|quota|confirm|confirmed|available|cnf|kal|parso|tomorrow|weekend|next\s+week|bhejna|jana|split|2\s*pnr|pnr|chart|express|rajdhani|shatabdi|duronto|vande\s*bharat|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|march|april|june|july|august|september|october|november|december)\b|->|→|ट्रेन|गाड़ी|गाडी|टिकट|तिकीट|सीट|कन्फर्म|स्लीपर|तत्काल|कल|परसों|उद्या|जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर|जानेवारी|फेब्रुवारी|एप्रिल|ऑगस्ट|सप्टेंबर|ऑक्टोबर|नोव्हेंबर|डिसेंबर)",
                norm_for_cue,
                re.IGNORECASE,
            )
        )
        non_station_words = getattr(model, "_NON_STATION_LOWERCASE_WORDS", frozenset())

        def _is_station_authentic(raw_query: str, code: str) -> bool:
            q = (raw_query or "").strip()
            if not q:
                return False
            st = station_index.by_code.get(code)
            if st is None:
                return False
            norm = normalize_text(q)
            # A. Canonical major Indian city/alias (Delhi, Mumbai, Jaipur, Jodhpur, Goa, दिल्ली, जोधपूर...)
            if norm in _PRIMARY_CITY_STATION:
                return True
            # B. Intentional ALL-CAPS station code (NDLS, MMCT, CAN, MAS, SPJ, JP, JU...)
            if q.isupper() and q == code:
                return True
            # C. Exact station name lookup in index
            stripped_norm = strip_station_suffix(norm)
            if norm in station_index.exact_map or (stripped_norm and stripped_norm in station_index.exact_map):
                # Guard against 2-4 letter lowercase village halts colliding with everyday words when no rail cue exists
                if (
                    " " not in q
                    and len(q) <= 4
                    and not has_rail_cue
                    and (st.tier <= 2 or q.lower() in non_station_words)
                ):
                    return False
                return True
            # D. Lowercase code match ONLY for major Tier-3/4 hubs (ndls, mmct, jp, ju, csmt, adi, pnbe, spj...)
            if q.upper() == code and q.lower() not in non_station_words:
                if st.tier >= 3 or has_rail_cue:
                    return True
                return False
            # E. Fuzzy typo / regional spelling match (e.g. "jaipr", "जोधपूर" -> JU 0.7986, "mumbay")
            _, fuzzy_score = station_index.resolve_station(q)
            if q.lower() not in non_station_words:
                if has_rail_cue and fuzzy_score >= 0.75:
                    return True
                if st.tier >= 3 and fuzzy_score >= 0.85:
                    return True
            return False

        from_q = str(parsed_search.get("fromQuery") or "")
        to_q = str(parsed_search.get("toQuery") or "")
        return _is_station_authentic(from_q, from_code) and _is_station_authentic(to_q, to_code)
