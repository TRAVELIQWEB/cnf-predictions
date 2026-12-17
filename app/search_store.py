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
