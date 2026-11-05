import logging
import threading
import time
from pathlib import Path
from typing import Any

import joblib

from app.config import MODEL_RELOAD_INTERVAL_SECONDS
from app.features import FEATURE_COLUMNS


logger = logging.getLogger(__name__)


class ModelStore:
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
        return bundle["model_version"]

    def _validate_bundle(self, bundle: Any) -> dict[str, Any]:
        if not isinstance(bundle, dict):
            raise RuntimeError("Model artifact must contain a model bundle")
        if bundle.get("feature_columns") != list(FEATURE_COLUMNS):
            raise RuntimeError("Model artifact feature schema does not match this API version")
        if not isinstance(bundle.get("model_version"), str):
            raise RuntimeError("Model artifact is missing its model_version")

        model = bundle.get("model")
        if not callable(getattr(model, "predict_proba", None)):
            raise RuntimeError("Model artifact does not provide predict_proba")
        return bundle

    def load(self) -> None:
        with self._lock:
            self._last_check_at = time.monotonic()
            if not self.model_path.is_file():
                logger.warning("Confirmation model artifact not found at %s", self.model_path)
                return

            stat_result = self.model_path.stat()
            bundle = self._validate_bundle(joblib.load(self.model_path))
            self._bundle = bundle
            self._loaded_mtime_ns = stat_result.st_mtime_ns
            self._loaded_size = stat_result.st_size
            logger.info("Loaded confirmation model version %s", bundle["model_version"])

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
                bundle = self._validate_bundle(joblib.load(self.model_path))
            except Exception:
                if self._bundle is not None:
                    logger.exception(
                        "Failed to hot-reload model from %s; keeping version %s active",
                        self.model_path,
                        self._bundle.get("model_version"),
                    )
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
                logger.info(
                    "Hot-reloaded confirmation model version %s",
                    bundle["model_version"],
                )
            return changed

    def metadata(self) -> dict[str, Any]:
        self.reload_if_needed()
        bundle = self._bundle
        if bundle is None:
            return {"ready": False, "model_version": None}
        model = bundle.get("model")
        queue_learned = bundle.get(
            "queue_position_learned",
            getattr(model, "queue_position_learned_", True),
        )
        return {
            "ready": True,
            "model_version": bundle.get("model_version"),
            "trained_at": bundle.get("trained_at"),
            "positive_class": bundle.get("positive_class"),
            "queue_position_learned": bool(queue_learned),
            "metrics": bundle.get("metrics", {}),
        }

    def predict_probability(self, features: Any) -> float:
        return self.predict_probabilities(features)[0]

    def predict_probabilities(self, features: Any) -> list[float]:
        self.reload_if_needed()
        bundle = self._bundle
        if bundle is None:
            raise RuntimeError("Confirmation model is not loaded")

        model = bundle["model"]
        classes = list(model.classes_)
        if 1 not in classes:
            raise RuntimeError("Model artifact does not contain the positive class")
        probabilities = model.predict_proba(features)
        if len(probabilities) != len(features):
            raise RuntimeError("Model returned a mismatched number of predictions")
        positive_class_index = classes.index(1)
        return [float(row[positive_class_index]) for row in probabilities]
