from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import joblib

from app.conversation_model import RailConversationModel

logger = logging.getLogger(__name__)


class ConversationModelStore:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._lock = threading.RLock()
        self._model: RailConversationModel | None = None
        self._mtime_ns: int | None = None

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def model_version(self) -> str | None:
        with self._lock:
            return self._model.model_version if self._model else None

    @property
    def metadata(self) -> dict[str, Any]:
        with self._lock:
            if self._model is None:
                return {"ready": False}
            return {
                "ready": True,
                "model_version": self._model.model_version,
                "trained_at": self._model.trained_at,
                "metrics": self._model.metrics,
            }

    def load(self) -> bool:
        with self._lock:
            if not self.model_path.is_file():
                logger.warning(
                    "Conversation model artifact not found at %s", self.model_path
                )
                return False
            stat = self.model_path.stat()
            artifact = joblib.load(self.model_path)
            if not isinstance(artifact, RailConversationModel):
                raise TypeError(
                    f"Unexpected conversation artifact type: {type(artifact).__name__}"
                )
            self._model = artifact
            self._mtime_ns = stat.st_mtime_ns
            logger.info(
                "Loaded conversation model version=%s from %s",
                artifact.model_version,
                self.model_path,
            )
            return True

    def reload_if_needed(self, force: bool = False) -> bool:
        with self._lock:
            if not self.model_path.is_file():
                return False
            current_mtime = self.model_path.stat().st_mtime_ns
            if not force and self._model is not None and current_mtime == self._mtime_ns:
                return False
            return self.load()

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
        local_llm_client: Any = None,
        allow_llm_stream: bool = False,
        station_index: Any = None,
    ) -> dict[str, Any]:
        with self._lock:
            model = self._model
        if model is None:
            raise RuntimeError("Conversation model is not loaded")
        return model.converse(
            prompt,
            user_name=user_name,
            has_previous_results=has_previous_results,
            previous_route_label=previous_route_label,
            recent_turns=recent_turns,
            search_context=search_context,
            active_booking_context=active_booking_context,
            user_context=user_context,
            local_llm_client=local_llm_client,
            allow_llm_stream=allow_llm_stream,
            station_index=station_index,
        )
