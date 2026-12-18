from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)


class LocalLLMClient:
    """Lightweight, zero-extra-dependency HTTP client for an isolated local CPU LLM
    (Ollama `/api/chat` or OpenAI-compatible `llama-server` `/v1/chat/completions`).

    Strictly bounded with a concurrency semaphore and tight timeout so casual chat
    NEVER impacts confirm-prob's high-RPS prediction/search workers.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "qwen2.5:1.5b",
        timeout_seconds: float = 4.5,
        max_concurrency: int = 2,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip() or "qwen2.5:1.5b"
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._sem = threading.BoundedSemaphore(max(1, int(max_concurrency)))

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def generate_casual_reply(
        self,
        *,
        prompt: str,
        user_name: str = "",
        language: str = "hinglish",
        recent_turns: list[dict[str, str]] | None = None,
    ) -> str | None:
        if not self.enabled:
            return None
        # Non-blocking acquire so if LLM container is already busy, we immediately fall back to Level 1 (2 ms!)
        if not self._sem.acquire(blocking=False):
            logger.debug("Local LLM busy; falling back to Level 1 response")
            return None
        try:
            lang_hint = (
                "Reply in warm, natural Hindi (Devanagari)."
                if language == "hi"
                else "Reply in warm, natural Marathi."
                if language == "mr"
                else "Reply in warm, friendly, concise English."
                if language == "en"
                else "Reply in warm, friendly, natural Hinglish (Hindi written in English letters, like a helpful Indian friend)."
            )
            name_note = (
                f"The user's first name is {user_name}. Address them naturally when fitting."
                if user_name
                else ""
            )
            system_msg = (
                "You are a warm, witty, friendly Indian Railways AI Travel Assistant & companion for travel agents. "
                f"{lang_hint} {name_note} "
                "Keep replies short (2-3 sentences max), human-like, engaging, and conversational. "
                "NEVER invent fake train numbers, fake fares, fake seat availability, or wrong IRCTC rules "
                "(remember: IRCTC Authorized Agent Tatkal opens at 10:30 AM AC / 11:30 AM Non-AC; ARP is 60 days). "
                "If the user wants to search trains, gently invite them to share From -> To & date."
            )

            messages: list[dict[str, str]] = [{"role": "system", "content": system_msg}]
            for turn in (recent_turns or [])[-6:]:
                role = "assistant" if turn.get("role") == "assistant" else "user"
                text = str(turn.get("text") or "").strip()[:300]
                if text:
                    messages.append({"role": role, "content": text})
            messages.append({"role": "user", "content": prompt.strip()[:500]})

            # Support both Ollama (/api/chat) and OpenAI-compatible llama-server (/v1/chat/completions)
            is_openai_compat = self.base_url.endswith("/v1") or "/v1/chat" in self.base_url
            if is_openai_compat:
                url = (
                    self.base_url
                    if self.base_url.endswith("/chat/completions")
                    else f"{self.base_url}/chat/completions"
                )
                body = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.65,
                    "max_tokens": 120,
                    "stream": False,
                }
            else:
                url = (
                    self.base_url
                    if self.base_url.endswith("/api/chat")
                    else f"{self.base_url}/api/chat"
                )
                body = {
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {
                        "temperature": 0.65,
                        "num_predict": 120,
                        "num_ctx": 1536,
                    },
                }

            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw)

            content = ""
            if is_openai_compat:
                choices = data.get("choices") or []
                if choices:
                    content = str(choices[0].get("message", {}).get("content") or "").strip()
            else:
                content = str(data.get("message", {}).get("content") or "").strip()

            if not content or len(content) < 4:
                return None
            # Strip any accidental <think>...</think> blocks if a reasoning model is plugged in
            if "</think>" in content:
                content = content.split("</think>", 1)[-1].strip()
            return content[:700] or None
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            logger.debug("Local LLM call skipped (%s); using Level 1 reply", exc)
            return None
        finally:
            self._sem.release()
