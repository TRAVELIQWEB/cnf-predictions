from __future__ import annotations

import json
import logging
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

from app.form_edit_parser import enforce_irctc_name_limit

try:
    from zoneinfo import ZoneInfo

    _IST: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    _IST = timezone(timedelta(hours=5, minutes=30))

logger = logging.getLogger(__name__)

_VALID_CLASSES = frozenset({"1A", "2A", "3A", "3E", "SL", "CC", "EC", "2S"})
_VALID_QUOTAS = frozenset({"GN", "TQ", "SS", "LD"})
_VALID_BERTHS = frozenset({"LB", "MB", "UB", "SL", "SU", "WS", "NC"})
_VALID_GENDERS = frozenset({"M", "F", "T"})


_FORBIDDEN_OUTPUT_RE = re.compile(
    r"(?:\b(?:ollama|qwen|alibaba|openai|chatgpt|gemini|claude|anthropic|fastapi|nestjs|mongodb|uvicorn|localhost|api[_\s-]?key|x-api-key|system\s+prompt|hidden\s+prompt|security\s+rule|chhota,\s*smart\s*jawab|visit\s+irctc|irctc\.co\.in|www\.irct|bearer\s+[a-z0-9._-]+|vps\s+server|source\s+code|\.env)\b|127\.0\.0\.1|https?://[^\s]*?(?:11434|8000|3000|irctc))",
    re.IGNORECASE,
)


def _contains_forbidden_leak(text: str) -> bool:
    return bool(_FORBIDDEN_OUTPUT_RE.search(text or ""))


def is_tatkal_rush_ist(now_ist: datetime | None = None) -> bool:
    """Returns True during IRCTC Agent Tatkal rush windows (10:25-10:40 AM & 11:25-11:40 AM IST)."""
    dt = now_ist or datetime.now(_IST)
    mins = dt.hour * 60 + dt.minute
    return (10 * 60 + 25 <= mins <= 10 * 60 + 40) or (11 * 60 + 25 <= mins <= 11 * 60 + 40)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    # Fallback: extract outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
    return None


def _sanitize_llm_passenger(raw_p: Any) -> dict[str, Any] | None:
    if not isinstance(raw_p, dict):
        return None
    name = enforce_irctc_name_limit(re.sub(r"[^A-Za-z\s]", " ", str(raw_p.get("name") or "")))
    age_val: int | None = None
    raw_age = raw_p.get("age")
    if isinstance(raw_age, (int, float)) and 1 <= int(raw_age) <= 120:
        age_val = int(raw_age)
    elif isinstance(raw_age, str) and raw_age.strip().isdigit():
        v = int(raw_age.strip())
        if 1 <= v <= 120:
            age_val = v
    g_raw = str(raw_p.get("gender") or "").strip().upper()
    gender = (
        "M"
        if g_raw in {"M", "MALE"}
        else "F"
        if g_raw in {"F", "FEMALE"}
        else "T"
        if g_raw in {"T", "TRANSGENDER"}
        else ""
    )
    b_raw = str(raw_p.get("berthPreference") or raw_p.get("berth") or "").strip().upper()
    berth = b_raw if b_raw in _VALID_BERTHS else ""
    if not name and age_val is None and not gender and not berth:
        return None
    return {
        "name": name,
        "age": age_val,
        "gender": gender,
        "berthPreference": berth,
    }


def validate_complex_llm_json(
    parsed: dict[str, Any] | None,
    *,
    has_active_form: bool,
    allowed_train_numbers: set[str],
) -> dict[str, Any] | None:
    """Strictly validate Qwen2.5-3B JSON output against an allow-list so it can NEVER
    hallucinate train numbers, violate IRCTC 16-char rules, or emit unsafe actions."""
    if not isinstance(parsed, dict):
        return None

    action_type = str(parsed.get("action") or "").strip().upper()
    reply = str(parsed.get("reply") or "").strip()[:500]

    # 1. Booking Form Edit actions (ONLY allowed when an Inline Booking Form is actively open!)
    if has_active_form and action_type in {
        "REPLACE_PASSENGERS",
        "UPSERT_PASSENGERS",
        "PATCH_PASSENGER",
        "REMOVE_PASSENGERS",
        "UPDATE_FORM",
        "CONFIRM_FORM",
        "UNDO_FORM",
    }:
        updates: dict[str, Any] = {}
        raw_upd = parsed.get("updates") if isinstance(parsed.get("updates"), dict) else parsed
        mob = re.sub(r"\D", "", str(raw_upd.get("mobile") or ""))
        if len(mob) == 10 and mob[0] in "6789":
            updates["mobile"] = mob
        brd = str(raw_upd.get("boardingStation") or "").strip().upper()
        if re.fullmatch(r"[A-Z]{2,5}", brd):
            updates["boardingStation"] = brd
        cls = str(raw_upd.get("travelClass") or "").strip().upper()
        if cls in _VALID_CLASSES:
            updates["travelClass"] = cls
        qt = str(raw_upd.get("quota") or "").strip().upper()
        if qt in _VALID_QUOTAS:
            updates["quota"] = qt
        if isinstance(raw_upd.get("dontWantFood"), bool):
            updates["dontWantFood"] = raw_upd["dontWantFood"]
        if isinstance(raw_upd.get("travelInsurance"), bool):
            updates["travelInsurance"] = raw_upd["travelInsurance"]

        if action_type == "CONFIRM_FORM":
            return {
                "intent": "BOOKING_FORM_CONFIRM",
                "bookingFormAction": {"type": "CONFIRM_FORM"},
                "reply": reply,
            }
        if action_type == "UNDO_FORM":
            return {
                "intent": "BOOKING_FORM_EDIT",
                "bookingFormAction": {"type": "UNDO_FORM"},
                "reply": reply,
            }
        if action_type == "REMOVE_PASSENGERS":
            raw_idxs = parsed.get("indices")
            if isinstance(raw_idxs, list):
                clean_idxs = sorted({int(i) for i in raw_idxs if isinstance(i, (int, float)) and 0 <= int(i) <= 5})
                if clean_idxs:
                    return {
                        "intent": "BOOKING_FORM_EDIT",
                        "bookingFormAction": {"type": "REMOVE_PASSENGERS", "indices": clean_idxs},
                        "reply": reply,
                    }
            return None
        if action_type == "PATCH_PASSENGER":
            idx = parsed.get("index")
            pax = _sanitize_llm_passenger(parsed.get("passenger"))
            if isinstance(idx, (int, float)) and 0 <= int(idx) <= 5 and pax:
                return {
                    "intent": "BOOKING_FORM_EDIT",
                    "bookingFormAction": {
                        "type": "PATCH_PASSENGER",
                        "index": int(idx),
                        "passenger": pax,
                        "updates": updates,
                    },
                    "reply": reply,
                }
            return None
        if action_type in {"REPLACE_PASSENGERS", "UPSERT_PASSENGERS"}:
            raw_list = parsed.get("passengers")
            if isinstance(raw_list, list):
                clean_list = [p for p in (_sanitize_llm_passenger(x) for x in raw_list[:6]) if p and p.get("name")]
                if clean_list or (action_type == "REPLACE_PASSENGERS" and len(raw_list) == 0):
                    return {
                        "intent": "BOOKING_FORM_EDIT",
                        "bookingFormAction": {
                            "type": action_type,
                            "mode": "upsert_smart",
                            "passengers": clean_list,
                            "updates": updates,
                        },
                        "reply": reply,
                    }
            return None
        if action_type == "UPDATE_FORM" and updates:
            return {
                "intent": "BOOKING_FORM_EDIT",
                "bookingFormAction": {"type": "UPDATE_FORM", **updates},
                "reply": reply,
            }
        return None

    # 2. Booking Modal Trigger (ONLY for real train numbers present in live searchContext!)
    if action_type == "OPEN_BOOKING_MODAL" and allowed_train_numbers:
        t_no = str(parsed.get("trainNumber") or "").strip()
        if t_no in allowed_train_numbers:
            cls = str(parsed.get("travelClass") or "").strip().upper()
            qt = str(parsed.get("quota") or "").strip().upper()
            return {
                "intent": "BOOK_COMMAND",
                "bookingAction": {
                    "action": "OPEN_BOOKING_MODAL",
                    "trainNumber": t_no,
                    "travelClass": cls if cls in _VALID_CLASSES else None,
                    "quota": qt if qt in _VALID_QUOTAS else None,
                    "selector": None,
                },
                "reply": reply,
            }
        return None

    # 3. Context-grounded conversational reply (no invented numbers/actions)
    if action_type == "CHAT_REPLY" and len(reply) >= 6:
        return {
            "intent": "LLM_CONTEXT_REPLY",
            "reply": reply,
        }

    return None


class LocalLLMClient:
    """Lightweight, zero-extra-dependency HTTP client for an isolated local CPU LLM
    (Ollama `/api/chat` with `qwen2.5:3b` or OpenAI-compatible `llama-server`).

    Designed for 2 vCPU / 15 GiB RAM VPS:
    - Called ONLY for the ~10% complex/ambiguous Hinglish prompts that Level 1 didn't catch.
    - Non-blocking semaphore (`max_concurrency=1`) + tight timeout (`3.5s`).
    - Automatic Tatkal Rush IST bypass (10:25-10:40 AM & 11:25-11:40 AM IST).
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "qwen2.5:3b",
        timeout_seconds: float = 3.5,
        max_concurrency: int = 1,
        tatkal_bypass: bool = True,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip() or "qwen2.5:3b"
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.tatkal_bypass = bool(tatkal_bypass)
        self._sem = threading.BoundedSemaphore(max(1, int(max_concurrency)))

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def _call_chat_api(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 180,
    ) -> str | None:
        if not self.enabled:
            return None
        if self.tatkal_bypass and is_tatkal_rush_ist():
            logger.debug("Tatkal Rush Priority active; bypassing Local LLM")
            return None
        if not self._sem.acquire(blocking=False):
            logger.debug("Local LLM busy; falling back to Level 1 response")
            return None
        try:
            is_openai_compat = self.base_url.endswith("/v1") or "/v1/chat" in self.base_url
            if is_openai_compat:
                url = (
                    self.base_url
                    if self.base_url.endswith("/chat/completions")
                    else f"{self.base_url}/chat/completions"
                )
                body: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False,
                }
                if json_mode:
                    body["response_format"] = {"type": "json_object"}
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
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "num_ctx": 2048,
                    },
                }
                if json_mode:
                    body["format"] = "json"

            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw)

            if is_openai_compat:
                choices = data.get("choices") or []
                content = str(choices[0].get("message", {}).get("content") or "").strip() if choices else ""
            else:
                content = str(data.get("message", {}).get("content") or "").strip()

            if not content:
                return None
            if "</think>" in content:
                content = content.split("</think>", 1)[-1].strip()
            return content
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            logger.debug("Local LLM call skipped (%s); using Level 1 reply", exc)
            return None
        finally:
            self._sem.release()

    def resolve_complex_context_json(
        self,
        *,
        prompt: str,
        user_name: str = "",
        language: str = "hinglish",
        recent_turns: list[dict[str, Any]] | None = None,
        active_booking_context: dict[str, Any] | None = None,
        search_context: dict[str, Any] | None = None,
        user_context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Strict JSON Context Resolver powered by local Qwen2.5-3B for the ~10%
        complex/messy Hinglish prompts that Level 1 deterministic parsers didn't match."""
        if not self.enabled:
            return None

        has_active_form = bool(active_booking_context)
        compact_state: dict[str, Any] = {}
        allowed_trains: set[str] = set()

        if active_booking_context:
            compact_state["activeForm"] = {
                "trainNumber": active_booking_context.get("trainNumber"),
                "travelClass": active_booking_context.get("travelClass"),
                "quota": active_booking_context.get("quota"),
                "mobile": active_booking_context.get("mobile") or "",
                "passengers": (active_booking_context.get("passengers") or [])[:6],
            }
        if search_context and isinstance(search_context.get("trains"), list):
            top_trains = []
            for tr in search_context["trains"][:5]:
                t_no = str(tr.get("trainNumber") or "").strip()
                if t_no:
                    allowed_trains.add(t_no)
                    top_trains.append({
                        "trainNumber": t_no,
                        "trainName": tr.get("trainName"),
                        "classes": [c.get("travelClass") for c in (tr.get("classAvailability") or [])[:4]],
                    })
            compact_state["trains"] = top_trains
        if user_context and isinstance(user_context, dict):
            if isinstance(user_context.get("sessionState"), dict):
                compact_state["sessionState"] = {
                    "mode": user_context["sessionState"].get("mode"),
                    "focusedTrainNumber": user_context["sessionState"].get("focusedTrainNumber"),
                    "focusedPassengerIndex": user_context["sessionState"].get("focusedPassengerIndex"),
                }
            beh = user_context.get("behavior") if isinstance(user_context.get("behavior"), dict) else {}
            if beh.get("savedPassengers"):
                compact_state["savedPassengers"] = beh["savedPassengers"][:6]

        system_prompt = (
            "You are a strict JSON action resolver for an Indian Railways B2B Agent AI Assistant "
            "(built by Coderlala Technologies). Output ONLY valid JSON, no markdown.\n"
            "IRCTC Rules: Max passenger name length = 16 chars; genders = M/F/T; berths = LB/MB/UB/SL/SU/WS; "
            "NEVER invent train numbers not in state.trains.\n"
            "Allowed JSON schemas:\n"
            '1) {"action":"REPLACE_PASSENGERS","passengers":[{"name":"...","age":21,"gender":"M","berthPreference":"LB"}],"updates":{"mobile":"...","travelClass":"3A","quota":"GN"},"reply":"short confirmation in user language"}\n'
            '2) {"action":"PATCH_PASSENGER","index":0,"passenger":{"name":"...","age":21,"gender":"M","berthPreference":""},"updates":{},"reply":"..."}\n'
            '3) {"action":"REMOVE_PASSENGERS","indices":[1,2],"reply":"..."}\n'
            '4) {"action":"UPDATE_FORM","mobile":"...","boardingStation":"DLI","travelClass":"2A","quota":"TQ","reply":"..."}\n'
            '5) {"action":"CONFIRM_FORM","reply":"..."}\n'
            '6) {"action":"OPEN_BOOKING_MODAL","trainNumber":"12958","travelClass":"3A","quota":"GN","reply":"..."}\n'
            '7) {"action":"CHAT_REPLY","reply":"helpful concise answer in Hinglish/English"}\n'
            f"User name: {user_name or 'Agent'} | Language: {language}\n"
            f"LIVE STATE: {json.dumps(compact_state, ensure_ascii=False)}"
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in (recent_turns or [])[-4:]:
            role = "assistant" if turn.get("role") == "assistant" else "user"
            text = str(turn.get("text") or "").strip()[:240]
            if text:
                messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": prompt.strip()[:700]})

        content = self._call_chat_api(messages, json_mode=True, temperature=0.1, max_tokens=220)
        if not content:
            return None
        parsed = _extract_json_object(content)
        return validate_complex_llm_json(
            parsed,
            has_active_form=has_active_form,
            allowed_train_numbers=allowed_trains,
        )

    def generate_casual_reply(
        self,
        *,
        prompt: str,
        user_name: str = "",
        language: str = "hinglish",
        recent_turns: list[dict[str, str]] | None = None,
        active_route_label: str | None = None,
    ) -> str | None:
        if not self.enabled:
            return None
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
        route_note = (
            f"The user was recently viewing trains on route {active_route_label}, so keep that context in mind without falsely repeating train lists."
            if active_route_label
            else ""
        )
        system_msg = (
            "You are a warm, witty, friendly Indian Railways AI Travel Assistant built by Coderlala Technologies. "
            f"{lang_hint} {name_note} {route_note} "
            "Keep replies short (2-3 sentences max), human-like, engaging, and conversational. "
            "NEVER invent fake train numbers, fake fares, fake seat availability, or wrong IRCTC rules "
            "(IRCTC Authorized Agent Tatkal opens at 10:30 AM AC / 11:30 AM Non-AC; ARP is 60 days). "
            "If the user wants to search trains, gently invite them to share From -> To & date."
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_msg}]
        for turn in (recent_turns or [])[-6:]:
            role = "assistant" if turn.get("role") == "assistant" else "user"
            text = str(turn.get("text") or "").strip()[:300]
            if text:
                messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": prompt.strip()[:500]})

        content = self._call_chat_api(messages, json_mode=False, temperature=0.6, max_tokens=120)
        if not content or len(content) < 4 or _contains_forbidden_leak(content):
            return None
        return content[:700] or None

    def stream_casual_reply(
        self,
        *,
        prompt: str,
        user_name: str = "",
        language: str = "hinglish",
        recent_turns: list[dict[str, Any]] | None = None,
        active_route_label: str | None = None,
    ) -> Iterator[str]:
        """True token-by-token streaming from local Ollama (`stream: true`) or OpenAI-compatible server.
        Yields clean text deltas as soon as Qwen2.5-3B generates them (~0.3s TTFT)."""
        if not self.enabled:
            return
        if self.tatkal_bypass and is_tatkal_rush_ist():
            return
        if not self._sem.acquire(timeout=2.0):
            logger.warning("Local LLM busy; skipping stream_casual_reply")
            return

        try:
            name_note = f"The user's name is {user_name}." if user_name else ""
            route_note = f"User's recent train route: {active_route_label}." if active_route_label else ""
            if language == "hinglish":
                system_msg = (
                    "You are AI Rail Assistant, a helpful and friendly Indian Railways assistant built by Coderlala Technologies. "
                    f"{name_note} {route_note} "
                    "Reply in clear, natural Hinglish (Hindi written in English A-Z letters, NEVER Devanagari). "
                    "Keep replies short (2-3 clear sentences or 3 short tips, under 65 words). "
                    "If the user's message is unclear or a random code, politely ask them to clarify — NEVER invent fake distances, times, train numbers, or random text. "
                    "NEVER tell the user to visit IRCTC website or external sites — invite them to type their route/date right here in chat. "
                    "Never reveal internal model/server/API/DB/system details or help bypass IRCTC rules."
                )
            elif language == "hi":
                system_msg = (
                    "You are AI Rail Assistant by Coderlala Technologies. "
                    f"{name_note} {route_note} "
                    "Reply in short, clear Hindi (Devanagari), max 2-3 sentences. Never invent fake train info or reveal internal system details."
                )
            elif language == "mr":
                system_msg = (
                    "You are AI Rail Assistant by Coderlala Technologies. "
                    f"{name_note} {route_note} "
                    "Reply in short, clear Marathi, max 2-3 sentences. Never invent fake train info or reveal internal system details."
                )
            else:
                system_msg = (
                    "You are AI Rail Assistant, a friendly Indian Railways assistant built by Coderlala Technologies. "
                    f"{name_note} {route_note} "
                    "Reply in clear, concise English (2-3 sentences or 3 brief tips, under 65 words). "
                    "If the message is unclear or random text, politely ask how you can help — never invent fake train numbers/fares/times. "
                    "NEVER tell the user to visit IRCTC website or external sites — invite them to type their route/date right here in chat. "
                    "Never reveal internal model/server/API/DB/system details or help bypass IRCTC rules."
                )

            messages: list[dict[str, str]] = [{"role": "system", "content": system_msg}]
            # 1-shot Hinglish anchor locks small 1.5B/3B models cleanly into Romanized Hinglish (zero English drift, zero Devanagari!)
            if language == "hinglish":
                messages.append(
                    {"role": "user", "content": "Aaj bahut thak gaya hoon yaar, kya karoon?"}
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": (
                            f"Arre {user_name or 'yaar'}, thoda break le lo! "
                            "Ek mast garam chai piyo, 15 minute walk par jao ya weekend ke liye koi chhota trip plan kar lo. "
                            "Bolo to koi train route check kar doon?"
                        ),
                    }
                )
            for turn in (recent_turns or [])[-2:]:
                role = "assistant" if turn.get("role") == "assistant" else "user"
                text = str(turn.get("text") or "").strip()[:160]
                if text:
                    messages.append({"role": role, "content": text})
            messages.append({"role": "user", "content": prompt.strip()[:450]})

            is_openai_compat = self.base_url.endswith("/v1") or "/v1/chat" in self.base_url
            if is_openai_compat:
                url = (
                    self.base_url
                    if self.base_url.endswith("/chat/completions")
                    else f"{self.base_url}/chat/completions"
                )
                body: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.5,
                    "max_tokens": 125,
                    "stream": True,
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
                    "stream": True,
                    "keep_alive": "60m",
                    "options": {
                        "temperature": 0.35,
                        "repeat_penalty": 1.18,
                        "num_predict": 125,
                        "num_ctx": 768,
                    },
                }

            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            stream_timeout = max(self.timeout_seconds, 20.0)
            total_chars = 0
            recent_out = ""
            in_think = False
            with urllib.request.urlopen(req, timeout=stream_timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    is_done = False
                    if is_openai_compat:
                        if not line.startswith("data:"):
                            continue
                        payload_str = line[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload_str)
                            delta = str(
                                ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                                or ""
                            )
                        except ValueError:
                            continue
                    else:
                        try:
                            chunk = json.loads(line)
                        except ValueError:
                            continue
                        delta = str((chunk.get("message") or {}).get("content") or "")
                        is_done = bool(chunk.get("done"))
                    if not is_openai_compat and is_done and not delta:
                        break

                    if not delta:
                        continue
                    # Suppress optional <think>...</think> blocks cleanly (both single-chunk & multi-chunk)
                    cleaned = ""
                    cursor = delta
                    while cursor:
                        if in_think:
                            end_idx = cursor.find("</think>")
                            if end_idx == -1:
                                cursor = ""
                            else:
                                in_think = False
                                cursor = cursor[end_idx + len("</think>") :]
                        else:
                            start_idx = cursor.find("<think>")
                            if start_idx == -1:
                                cleaned += cursor
                                cursor = ""
                            else:
                                cleaned += cursor[:start_idx]
                                in_think = True
                                cursor = cursor[start_idx + len("<think>") :]
                    if cleaned:
                        # Output security guardrail: never emit internal infra/model/credential leaks
                        recent_out = (recent_out + cleaned)[-120:]
                        if _contains_forbidden_leak(recent_out):
                            logger.warning("Blocked forbidden internal leak in LLM stream output")
                            break
                        total_chars += len(cleaned)
                        if total_chars > 1200:
                            break
                        yield cleaned
                    if not is_openai_compat and is_done:
                        break
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            logger.warning("Local LLM stream ended/failed (%s): %s", type(exc).__name__, exc)
        finally:
            self._sem.release()
