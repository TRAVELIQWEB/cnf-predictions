import hmac
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from typing import Annotated
from zoneinfo import ZoneInfo

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.config import (
    API_KEY,
    APP_ENV,
    CONVERSATION_MODEL_PATH,
    LOCAL_LLM_MAX_CONCURRENCY,
    LOCAL_LLM_MODEL,
    LOCAL_LLM_TATKAL_BYPASS,
    LOCAL_LLM_TIMEOUT_SECONDS,
    LOCAL_LLM_URL,
    MODEL_PATH,
    SEARCH_MODEL_PATH,
)
from app.conversation_store import ConversationModelStore
from app.local_llm_client import LocalLLMClient
from app.converter import convert_prediction_fields, is_closed_booking_status
from app.features import (
    availability_request_to_features,
    request_to_features,
    requests_to_features,
)
from app.model_store import ModelStore
from app.schemas import (
    AvailabilityPredictionRequest,
    BulkPredictionItemResponse,
    BulkPredictionRequest,
    BulkPredictionResponse,
    ChatConverseRequest,
    ChatConverseResponse,
    ChatDispatchRequest,
    ChatDispatchResponse,
    ChatLlmStreamRequest,
    ChatModelInfoResponse,
    ModelInfoResponse,
    ModelReloadResponse,
    PredictionRequest,
    PredictionResponse,
    SearchModelInfoResponse,
    SearchParseRequest,
    SearchParseResponse,
    SearchRecommendRequest,
    SearchRecommendResponse,
)
from app.search_recommender import build_smart_recommendations
from app.search_store import SearchModelStore


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
_IST = ZoneInfo("Asia/Kolkata")


def _ensure_valid_observation_window(journey_date: date, observed_at: datetime) -> None:
    local_observation_date = observed_at.astimezone(_IST).date()
    if (journey_date - local_observation_date).days < 0:
        raise ValueError("journey_date must not be before observed_at in Indian Standard Time")


def create_app(
    model_store: ModelStore | None = None,
    api_key: str | None = None,
    search_model_store: SearchModelStore | None = None,
    conversation_model_store: ConversationModelStore | None = None,
) -> FastAPI:
    store = model_store or ModelStore(MODEL_PATH)
    search_store = search_model_store or SearchModelStore(SEARCH_MODEL_PATH)
    conv_store = conversation_model_store or ConversationModelStore(
        CONVERSATION_MODEL_PATH
    )
    configured_api_key = API_KEY if api_key is None else api_key

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        store.load()
        search_store.load()
        conv_store.load()
        yield

    application = FastAPI(
        title="Rail Confirmation Probability API",
        description="Estimates the chance that every passenger on a booking is fully confirmed.",
        version="1.4.0",
        docs_url="/docs" if APP_ENV != "production" else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    application.state.model_store = store
    application.state.search_model_store = search_store
    application.state.conversation_model_store = conv_store
    application.state.local_llm_client = LocalLLMClient(
        base_url=LOCAL_LLM_URL,
        model=LOCAL_LLM_MODEL,
        timeout_seconds=LOCAL_LLM_TIMEOUT_SECONDS,
        max_concurrency=LOCAL_LLM_MAX_CONCURRENCY,
        tatkal_bypass=LOCAL_LLM_TATKAL_BYPASS,
    )

    async def require_api_key(
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> None:
        if len(configured_api_key) < 32:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="A strong API_KEY of at least 32 characters must be configured",
            )
        if not x_api_key or not hmac.compare_digest(x_api_key, configured_api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )

    @application.get("/health/live", tags=["health"])
    async def live() -> dict[str, str]:
        return {"status": "alive"}

    @application.get("/health/ready", tags=["health"])
    def ready(request: Request) -> dict[str, str]:
        model_store: ModelStore = request.app.state.model_store
        if not model_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained confirmation model is loaded",
            )
        if len(configured_api_key) < 32:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="A strong API_KEY of at least 32 characters must be configured",
            )
        return {"status": "ready", "model_version": model_store.model_version or ""}

    @application.get(
        "/v1/model/info",
        response_model=ModelInfoResponse,
        tags=["model"],
        dependencies=[Depends(require_api_key)],
    )
    def model_info(request: Request) -> ModelInfoResponse:
        model_store: ModelStore = request.app.state.model_store
        metadata_fn = getattr(model_store, "metadata", None)
        if callable(metadata_fn):
            return ModelInfoResponse(**metadata_fn())
        return ModelInfoResponse(
            ready=bool(model_store.ready),
            model_version=model_store.model_version,
        )

    @application.post(
        "/v1/model/reload",
        response_model=ModelReloadResponse,
        tags=["model"],
        dependencies=[Depends(require_api_key)],
    )
    def reload_model(request: Request) -> ModelReloadResponse:
        model_store: ModelStore = request.app.state.model_store
        reload_fn = getattr(model_store, "reload_if_needed", None)
        reloaded = bool(reload_fn(force=True)) if callable(reload_fn) else False
        return ModelReloadResponse(
            reloaded=reloaded,
            ready=bool(model_store.ready),
            model_version=model_store.model_version,
        )

    @application.post(
        "/v1/predict",
        response_model=PredictionResponse,
        tags=["prediction"],
        dependencies=[Depends(require_api_key)],
    )
    def predict(
        payload: PredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        model_store: ModelStore = request.app.state.model_store
        if not model_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained confirmation model is loaded",
            )

        if is_closed_booking_status(payload.current_status):
            try:
                _ensure_valid_observation_window(payload.journey_date, payload.observed_at)
            except ValueError as error:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(error),
                ) from error
            raw_prob = 0.0
        else:
            try:
                features = request_to_features(payload)
            except ValueError as error:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(error),
                ) from error
            raw_prob = _predict_probabilities(model_store, features)[0]

        converted = convert_prediction_fields(
            raw_prob,
            raw_status=payload.current_status,
            passenger_count=payload.passenger_count,
        )
        return PredictionResponse(
            **converted,
            model_version=model_store.model_version or "unknown",
            prediction_generated_at=datetime.now(timezone.utc),
        )

    @application.post(
        "/v1/predict/availability",
        response_model=PredictionResponse,
        tags=["prediction"],
        summary="Predict confirmation probability from one availability/status snapshot",
        description=(
            "Uses the supplied observed availability or PNR status to estimate "
            "confirmation by chart preparation. It does not query live seat inventory."
        ),
        dependencies=[Depends(require_api_key)],
    )
    def predict_availability(
        payload: AvailabilityPredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        model_store: ModelStore = request.app.state.model_store
        if not model_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained confirmation model is loaded",
            )

        if is_closed_booking_status(payload.availability_status):
            try:
                _ensure_valid_observation_window(payload.journey_date, payload.observed_at)
            except ValueError as error:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(error),
                ) from error
            raw_prob = 0.0
        else:
            try:
                features = availability_request_to_features(payload)
            except ValueError as error:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(error),
                ) from error
            raw_prob = _predict_probabilities(model_store, features)[0]

        converted = convert_prediction_fields(
            raw_prob,
            raw_status=payload.availability_status,
            passenger_count=payload.passenger_count,
        )
        return PredictionResponse(
            **converted,
            model_version=model_store.model_version or "unknown",
            prediction_generated_at=datetime.now(timezone.utc),
        )

    @application.post(
        "/v1/predict/bulk",
        response_model=BulkPredictionResponse,
        tags=["prediction"],
        dependencies=[Depends(require_api_key)],
    )
    def predict_bulk(
        payload: BulkPredictionRequest,
        request: Request,
    ) -> BulkPredictionResponse:
        started_at = time.perf_counter()
        model_store: ModelStore = request.app.state.model_store
        if not model_store.ready:
            logger.warning("Bulk prediction failed: model not loaded")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained confirmation model is loaded",
            )

        active_items: list[PredictionRequest] = []
        active_indices: list[int] = []
        raw_probs: list[float] = [0.0] * len(payload.predictions)

        try:
            for index, item in enumerate(payload.predictions):
                if is_closed_booking_status(item.current_status):
                    _ensure_valid_observation_window(item.journey_date, item.observed_at)
                else:
                    active_items.append(item)
                    active_indices.append(index)
            if active_items:
                features = requests_to_features(active_items)
        except ValueError as error:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            logger.warning(
                "Bulk prediction validation failed: items=%d elapsed_ms=%.2f error=%s",
                len(payload.predictions),
                elapsed_ms,
                error,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(error),
            ) from error

        if active_items:
            scored_probs = _predict_probabilities(model_store, features)
            for idx, prob in zip(active_indices, scored_probs):
                raw_probs[idx] = prob

        generated_at = datetime.now(timezone.utc)
        version = model_store.model_version or "unknown"
        results: list[BulkPredictionItemResponse] = []
        for index, (item, probability) in enumerate(zip(payload.predictions, raw_probs)):
            converted = convert_prediction_fields(
                probability,
                raw_status=item.current_status,
                passenger_count=item.passenger_count,
            )
            results.append(
                BulkPredictionItemResponse(
                    index=index,
                    **converted,
                    model_version=version,
                    prediction_generated_at=generated_at,
                )
            )
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        summary = [
            {
                "index": r.index,
                "train_no": payload.predictions[r.index].train_no,
                "status": payload.predictions[r.index].current_status,
                "prediction": r.prediction,
                "pct": r.prediction_percentage,
            }
            for r in results[:10]
        ]
        logger.info(
            "Bulk prediction returned data: items=%d elapsed_ms=%.2f sample=%s",
            len(results),
            elapsed_ms,
            summary,
        )
        return BulkPredictionResponse(
            predictions=results,
            model_version=version,
            prediction_generated_at=generated_at,
        )

    @application.get(
        "/v1/search/model/info",
        response_model=SearchModelInfoResponse,
        tags=["search"],
        dependencies=[Depends(require_api_key)],
    )
    def search_model_info(request: Request) -> SearchModelInfoResponse:
        s_store: SearchModelStore = request.app.state.search_model_store
        return SearchModelInfoResponse(**s_store.metadata())

    @application.post(
        "/v1/search/model/reload",
        response_model=ModelReloadResponse,
        tags=["search"],
        dependencies=[Depends(require_api_key)],
    )
    def reload_search_model(request: Request) -> ModelReloadResponse:
        s_store: SearchModelStore = request.app.state.search_model_store
        reloaded = bool(s_store.reload_if_needed(force=True))
        return ModelReloadResponse(
            reloaded=reloaded,
            ready=bool(s_store.ready),
            model_version=s_store.model_version,
        )

    @application.post(
        "/v1/search/parse",
        response_model=SearchParseResponse,
        tags=["search"],
        dependencies=[Depends(require_api_key)],
    )
    def parse_search_prompt(
        payload: SearchParseRequest,
        request: Request,
    ) -> SearchParseResponse:
        s_store: SearchModelStore = request.app.state.search_model_store
        if not s_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained search NLU model is loaded",
            )
        prev_ctx = (
            payload.previousContext.model_dump(exclude_none=True)
            if payload.previousContext
            else None
        )
        try:
            parsed = s_store.parse(
                payload.prompt,
                previous_context=prev_ctx,
                nearby_radius_km=payload.nearbyRadiusKm,
                nearby_limit=payload.nearbyLimit,
                corridor_hub_limit=payload.corridorHubLimit,
            )
        except Exception:
            logger.exception("Search NLU prompt parsing failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Search NLU parser error",
            ) from None
        return SearchParseResponse(**parsed)

    @application.post(
        "/v1/search/recommend",
        response_model=SearchRecommendResponse,
        tags=["search"],
        dependencies=[Depends(require_api_key)],
    )
    def recommend_search_alternatives(
        payload: SearchRecommendRequest,
        request: Request,
    ) -> SearchRecommendResponse:
        m_store: ModelStore = request.app.state.model_store
        result = build_smart_recommendations(
            from_station=payload.fromStation.strip().upper(),
            to_station=payload.toStation.strip().upper(),
            journey_date=payload.journeyDate,
            quota=payload.quota.strip().upper(),
            passenger_count=payload.passengerCount,
            language=payload.language.strip().lower(),
            direct_candidates=[c.model_dump() for c in payload.directCandidates],
            nearby_candidates=[c.model_dump() for c in payload.nearbyCandidates],
            connecting_leg1_candidates=[
                c.model_dump() for c in payload.connectingLeg1Candidates
            ],
            connecting_leg2_candidates=[
                c.model_dump() for c in payload.connectingLeg2Candidates
            ],
            split_candidates=[
                c.model_dump() for c in payload.splitCandidates
            ],
            only_confirmed_connecting=payload.onlyConfirmedConnecting,
            model_store=m_store if m_store.ready else None,
            min_transfer_minutes=payload.minTransferMinutes,
            max_transfer_minutes=payload.maxTransferMinutes,
            max_recommendations=payload.maxRecommendations,
        )
        return SearchRecommendResponse(**result)

    @application.get(
        "/v1/chat/model/info",
        response_model=ChatModelInfoResponse,
        tags=["chat"],
        dependencies=[Depends(require_api_key)],
    )
    def chat_model_info(request: Request) -> ChatModelInfoResponse:
        c_store: ConversationModelStore = request.app.state.conversation_model_store
        return ChatModelInfoResponse(**c_store.metadata)

    @application.post(
        "/v1/chat/model/reload",
        response_model=ModelReloadResponse,
        tags=["chat"],
        dependencies=[Depends(require_api_key)],
    )
    def reload_chat_model(request: Request) -> ModelReloadResponse:
        c_store: ConversationModelStore = request.app.state.conversation_model_store
        reloaded = bool(c_store.reload_if_needed(force=True))
        return ModelReloadResponse(
            reloaded=reloaded,
            ready=bool(c_store.ready),
            model_version=c_store.model_version,
        )

    @application.post(
        "/v1/chat/converse",
        response_model=ChatConverseResponse,
        tags=["chat"],
        dependencies=[Depends(require_api_key)],
    )
    def chat_converse(
        payload: ChatConverseRequest,
        request: Request,
    ) -> ChatConverseResponse:
        c_store: ConversationModelStore = request.app.state.conversation_model_store
        if not c_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained conversation model is loaded",
            )
        llm_client: LocalLLMClient | None = getattr(
            request.app.state, "local_llm_client", None
        )
        s_store_pre: SearchModelStore | None = getattr(
            request.app.state, "search_model_store", None
        )
        station_idx = (
            getattr((getattr(s_store_pre, "_bundle", None) or {}).get("model"), "station_index", None)
            if s_store_pre is not None and s_store_pre.ready
            else None
        )
        res = c_store.converse(
            payload.prompt,
            user_name=payload.userName,
            has_previous_results=payload.hasPreviousResults,
            previous_route_label=payload.previousRouteLabel,
            recent_turns=[t.model_dump() for t in payload.recentTurns],
            search_context=payload.searchContext,
            active_booking_context=payload.activeBookingContext,
            user_context=payload.userContext,
            local_llm_client=llm_client,
            allow_llm_stream=payload.allowLlmStream,
            station_index=station_idx,
        )
        return ChatConverseResponse(**res)

    @application.post(
        "/v1/chat/dispatch",
        response_model=ChatDispatchResponse,
        tags=["chat"],
        dependencies=[Depends(require_api_key)],
    )
    def chat_dispatch(
        payload: ChatDispatchRequest,
        request: Request,
    ) -> ChatDispatchResponse:
        """Single-hop unified router: runs conversation_model first; if handled=False (TRAIN_SEARCH),
        runs search_nlu.parse() in-process with 0ms extra network hop!"""
        c_store: ConversationModelStore = request.app.state.conversation_model_store
        if not c_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained conversation model is loaded",
            )
        llm_client: LocalLLMClient | None = getattr(
            request.app.state, "local_llm_client", None
        )
        s_store_pre: SearchModelStore | None = getattr(
            request.app.state, "search_model_store", None
        )
        station_idx = (
            getattr((getattr(s_store_pre, "_bundle", None) or {}).get("model"), "station_index", None)
            if s_store_pre is not None and s_store_pre.ready
            else None
        )
        res = c_store.converse(
            payload.prompt,
            user_name=payload.userName,
            has_previous_results=payload.hasPreviousResults,
            previous_route_label=payload.previousRouteLabel,
            recent_turns=[t.model_dump() for t in payload.recentTurns],
            search_context=payload.searchContext,
            active_booking_context=payload.activeBookingContext,
            user_context=payload.userContext,
            local_llm_client=llm_client,
            allow_llm_stream=payload.allowLlmStream,
            station_index=station_idx,
        )
        parsed_search: dict[str, Any] | None = None
        if not res.get("handled"):
            s_store: SearchModelStore = request.app.state.search_model_store
            if s_store.ready:
                prev_ctx = (
                    payload.previousContext.model_dump()
                    if payload.previousContext is not None
                    else None
                )
                parsed_search = s_store.parse(
                    payload.prompt,
                    previous_context=prev_ctx,
                    nearby_radius_km=payload.nearbyRadiusKm,
                    nearby_limit=payload.nearbyLimit,
                    corridor_hub_limit=payload.corridorHubLimit,
                )
                # Final Zero-False-Positive Station-Authenticity Gate:
                # If search_nlu couldn't verify BOTH stations as authentic Indian railway stations
                # (e.g. random English/Hinglish sentences like "monday to friday", "dil se shukriya",
                # "compare iphone to samsung", "story from ramayana to mahabharata"),
                # redirect cleanly to Local LLM streaming instead of hitting IRCTC!
                is_authentic = s_store.is_authentic_route_pair(
                    payload.prompt,
                    parsed_search,
                    previous_context=prev_ctx,
                )
                if not is_authentic:
                    # 1. Run 100% self-hosted Smart Prompt Doctor (~5ms, ZERO Qwen2.5!) for exact station typos / unknown cities / same-station
                    from app.prompt_doctor import diagnose_failed_prompt

                    first_name = (payload.userName or "").strip().split(" ")[0]
                    name_sfx = f" {first_name}" if first_name else ""
                    doc_diag = diagnose_failed_prompt(
                        payload.prompt,
                        lang=str(res.get("language") or "hinglish"),
                        name_suffix=name_sfx,
                        has_previous_results=payload.hasPreviousResults,
                        previous_route_label=payload.previousRouteLabel,
                        has_active_booking=bool(payload.activeBookingContext and payload.activeBookingContext.get("trainNumber")),
                        station_index=station_idx,
                        user_context=payload.userContext,
                    )
                    if doc_diag:
                        res = {
                            **res,
                            "handled": True,
                            "intent": doc_diag["intent"],
                            "responseSource": "prompt_doctor",
                            "reply": doc_diag["reply"],
                            "quickSuggestions": doc_diag.get("quickSuggestions") or [],
                        }
                    else:
                        looks_like_failed_route_attempt = bool(
                            re.search(
                                r"\b(?:train|trains|ticket|seat|confirm|confrim|cnf|sleeper|tatkal|3a|2a|1a|sl|split|2\s*pnr)\b",
                                payload.prompt,
                                re.IGNORECASE,
                            )
                            and re.search(r"\b(?:se|to|from|->|→|ते|से)\b", payload.prompt, re.IGNORECASE)
                        )
                        if looks_like_failed_route_attempt:
                            res = {
                                **res,
                                "handled": True,
                                "intent": "ROUTE_STATION_CLARIFY",
                                "responseSource": "prompt_doctor",
                                "reply": (
                                    "Mujhe is route me exact **railway station / city name** clearly nahi mila 😊 "
                                    "Kripya exact **From → To station/city** likhein (jaise `Delhi se Lucknow kal confirm` ya `NDLS to JP 3A`)!"
                                ),
                                "quickSuggestions": [
                                    "Delhi se Lucknow kal confirm",
                                    "Delhi se Jaipur kal 3A",
                                    "Delhi se Mumbai kal 3A split 2 pnr",
                                ],
                            }
                        elif llm_client is not None and llm_client.enabled and payload.allowLlmStream:
                            res = {
                                **res,
                                "handled": True,
                                "intent": "OFF_TOPIC_UNKNOWN",
                                "responseSource": "local_llm_stream_pending",
                                "reply": "Sorry, ye mujhe clearly samajh nahi aaya 😊",
                                "quickSuggestions": (
                                    ["Agla din check karo", "Split option check kro", "Book"]
                                    if payload.hasPreviousResults
                                    else [
                                        "Delhi se Jaipur kal 3A",
                                        "Delhi se Mumbai kal 3A split 2 pnr",
                                        "Weekend trip suggest karo",
                                    ]
                                ),
                            }
                        else:
                            res = {
                                **res,
                                "handled": True,
                                "intent": "OFF_TOPIC_UNKNOWN",
                                "responseSource": "conversation_model",
                                "reply": (
                                    "Ye mujhe train route nahi laga 😊 — agar aapko koi train search karni ho to "
                                    "From → To aur date likhein (jaise `Delhi se Jaipur kal 3A`), ya koi aur sawaal puchhein!"
                                ),
                                "quickSuggestions": [
                                    "Delhi se Jaipur kal 3A",
                                    "Delhi se Jodhpur kal 3A split 2 pnr",
                                    "12952 chart time",
                                ],
                            }
                    parsed_search = None
        return ChatDispatchResponse(**res, parsedSearch=parsed_search)

    @application.post(
        "/v1/chat/llm-stream",
        tags=["chat"],
        dependencies=[Depends(require_api_key)],
    )
    def chat_llm_stream(
        payload: ChatLlmStreamRequest,
        request: Request,
    ) -> StreamingResponse:
        """Streams real token-by-token deltas from local Ollama Qwen2.5-3B (`stream: true`)."""
        llm_client: LocalLLMClient | None = getattr(
            request.app.state, "local_llm_client", None
        )

        def _event_gen():
            # Flush SSE headers immediately so reverse proxies & Axios enter streaming mode at 0ms
            yield ": open\n\n"
            parts: list[str] = []
            if llm_client is not None and llm_client.enabled:
                for delta in llm_client.stream_casual_reply(
                    prompt=payload.prompt,
                    user_name=payload.userName or "",
                    language=payload.language or "hinglish",
                    recent_turns=[t.model_dump() for t in payload.recentTurns],
                    active_route_label=payload.previousRouteLabel,
                ):
                    parts.append(delta)
                    yield f"event: token\ndata: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
            yield f"event: done\ndata: {json.dumps({'reply': ''.join(parts).strip()}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    return application


def _predict_probabilities(model_store: ModelStore, features: pd.DataFrame) -> list[float]:
    try:
        return model_store.predict_probabilities(features)
    except RuntimeError:
        logger.exception("Confirmation model inference failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Confirmation model is temporarily unavailable",
        ) from None


app = create_app()
