import asyncio
import hmac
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

from app.config import (
    API_KEY,
    APP_ENV,
    CONVERSATION_MODEL_PATH,
    MODEL_PATH,
    SEARCH_MODEL_PATH,
    WALLET_API_KEY,
)
from app.conversation_store import ConversationModelStore
from app.converter import convert_prediction_fields, is_closed_booking_status
from app.features import (
    availability_request_to_features,
    request_to_features,
    requests_to_features,
)
from app.group_extractor import (
    apply_group_bulk_command,
    extract_group_from_files,
    extract_group_from_text_or_grid,
    get_group_extractor_capabilities,
)
from app.passport_extractor import (
    extract_passport_from_files,
    get_passport_extractor_capabilities,
)
from app.model_store import ModelStore
from app.schemas import (
    AvailabilityPredictionRequest,
    BulkPredictionItemResponse,
    GroupBulkCommandRequest,
    GroupExtractFilesRequest,
    GroupExtractTextRequest,
    BulkPredictionRequest,
    BulkPredictionResponse,
    ChatConverseRequest,
    ChatConverseResponse,
    ChatDispatchRequest,
    ChatDispatchResponse,
    ChatModelInfoResponse,
    ModelInfoResponse,
    ModelReloadResponse,
    PassportExtractRequest,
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
    wallet_api_key: str | None = None,
) -> FastAPI:
    store = model_store or ModelStore(MODEL_PATH)
    search_store = search_model_store or SearchModelStore(SEARCH_MODEL_PATH)
    conv_store = conversation_model_store or ConversationModelStore(
        CONVERSATION_MODEL_PATH
    )
    configured_api_key = API_KEY if api_key is None else api_key
    configured_wallet_api_key = (
        WALLET_API_KEY if wallet_api_key is None else wallet_api_key
    )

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

    async def require_wallet_api_key(
        x_wallet_api_key: Annotated[
            str | None, Header(alias="X-Wallet-API-Key")
        ] = None,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> None:
        if len(configured_wallet_api_key) < 32:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="A strong WALLET_API_KEY of at least 32 characters must be configured",
            )
        provided_key = x_wallet_api_key or x_api_key
        if not provided_key or not hmac.compare_digest(
            provided_key, configured_wallet_api_key
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Wallet API key",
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
        s_store_pre: SearchModelStore | None = getattr(
            request.app.state, "search_model_store", None
        )
        station_idx = (
            getattr((getattr(s_store_pre, "_bundle", None) or {}).get("model"), "station_index", None)
            if s_store_pre is not None and s_store_pre.ready
            else None
        )
        train_idx = (
            getattr((getattr(s_store_pre, "_bundle", None) or {}).get("model"), "train_index", None)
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
            station_index=station_idx,
            train_index=train_idx,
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
        s_store_pre: SearchModelStore | None = getattr(
            request.app.state, "search_model_store", None
        )
        station_idx = (
            getattr((getattr(s_store_pre, "_bundle", None) or {}).get("model"), "station_index", None)
            if s_store_pre is not None and s_store_pre.ready
            else None
        )
        train_idx = (
            getattr((getattr(s_store_pre, "_bundle", None) or {}).get("model"), "train_index", None)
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
            station_index=station_idx,
            train_index=train_idx,
        )
        parsed_search: dict[str, Any] | None = None
        if not res.get("handled"):
            s_store: SearchModelStore = request.app.state.search_model_store
            if s_store.ready:
                from app.memory_dialogue_engine import (
                    apply_memory_to_parsed_search,
                    expand_personal_aliases,
                )

                prev_ctx = (
                    payload.previousContext.model_dump()
                    if payload.previousContext is not None
                    else None
                )
                effective_prompt = str(res.get("resolvedPrompt") or payload.prompt)
                effective_prompt, alias_applied = expand_personal_aliases(
                    effective_prompt, payload.userContext
                )
                parsed_search = s_store.parse(
                    effective_prompt,
                    previous_context=prev_ctx,
                    nearby_radius_km=payload.nearbyRadiusKm,
                    nearby_limit=payload.nearbyLimit,
                    corridor_hub_limit=payload.corridorHubLimit,
                )
                if alias_applied:
                    parsed_search["memoryApplied"] = alias_applied
                parsed_search = apply_memory_to_parsed_search(
                    parsed_search,
                    effective_prompt,
                    payload.userContext,
                    station_idx,
                )
                # Final Zero-False-Positive Station-Authenticity Gate:
                # If search_nlu couldn't verify BOTH stations as authentic Indian railway stations
                # (e.g. random English/Hinglish sentences like "monday to friday", "dil se shukriya",
                # "compare iphone to samsung", "story from ramayana to mahabharata"),
                # redirect cleanly instead of hitting IRCTC!
                is_authentic = s_store.is_authentic_route_pair(
                    effective_prompt,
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

    # ================= ISOLATED AI GROUP-BOOKING UNSTRUCTURED EXTRACTOR =================
    ocr_semaphore = asyncio.Semaphore(2)

    @application.get(
        "/v1/group/capabilities",
        tags=["group-import"],
        dependencies=[Depends(require_api_key)],
    )
    def group_capabilities_ep() -> dict:
        return get_group_extractor_capabilities()

    @application.post(
        "/v1/group/extract-text",
        tags=["group-import"],
        dependencies=[Depends(require_api_key)],
    )
    def group_extract_text_ep(payload: GroupExtractTextRequest) -> dict:
        return extract_group_from_text_or_grid(
            raw_text=payload.rawText,
            grid_rows=payload.gridRows,
            file_name=payload.fileName,
        )

    @application.post(
        "/v1/group/extract-files",
        tags=["group-import"],
        dependencies=[Depends(require_api_key)],
    )
    async def group_extract_files_ep(payload: GroupExtractFilesRequest) -> dict:
        async with ocr_semaphore:
            return await asyncio.to_thread(
                extract_group_from_files,
                [f.model_dump() for f in payload.files],
            )

    @application.post(
        "/v1/group/bulk-command",
        tags=["group-import"],
        dependencies=[Depends(require_api_key)],
    )
    def group_bulk_command_ep(payload: GroupBulkCommandRequest) -> dict:
        return apply_group_bulk_command(payload.command, payload.passengers)

    # ================= PASSPORT EXTRACTOR (SEPARATE WALLET_API_KEY) =================

    @application.get(
        "/v1/passport/capabilities",
        tags=["passport"],
        dependencies=[Depends(require_wallet_api_key)],
    )
    def passport_capabilities_ep() -> dict:
        return get_passport_extractor_capabilities()

    @application.post(
        "/v1/passport/extract",
        tags=["passport"],
        dependencies=[Depends(require_wallet_api_key)],
    )
    async def passport_extract_ep(payload: PassportExtractRequest) -> dict:
        async with ocr_semaphore:
            return await asyncio.to_thread(
                extract_passport_from_files,
                [f.model_dump() for f in payload.files],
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
