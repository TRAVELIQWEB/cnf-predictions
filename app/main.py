import hmac
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status

from app.config import API_KEY, APP_ENV, MODEL_PATH
from app.features import (
    availability_request_to_features,
    request_to_features,
)
from app.model_store import ModelStore
from app.schemas import (
    AvailabilityPredictionRequest,
    BulkPredictionItemResponse,
    BulkPredictionRequest,
    BulkPredictionResponse,
    ModelInfoResponse,
    ModelReloadResponse,
    PredictionRequest,
    PredictionResponse,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_app(
    model_store: ModelStore | None = None,
    api_key: str | None = None,
) -> FastAPI:
    store = model_store or ModelStore(MODEL_PATH)
    configured_api_key = API_KEY if api_key is None else api_key

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        store.load()
        yield

    application = FastAPI(
        title="Rail Confirmation Probability API",
        description="Estimates the chance that every passenger on a booking is fully confirmed.",
        version="1.1.0",
        docs_url="/docs" if APP_ENV != "production" else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    application.state.model_store = store

    async def require_api_key(
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> None:
        if len(configured_api_key) < 32:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="A strong API_KEY of at least 32 characters must be configured",
            )
        if x_api_key is None or not hmac.compare_digest(
            x_api_key,
            configured_api_key,
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )

    @application.get("/health/live", tags=["health"])
    async def live() -> dict[str, str]:
        return {"status": "alive"}

    @application.get("/health/ready", tags=["health"])
    async def ready(request: Request) -> dict[str, str]:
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
    async def model_info(request: Request) -> ModelInfoResponse:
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
    async def reload_model(request: Request) -> ModelReloadResponse:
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
    async def predict(
        payload: PredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        model_store: ModelStore = request.app.state.model_store
        if not model_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained confirmation model is loaded",
            )

        try:
            features = request_to_features(payload)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(error),
            ) from error

        probabilities = _predict_probabilities(model_store, features)
        return PredictionResponse(
            confirmation_probability=round(probabilities[0], 6),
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
    async def predict_availability(
        payload: AvailabilityPredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        model_store: ModelStore = request.app.state.model_store
        if not model_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained confirmation model is loaded",
            )
        try:
            features = availability_request_to_features(payload)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(error),
            ) from error

        probabilities = _predict_probabilities(model_store, features)
        return PredictionResponse(
            confirmation_probability=round(probabilities[0], 6),
            model_version=model_store.model_version or "unknown",
            prediction_generated_at=datetime.now(timezone.utc),
        )

    @application.post(
        "/v1/predict/bulk",
        response_model=BulkPredictionResponse,
        tags=["prediction"],
        dependencies=[Depends(require_api_key)],
    )
    async def predict_bulk(
        payload: BulkPredictionRequest,
        request: Request,
    ) -> BulkPredictionResponse:
        model_store: ModelStore = request.app.state.model_store
        if not model_store.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No trained confirmation model is loaded",
            )

        try:
            feature_rows = [request_to_features(item) for item in payload.predictions]
            features = pd.concat(feature_rows, ignore_index=True)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(error),
            ) from error

        probabilities = _predict_probabilities(model_store, features)
        generated_at = datetime.now(timezone.utc)
        version = model_store.model_version or "unknown"
        results = [
            BulkPredictionItemResponse(
                index=index,
                confirmation_probability=round(probability, 6),
                model_version=version,
                prediction_generated_at=generated_at,
            )
            for index, probability in enumerate(probabilities)
        ]
        return BulkPredictionResponse(
            predictions=results,
            model_version=version,
            prediction_generated_at=generated_at,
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
