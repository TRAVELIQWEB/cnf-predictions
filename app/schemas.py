from datetime import date, datetime, timezone
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.converter import (
    ConfirmationBand,
    convert_prediction_fields,
    is_closed_booking_status,
    probability_to_band,
)
from app.features import parse_current_status


class PredictionContext(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    train_no: Annotated[str, Field(min_length=1, max_length=6, pattern=r"^\d+$")]
    from_station: Annotated[str, Field(min_length=2, max_length=10)]
    to_station: Annotated[str, Field(min_length=2, max_length=10)]
    travel_class: Annotated[str, Field(min_length=1, max_length=12)]
    quota: Annotated[str, Field(min_length=1, max_length=16)]
    journey_date: date
    observed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    passenger_count: Annotated[int, Field(ge=1, le=12)] = 1

    @field_validator("from_station", "to_station", "travel_class", "quota")
    @classmethod
    def normalize_code(cls, value: str) -> str:
        if not value.replace("-", "").replace("_", "").isalnum():
            raise ValueError("must contain only letters, digits, hyphens, or underscores")
        return value.upper()

    @field_validator("observed_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("observed_at must include a timezone offset")
        return value


class PredictionRequest(PredictionContext):
    current_status: Annotated[str, Field(min_length=2, max_length=32)]

    @field_validator("current_status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        if not is_closed_booking_status(value):
            parse_current_status(value)
        return value.upper()


class AvailabilityPredictionRequest(PredictionContext):
    availability_status: Annotated[str, Field(min_length=2, max_length=32)]

    @field_validator("availability_status")
    @classmethod
    def validate_availability_status(cls, value: str) -> str:
        if not is_closed_booking_status(value):
            parse_current_status(value)
        return value.upper()


class BulkPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predictions: Annotated[list[PredictionRequest], Field(min_length=1, max_length=100)]


class PredictionResponse(BaseModel):
    confirmation_probability: Annotated[float, Field(ge=0, le=1)]
    prediction_percentage: Annotated[int, Field(ge=0, le=100)] = 0
    prediction: str = ""
    confirmation_band: ConfirmationBand = "LOW"
    prediction_scope: str = "all passengers fully confirmed by chart preparation"
    model_version: str
    prediction_generated_at: datetime
    disclaimer: str = "Estimate only; this is not an official railway status or guarantee."

    @model_validator(mode="after")
    def populate_derived_fields(self) -> "PredictionResponse":
        self.confirmation_band = probability_to_band(self.confirmation_probability)
        if not self.prediction:
            converted = convert_prediction_fields(self.confirmation_probability)
            self.prediction = str(converted["prediction"])
            self.prediction_percentage = int(converted["prediction_percentage"])
        return self


class BulkPredictionItemResponse(PredictionResponse):
    index: int


class BulkPredictionResponse(BaseModel):
    predictions: list[BulkPredictionItemResponse]
    model_version: str
    prediction_generated_at: datetime
    disclaimer: str = "Estimates only; these are not official railway statuses or guarantees."


class ModelInfoResponse(BaseModel):
    ready: bool
    model_version: str | None = None
    trained_at: str | None = None
    positive_class: str | None = None
    queue_position_learned: bool | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class ModelReloadResponse(BaseModel):
    reloaded: bool
    ready: bool
    model_version: str | None = None
