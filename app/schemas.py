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
    from_station: Annotated[str, Field(min_length=1, max_length=10)]
    to_station: Annotated[str, Field(min_length=1, max_length=10)]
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


class SearchPreviousContext(BaseModel):
    model_config = ConfigDict(extra="ignore")

    fromStation: str | None = None
    toStation: str | None = None
    journeyDate: str | None = None
    travelClasses: list[str] | None = None
    quota: str | None = None
    onlyAvailable: bool | None = None
    timeOfDay: str | None = None
    sortBy: str | None = None


class SearchParseRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt: Annotated[str, Field(min_length=1, max_length=1500)]
    previousContext: SearchPreviousContext | None = None
    nearbyRadiusKm: Annotated[float, Field(ge=5.0, le=200.0)] = 65.0
    nearbyLimit: Annotated[int, Field(ge=0, le=10)] = 5
    corridorHubLimit: Annotated[int, Field(ge=0, le=6)] = 3


class SearchNearbyStation(BaseModel):
    stationCode: str
    stationName: str
    stationNameHi: str | None = None
    state: str | None = None
    distanceKm: float
    isMajor: bool = False


class SearchCorridorHub(BaseModel):
    stationCode: str
    stationName: str
    stationNameHi: str | None = None
    state: str | None = None
    leg1Km: float
    leg2Km: float
    detourKm: float
    isMajor: bool = False


class SearchParsedPassenger(BaseModel):
    name: str
    age: int | None = None
    gender: str = ""
    berthPreference: str = ""


class SearchParseResponse(BaseModel):
    fromQuery: str
    fromStationCode: str | None = None
    fromStationName: str | None = None
    toQuery: str
    toStationCode: str | None = None
    toStationName: str | None = None
    journeyDate: str
    dateExplicit: bool = False
    dateMode: str = "EXACT"
    candidateDates: list[str] = Field(default_factory=list)
    returnDate: str | None = None
    gstDetails: dict[str, Any] | None = None
    travelClasses: list[str]
    quota: str
    onlyAvailable: bool
    timeOfDay: str
    sortBy: str
    maxFare: int | None = None
    departureAfterMinutes: int | None = None
    departureBeforeMinutes: int | None = None
    excludeTrainHints: list[str] = Field(default_factory=list)
    trainNumber: str | None = None
    fallbackTrainNumbers: list[str] = Field(default_factory=list)
    trainNameHint: str | None = None
    matchedTrainName: str | None = None
    matchedTrainNumbers: list[str] = Field(default_factory=list)
    seniorStoryHint: dict[str, Any] | None = None
    normalizedPrompt: str | None = None
    memoryApplied: list[str] = Field(default_factory=list)
    passengers: list[SearchParsedPassenger] = Field(default_factory=list)
    customerMobile: str | None = None
    customerEmail: str | None = None
    assistantSummary: str
    missingInfo: str | None = None
    wantsAlternatives: bool = False
    language: str = "en"
    confidence: float
    nearbyFromStations: list[SearchNearbyStation] = Field(default_factory=list)
    nearbyToStations: list[SearchNearbyStation] = Field(default_factory=list)
    corridorHubs: list[SearchCorridorHub] = Field(default_factory=list)
    modelVersion: str | None = None


class SearchCandidateTrain(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trainNumber: Annotated[str, Field(min_length=1, max_length=8)]
    trainName: str = ""
    fromStation: Annotated[str, Field(min_length=1, max_length=10)]
    toStation: Annotated[str, Field(min_length=1, max_length=10)]
    travelClass: Annotated[str, Field(min_length=1, max_length=12)]
    quota: str | None = None
    status: str | None = None
    departureTime: str | None = None
    arrivalTime: str | None = None
    duration: str | None = None
    fare: float | str | None = None
    distanceKm: float | None = None
    nearbySide: str | None = None
    hubStationName: str | None = None
    journeyDate: str | None = None
    dayOffset: int = 0


class SearchSplitPairCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    splitType: str = "SAME_TRAIN_SPLIT"
    hubStation: Annotated[str, Field(min_length=1, max_length=10)]
    hubStationName: str = ""
    transferWaitMinutes: int | None = None
    leg1: SearchCandidateTrain
    leg2: SearchCandidateTrain


class SearchRecommendRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    fromStation: Annotated[str, Field(min_length=1, max_length=10)]
    toStation: Annotated[str, Field(min_length=1, max_length=10)]
    journeyDate: date
    quota: str = "GN"
    passengerCount: Annotated[int, Field(ge=1, le=12)] = 1
    language: str = "hinglish"
    directCandidates: list[SearchCandidateTrain] = Field(default_factory=list)
    nearbyCandidates: list[SearchCandidateTrain] = Field(default_factory=list)
    connectingLeg1Candidates: list[SearchCandidateTrain] = Field(default_factory=list)
    connectingLeg2Candidates: list[SearchCandidateTrain] = Field(default_factory=list)
    splitCandidates: list[SearchSplitPairCandidate] = Field(default_factory=list)
    onlyConfirmedConnecting: bool = True
    minTransferMinutes: Annotated[int, Field(ge=15, le=240)] = 45
    maxTransferMinutes: Annotated[int, Field(ge=60, le=720)] = 360
    maxRecommendations: Annotated[int, Field(ge=1, le=10)] = 5


class SearchRecommendResponse(BaseModel):
    bestDirect: dict[str, Any] | None = None
    directScores: list[dict[str, Any]] = Field(default_factory=list)
    nearbyOptions: list[dict[str, Any]] = Field(default_factory=list)
    connectingOptions: list[dict[str, Any]] = Field(default_factory=list)
    splitOptions: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    advice: str | None = None


class SearchModelInfoResponse(BaseModel):
    ready: bool
    model_version: str | None = None
    trained_at: str | None = None
    station_count: int | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class ChatTurnItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = "user"
    text: str = ""
    intent: str | None = None
    recommendedTrainNumber: str | None = None
    recommendedClass: str | None = None
    stateUpdates: dict[str, Any] | None = None
    memoryUpdates: dict[str, Any] | None = None
    resolvedPrompt: str | None = None


class ChatConverseRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt: Annotated[str, Field(min_length=1, max_length=1500)]
    userName: str | None = None
    hasPreviousResults: bool = False
    previousRouteLabel: str | None = None
    recentTurns: list[ChatTurnItem] = Field(default_factory=list)
    searchContext: dict[str, Any] | None = None
    activeBookingContext: dict[str, Any] | None = None
    userContext: dict[str, Any] | None = None


class ChatSuggestedChoice(BaseModel):
    category: str
    title: str
    subtitle: str
    prompt: str


class ChatConverseResponse(BaseModel):
    handled: bool
    intent: str
    confidence: float
    language: str = "hinglish"
    reply: str = ""
    quickSuggestions: list[str] = Field(default_factory=list)
    suggestedChoices: list[ChatSuggestedChoice] = Field(default_factory=list)
    bookingAction: dict[str, Any] | None = None
    bookingFormAction: dict[str, Any] | None = None
    trainLookup: dict[str, Any] | None = None
    resultQaType: str | None = None
    responseSource: str = "conversation_model"
    recommendedTrainNumber: str | None = None
    recommendedClass: str | None = None
    stateUpdates: dict[str, Any] | None = None
    memoryUpdates: dict[str, Any] | None = None
    resolvedPrompt: str | None = None


class ChatDispatchRequest(ChatConverseRequest):
    previousContext: SearchPreviousContext | None = None
    nearbyRadiusKm: Annotated[float, Field(ge=5.0, le=200.0)] = 65.0
    nearbyLimit: Annotated[int, Field(ge=0, le=10)] = 5
    corridorHubLimit: Annotated[int, Field(ge=0, le=6)] = 3


class ChatDispatchResponse(ChatConverseResponse):
    parsedSearch: dict[str, Any] | None = None


class ChatModelInfoResponse(BaseModel):
    ready: bool
    model_version: str | None = None
    trained_at: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class GroupExtractTextRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rawText: str | None = None
    gridRows: list[list[Any]] | None = None
    fileName: str | None = None


class GroupFileItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    fileName: str
    mimeType: str = ""
    dataBase64: str


class GroupExtractFilesRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    files: list[GroupFileItem] = Field(default_factory=list, max_length=6)


class GroupBulkCommandRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    command: Annotated[str, Field(min_length=1, max_length=600)]
    passengers: list[dict[str, Any]] = Field(default_factory=list)


class PassportExtractRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    files: list[GroupFileItem] = Field(default_factory=list, min_length=1, max_length=2)

