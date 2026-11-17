import re
from datetime import date, datetime
from typing import TYPE_CHECKING, Protocol
from zoneinfo import ZoneInfo

import pandas as pd

from app.holidays import get_festival_features

if TYPE_CHECKING:
    from app.schemas import AvailabilityPredictionRequest, PredictionRequest


class FeatureRequest(Protocol):
    train_no: str
    from_station: str
    to_station: str
    travel_class: str
    quota: str
    journey_date: date
    observed_at: datetime
    passenger_count: int


LEGACY_FEATURE_COLUMNS = (
    "train_no",
    "from_station",
    "to_station",
    "travel_class",
    "quota",
    "status_type",
    "status_number",
    "passenger_count",
    "days_to_departure",
    "departure_weekday",
    "departure_month",
)

FESTIVAL_FEATURE_COLUMNS = (
    "festival_tag",
    "festival_rush_tier",
    "festival_offset_days",
    "is_long_weekend",
    "is_vacation_peak",
)

FEATURE_COLUMNS = (
    *LEGACY_FEATURE_COLUMNS,
    *FESTIVAL_FEATURE_COLUMNS,
)

CATEGORICAL_FEATURES = (
    "train_no",
    "from_station",
    "to_station",
    "travel_class",
    "quota",
    "status_type",
    "festival_tag",
)

NUMERIC_FEATURES = (
    "status_number",
    "passenger_count",
    "days_to_departure",
    "departure_weekday",
    "departure_month",
    "festival_rush_tier",
    "festival_offset_days",
    "is_long_weekend",
    "is_vacation_peak",
)

QUOTA_ALIASES: dict[str, str] = {
    "GENERAL": "GN",
    "GEN": "GN",
    "TATKAL": "TQ",
    "PREMIUM_TATKAL": "PT",
    "PREMIUM-TATKAL": "PT",
    "PREMIUMTATKAL": "PT",
    "LADIES": "LD",
    "POOLED": "PQ",
    "POOLED_QUOTA": "PQ",
    "POOLED-QUOTA": "PQ",
    "LOWER_BERTH": "SS",
    "LOWER-BERTH": "SS",
    "SRCTZN": "SS",
    "SENIOR_CITIZEN": "SS",
    "DEFENCE": "DF",
    "DIVYANG": "HP",
    "PH": "HP",
}

_STATUS_PATTERN = re.compile(
    r"^(GNWL|RLWL|PQWL|TQWL|RSWL|RQWL|CKWL|RAC|WL|CNF|CONFIRMED|AVAILABLE|CURR_AVBL|AVL"
    r"|REGRET|NOT[ _-]?AVAILABLE|NO[ _-]?MORE[ _-]?BOOKING)"
    r"(?:\s*[/ -]\s*|\s*)(\d+)?(?:\s*/\s*[A-Z0-9 _-]+)*$",
    re.IGNORECASE,
)
_REGRET_ALIASES = {
    "REGRET",
    "NOT AVAILABLE",
    "NOT_AVAILABLE",
    "NOT-AVAILABLE",
    "NOTAVAILABLE",
    "NO MORE BOOKING",
    "NO_MORE_BOOKING",
    "NO-MORE-BOOKING",
    "NOMOREBOOKING",
}
_RUNNING_STATUS_TAIL_PATTERN = re.compile(
    r"/\s*(?:GNWL|RLWL|PQWL|TQWL|RSWL|RQWL|CKWL|RAC|WL)\s*[/ -]?\s*(\d+)\s*$",
    re.IGNORECASE,
)


def normalize_quota(value: str) -> str:
    cleaned = value.strip().upper()
    return QUOTA_ALIASES.get(cleaned, cleaned)


def canonicalize_status_type(status_type: str, quota: str) -> str:
    normalized_status = status_type.strip().upper()
    if normalized_status == "CONFIRMED":
        return "CNF"
    if normalized_status in {"CURR_AVBL", "AVL"}:
        return "AVAILABLE"
    if normalized_status in _REGRET_ALIASES:
        return "REGRET"
    if normalized_status == "WL":
        normalized_quota = normalize_quota(quota)
        if normalized_quota in {"TQ", "PT"}:
            return "TQWL"
        if normalized_quota == "PQ":
            return "PQWL"
        if normalized_quota == "GN":
            return "GNWL"
    return normalized_status


def parse_current_status(value: str) -> tuple[str, int]:
    cleaned = value.strip()
    match = _STATUS_PATTERN.fullmatch(cleaned)
    if not match:
        raise ValueError(
            "current_status must look like 'GNWL 12', 'RAC 3', 'CNF', 'AVAILABLE 5', or 'REGRET'"
        )

    status_type = match.group(1).upper()
    if status_type == "CONFIRMED":
        status_type = "CNF"
    elif status_type in {"CURR_AVBL", "AVL"}:
        status_type = "AVAILABLE"
    elif status_type in _REGRET_ALIASES:
        return "REGRET", 0

    if status_type == "CNF":
        return "CNF", 0

    status_number = int(match.group(2) or 0)
    if status_type != "AVAILABLE":
        tail_match = _RUNNING_STATUS_TAIL_PATTERN.search(cleaned)
        if tail_match:
            status_number = int(tail_match.group(1))
    return status_type, status_number


def enrich_with_festival_columns(
    features: pd.DataFrame,
    journey_dates: pd.Series,
) -> pd.DataFrame:
    out = features.copy()
    unique_dates = set(journey_dates.tolist())
    lookup = {dt: get_festival_features(dt) for dt in unique_dates}
    mapped = [lookup[dt] for dt in journey_dates]
    out["festival_tag"] = [item.festival_tag for item in mapped]
    out["festival_rush_tier"] = [item.festival_rush_tier for item in mapped]
    out["festival_offset_days"] = [item.festival_offset_days for item in mapped]
    out["is_long_weekend"] = [item.is_long_weekend for item in mapped]
    out["is_vacation_peak"] = [item.is_vacation_peak for item in mapped]
    return out[list(FEATURE_COLUMNS)]


def make_feature_row(
    *,
    train_no: str,
    from_station: str,
    to_station: str,
    travel_class: str,
    quota: str,
    current_status: str,
    journey_date: date,
    observed_at: datetime,
    passenger_count: int,
) -> dict[str, object]:
    raw_status_type, status_number = parse_current_status(current_status)
    normalized_quota = normalize_quota(quota)
    status_type = canonicalize_status_type(raw_status_type, normalized_quota)
    local_observation_date = observed_at.astimezone(ZoneInfo("Asia/Kolkata")).date()
    days_to_departure = (journey_date - local_observation_date).days
    if days_to_departure < 0:
        raise ValueError("journey_date must not be before observed_at in Indian Standard Time")

    fest = get_festival_features(journey_date)
    return {
        "train_no": train_no.strip().upper(),
        "from_station": from_station.strip().upper(),
        "to_station": to_station.strip().upper(),
        "travel_class": travel_class.strip().upper(),
        "quota": normalized_quota,
        "status_type": status_type,
        "status_number": status_number,
        "passenger_count": passenger_count,
        "days_to_departure": days_to_departure,
        "departure_weekday": journey_date.weekday(),
        "departure_month": journey_date.month,
        "festival_tag": fest.festival_tag,
        "festival_rush_tier": fest.festival_rush_tier,
        "festival_offset_days": fest.festival_offset_days,
        "is_long_weekend": fest.is_long_weekend,
        "is_vacation_peak": fest.is_vacation_peak,
    }


def request_to_features(request: "PredictionRequest") -> pd.DataFrame:
    return _request_to_features(request, request.current_status)


def requests_to_features(requests: list["PredictionRequest"]) -> pd.DataFrame:
    rows = [
        make_feature_row(
            train_no=req.train_no,
            from_station=req.from_station,
            to_station=req.to_station,
            travel_class=req.travel_class,
            quota=req.quota,
            current_status=req.current_status,
            journey_date=req.journey_date,
            observed_at=req.observed_at,
            passenger_count=req.passenger_count,
        )
        for req in requests
    ]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def availability_request_to_features(
    request: "AvailabilityPredictionRequest",
) -> pd.DataFrame:
    return _request_to_features(request, request.availability_status)


def _request_to_features(
    request: FeatureRequest,
    current_status: str,
) -> pd.DataFrame:
    row = make_feature_row(
        train_no=request.train_no,
        from_station=request.from_station,
        to_station=request.to_station,
        travel_class=request.travel_class,
        quota=request.quota,
        current_status=current_status,
        journey_date=request.journey_date,
        observed_at=request.observed_at,
        passenger_count=request.passenger_count,
    )
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)
