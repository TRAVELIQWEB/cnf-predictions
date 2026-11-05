"""API service-level converter for confirmation probability display fields.

Keeps ML feature extraction (`app/features.py`) and model inference
(`app/predictor.py`) completely untouched while mapping raw model probabilities
and upstream status strings into user-facing API response fields.
"""

from __future__ import annotations

import re
from typing import Literal

from app.features import parse_current_status


ConfirmationBand = Literal["VERY_HIGH", "HIGH", "MEDIUM", "LOW"]

_CLOSED_BOOKING_PATTERN = re.compile(
    r"^\s*(?:REGRET|NOT[ _-]?AVAILABLE|NO[ _-]?MORE[ _-]?BOOKING)(?:\s*/\s*[A-Z0-9 _-]+)*\s*$",
    re.IGNORECASE,
)


def is_closed_booking_status(raw_status: str | None) -> bool:
    """Return True when upstream status indicates booking is closed (e.g. REGRET)."""
    if not raw_status:
        return False
    return bool(_CLOSED_BOOKING_PATTERN.fullmatch(raw_status))


def probability_to_band(probability: float) -> ConfirmationBand:
    if probability >= 0.85:
        return "VERY_HIGH"
    if probability >= 0.65:
        return "HIGH"
    if probability >= 0.35:
        return "MEDIUM"
    return "LOW"


def convert_prediction_fields(
    probability: float,
    *,
    raw_status: str | None = None,
    passenger_count: int = 1,
) -> dict[str, float | int | str]:
    """Convert raw model probability + status into API response fields.

    Returns a dictionary containing:
    - ``confirmation_probability`` (float in ``[0, 1]``)
    - ``prediction_percentage`` (int in ``[0, 100]``)
    - ``prediction`` (upstream-compatible display string)
    - ``confirmation_band`` (``VERY_HIGH`` | ``HIGH`` | ``MEDIUM`` | ``LOW``)
    """
    if is_closed_booking_status(raw_status):
        return {
            "confirmation_probability": 0.0,
            "prediction_percentage": 0,
            "prediction": "No More Booking",
            "confirmation_band": "LOW",
        }

    prob = round(max(0.0, min(1.0, float(probability))), 6)
    band = probability_to_band(prob)

    if raw_status:
        status_type, status_number = parse_current_status(raw_status)
        if (
            status_type == "AVAILABLE"
            and (status_number == 0 or status_number >= passenger_count)
            and prob >= 0.99
        ):
            return {
                "confirmation_probability": prob,
                "prediction_percentage": 100,
                "prediction": "Available",
                "confirmation_band": band,
            }
        if status_type == "CNF" and prob >= 0.99:
            return {
                "confirmation_probability": prob,
                "prediction_percentage": 100,
                "prediction": "Confirmed",
                "confirmation_band": band,
            }

    pct = max(0, min(100, int(round(prob * 100))))
    display = f"{pct}% Chance" if pct >= 30 else "Low Chance"
    return {
        "confirmation_probability": prob,
        "prediction_percentage": pct,
        "prediction": display,
        "confirmation_band": band,
    }

