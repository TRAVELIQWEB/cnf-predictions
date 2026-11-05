from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache

import holidays


FESTIVAL_TAGS = (
    "NONE",
    "DIWALI",
    "CHHATH",
    "HOLI",
    "DUSSEHRA_DURGA_PUJA",
    "EID",
    "RAKSHA_BANDHAN",
    "GANESH_CHATURTHI",
    "SANKRANTI_PONGAL",
    "CHRISTMAS_NEW_YEAR",
    "KUMBH",
    "PUBLIC_HOLIDAY",
)

# Verified Panchang dates (2023-2035) for railway-critical festivals not always in central gazette
_RAKSHA_BANDHAN_DATES: dict[int, date] = {
    2023: date(2023, 8, 30),
    2024: date(2024, 8, 19),
    2025: date(2025, 8, 9),
    2026: date(2026, 8, 28),
    2027: date(2027, 8, 17),
    2028: date(2028, 8, 5),
    2029: date(2029, 8, 23),
    2030: date(2030, 8, 13),
    2031: date(2031, 8, 2),
    2032: date(2032, 8, 20),
    2033: date(2033, 8, 10),
    2034: date(2034, 8, 29),
    2035: date(2035, 8, 18),
}

_GANESH_CHATURTHI_DATES: dict[int, date] = {
    2023: date(2023, 9, 19),
    2024: date(2024, 9, 7),
    2025: date(2025, 8, 27),
    2026: date(2026, 9, 14),
    2027: date(2027, 9, 4),
    2028: date(2028, 8, 23),
    2029: date(2029, 9, 11),
    2030: date(2030, 9, 1),
    2031: date(2031, 9, 20),
    2032: date(2032, 9, 8),
    2033: date(2033, 8, 27),
    2034: date(2034, 9, 15),
    2035: date(2035, 9, 5),
}

# Fallback Diwali dates in case a year outside holidays library range is queried
_FALLBACK_DIWALI_DATES: dict[int, date] = {
    2023: date(2023, 11, 12),
    2024: date(2024, 10, 31),
    2025: date(2025, 10, 20),
    2026: date(2026, 11, 8),
    2027: date(2027, 10, 29),
    2028: date(2028, 10, 17),
    2029: date(2029, 11, 5),
    2030: date(2030, 10, 26),
    2031: date(2031, 11, 14),
    2032: date(2032, 11, 2),
    2033: date(2033, 10, 22),
    2034: date(2034, 11, 10),
    2035: date(2035, 10, 30),
}

_MAHA_KUMBH_START = date(2025, 1, 12)
_MAHA_KUMBH_END = date(2025, 2, 27)


@dataclass(frozen=True)
class AnchorEvent:
    anchor_date: date
    tag: str
    peak_tier: int
    pre_window_days: int
    post_window_days: int


@dataclass(frozen=True)
class FestivalFeatures:
    festival_tag: str
    festival_rush_tier: int
    festival_offset_days: int
    is_long_weekend: int
    is_vacation_peak: int


@lru_cache(maxsize=64)
def _india_holidays_for_year(year: int) -> dict[date, str]:
    # Combine central gazetted holidays covering movable Hindu/Islamic/Christian/National dates
    cal = holidays.country_holidays("IN", years=[year - 1, year, year + 1])
    return {dt: str(name) for dt, name in cal.items()}


@lru_cache(maxsize=64)
def _anchor_events_for_year(year: int) -> tuple[AnchorEvent, ...]:
    cal = _india_holidays_for_year(year)
    events: list[AnchorEvent] = []
    diwali_seen_years: set[int] = set()

    for dt, name in sorted(cal.items()):
        lower = name.lower()
        if "diwali" in lower or "deepavali" in lower:
            diwali_seen_years.add(dt.year)
            # Diwali outbound (-6d) through Bhai Dooj (+3d)
            events.append(AnchorEvent(dt, "DIWALI", 3, pre_window_days=6, post_window_days=3))
            # Chhath Puja Sandhya Arghya is astronomically Diwali + 6 days
            chhath_date = dt + timedelta(days=6)
            events.append(
                AnchorEvent(chhath_date, "CHHATH", 3, pre_window_days=4, post_window_days=5)
            )
        elif "holi" in lower:
            events.append(AnchorEvent(dt, "HOLI", 3, pre_window_days=5, post_window_days=4))
        elif "dussehra" in lower or "vijaya dashami" in lower:
            # Covers Maha Saptami/Ashtami (-4d) through post-Dussehra return (+3d)
            events.append(
                AnchorEvent(dt, "DUSSEHRA_DURGA_PUJA", 2, pre_window_days=5, post_window_days=3)
            )
        elif "fitr" in lower or "zuha" in lower or "bakrid" in lower:
            events.append(AnchorEvent(dt, "EID", 2, pre_window_days=4, post_window_days=3))

    for check_year in (year - 1, year, year + 1):
        if check_year not in diwali_seen_years and check_year in _FALLBACK_DIWALI_DATES:
            d_dt = _FALLBACK_DIWALI_DATES[check_year]
            events.append(AnchorEvent(d_dt, "DIWALI", 3, pre_window_days=6, post_window_days=3))
            events.append(
                AnchorEvent(
                    d_dt + timedelta(days=6), "CHHATH", 3, pre_window_days=4, post_window_days=5
                )
            )
        if check_year in _RAKSHA_BANDHAN_DATES:
            events.append(
                AnchorEvent(
                    _RAKSHA_BANDHAN_DATES[check_year],
                    "RAKSHA_BANDHAN",
                    2,
                    pre_window_days=3,
                    post_window_days=2,
                )
            )
        if check_year in _GANESH_CHATURTHI_DATES:
            events.append(
                AnchorEvent(
                    _GANESH_CHATURTHI_DATES[check_year],
                    "GANESH_CHATURTHI",
                    2,
                    pre_window_days=3,
                    post_window_days=3,
                )
            )
        # Makar Sankranti / Pongal / Lohri corridor (Jan 14-15)
        events.append(
            AnchorEvent(
                date(check_year, 1, 14),
                "SANKRANTI_PONGAL",
                2,
                pre_window_days=3,
                post_window_days=3,
            )
        )
        # Christmas -> New Year corridor anchored at Dec 25 and Jan 1
        events.append(
            AnchorEvent(
                date(check_year, 12, 25),
                "CHRISTMAS_NEW_YEAR",
                2,
                pre_window_days=3,
                post_window_days=3,
            )
        )
        events.append(
            AnchorEvent(
                date(check_year, 1, 1),
                "CHRISTMAS_NEW_YEAR",
                2,
                pre_window_days=3,
                post_window_days=3,
            )
        )

    return tuple(events)


def _is_long_weekend_window(journey_date: date, cal: dict[date, str]) -> bool:
    # Check if a gazetted holiday within +-2 days creates a 3-to-4-day extended weekend
    for delta in range(-2, 3):
        candidate = journey_date + timedelta(days=delta)
        if candidate in cal:
            wd = candidate.weekday()  # Mon=0 .. Sun=6
            if wd in {0, 3, 4} or (wd == 1 and abs(delta) <= 1):
                return True
    return False


def _is_school_vacation_peak(journey_date: date) -> bool:
    month_day = (journey_date.month, journey_date.day)
    # Peak Indian summer school break (May 1 - Jun 18) and winter break (Dec 20 - Jan 4)
    if (5, 1) <= month_day <= (6, 18):
        return True
    if month_day >= (12, 20) or month_day <= (1, 4):
        return True
    return False


@lru_cache(maxsize=8192)
def get_festival_features(journey_date: date) -> FestivalFeatures:
    cal = _india_holidays_for_year(journey_date.year)
    anchors = _anchor_events_for_year(journey_date.year)

    best_tier = 0
    best_abs_offset = 99
    best_signed_offset = 30
    best_tag = "NONE"

    for event in anchors:
        signed_offset = (journey_date - event.anchor_date).days
        if -event.pre_window_days <= signed_offset <= event.post_window_days:
            abs_offset = abs(signed_offset)
            # Peak congestion occurs in the immediate 1-4 days pre/post; outer edge steps down by 1 tier
            edge_distance = (
                abs(signed_offset) / max(1, event.pre_window_days)
                if signed_offset < 0
                else abs(signed_offset) / max(1, event.post_window_days)
            )
            effective_tier = (
                event.peak_tier if edge_distance <= 0.75 else max(1, event.peak_tier - 1)
            )
            if (effective_tier, -abs_offset, event.peak_tier) > (
                best_tier,
                -best_abs_offset,
                0,
            ):
                best_tier = effective_tier
                best_abs_offset = abs_offset
                best_signed_offset = signed_offset
                best_tag = event.tag

    # Maha Kumbh Mela 2025 corridor
    if best_tier < 2 and _MAHA_KUMBH_START <= journey_date <= _MAHA_KUMBH_END:
        best_tier = 2
        best_tag = "KUMBH"
        best_signed_offset = 0

    long_weekend = 1 if _is_long_weekend_window(journey_date, cal) else 0
    vacation_peak = 1 if _is_school_vacation_peak(journey_date) else 0

    if best_tier == 0 and (journey_date in cal or long_weekend == 1):
        best_tier = 1
        best_tag = "PUBLIC_HOLIDAY"
        best_signed_offset = 0

    return FestivalFeatures(
        festival_tag=best_tag,
        festival_rush_tier=best_tier,
        festival_offset_days=int(max(-15, min(15, best_signed_offset)))
        if best_tag != "NONE"
        else 30,
        is_long_weekend=long_weekend,
        is_vacation_peak=vacation_peak,
    )

