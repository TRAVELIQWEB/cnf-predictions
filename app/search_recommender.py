from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from app.converter import convert_prediction_fields, is_closed_booking_status
from app.features import FEATURE_COLUMNS, make_feature_row
from app.model_store import ModelStore


def _parse_hhmm_minutes(time_str: str | None) -> int | None:
    if not time_str:
        return None
    parts = str(time_str).strip().split(":")
    if len(parts) < 2:
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
    except ValueError:
        return None
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return hh * 60 + mm


def _parse_duration_minutes(duration_str: str | None) -> int | None:
    if not duration_str:
        return None
    parts = str(duration_str).strip().split(":")
    if len(parts) < 2:
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
    except ValueError:
        return None
    return max(0, hh * 60 + mm)


def _format_minutes_hm(total_minutes: int) -> str:
    hh = total_minutes // 60
    mm = total_minutes % 60
    if hh > 0 and mm > 0:
        return f"{hh}h {mm}m"
    if hh > 0:
        return f"{hh}h"
    return f"{mm}m"


def _status_category(raw_status: str | None) -> str:
    s = (raw_status or "").strip().upper()
    if not s:
        return "NO_DATA"
    active = s.split("/")[-1].strip() if "/" in s else s
    if (
        is_closed_booking_status(active)
        or "DEPARTED" in active
        or "CANCELLED" in active
        or "CHART PREPARED" in active
    ):
        return "REGRET"
    if (
        "AVAILABLE" in active
        or "CURR_AVBL" in active
        or "AVL" in active
        or active == "CNF"
        or active == "CONFIRMED"
    ):
        return "AVAILABLE"
    if "RAC" in active:
        return "RAC"
    if "WL" in active:
        return "WL"
    return "NO_DATA"


def _score_train_candidates(
    candidates: list[dict[str, Any]],
    *,
    journey_date: date,
    quota: str,
    passenger_count: int,
    model_store: ModelStore | None,
) -> list[dict[str, Any]]:
    """Attach confirmationProbability, confirmationPercentage, predictionLabel, and statusCategory."""
    now_utc = datetime.now(timezone.utc)
    feature_rows: list[dict[str, object]] = []
    feature_indices: list[int] = []
    scored: list[dict[str, Any]] = []

    for idx, item in enumerate(candidates):
        raw_status = str(item.get("status") or "").strip()
        cat = _status_category(raw_status)
        entry = {
            **item,
            "statusCategory": cat,
            "confirmationProbability": 0.0,
            "confirmationPercentage": 0,
            "predictionLabel": None,
        }
        if cat == "AVAILABLE":
            entry["confirmationProbability"] = 0.999
            entry["confirmationPercentage"] = 100
            entry["predictionLabel"] = "Available"
        elif cat in {"RAC", "WL"} and model_store is not None and model_store.ready:
            try:
                row = make_feature_row(
                    train_no=str(item["trainNumber"]),
                    from_station=str(item["fromStation"]),
                    to_station=str(item["toStation"]),
                    travel_class=str(item["travelClass"]),
                    quota=str(item.get("quota") or quota or "GN"),
                    current_status=raw_status,
                    journey_date=journey_date,
                    observed_at=now_utc,
                    passenger_count=passenger_count,
                )
                feature_rows.append(row)
                feature_indices.append(idx)
            except ValueError:
                p = 0.55 if cat == "RAC" else 0.25
                entry["confirmationProbability"] = p
                entry["confirmationPercentage"] = int(round(p * 100))
                entry["predictionLabel"] = f"{int(round(p * 100))}% Chance" if p >= 0.30 else "Low Chance"
        elif cat == "RAC":
            entry["confirmationProbability"] = 0.78
            entry["confirmationPercentage"] = 78
            entry["predictionLabel"] = "78% Chance"
        elif cat == "WL":
            entry["confirmationProbability"] = 0.30
            entry["confirmationPercentage"] = 30
            entry["predictionLabel"] = "30% Chance"
        elif cat == "NO_DATA":
            entry["confirmationProbability"] = 0.0
            entry["confirmationPercentage"] = 0
            entry["predictionLabel"] = None
        scored.append(entry)

    if feature_rows and model_store is not None and model_store.ready:
        df = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
        probs = model_store.predict_probabilities(df)
        for idx, prob in zip(feature_indices, probs):
            p = round(max(0.0, min(1.0, float(prob))), 4)
            conv = convert_prediction_fields(
                p,
                raw_status=str(scored[idx].get("status") or ""),
                passenger_count=passenger_count,
            )
            scored[idx]["confirmationProbability"] = p
            scored[idx]["confirmationPercentage"] = int(conv["prediction_percentage"])
            scored[idx]["predictionLabel"] = str(conv["prediction"])

    return scored


def build_smart_recommendations(
    *,
    from_station: str,
    to_station: str,
    journey_date: date,
    quota: str,
    passenger_count: int,
    language: str,
    direct_candidates: list[dict[str, Any]],
    nearby_candidates: list[dict[str, Any]],
    connecting_leg1_candidates: list[dict[str, Any]],
    connecting_leg2_candidates: list[dict[str, Any]],
    model_store: ModelStore | None,
    min_transfer_minutes: int = 45,
    max_transfer_minutes: int = 360,
    max_recommendations: int = 6,
) -> dict[str, Any]:
    """Score direct, nearby-station, and 1-stop connecting train options (including schedule-verified
    NO_DATA options so users can 1-click Check Live Seat even when cache is cold)."""
    direct_scored = _score_train_candidates(
        direct_candidates,
        journey_date=journey_date,
        quota=quota,
        passenger_count=passenger_count,
        model_store=model_store,
    )
    nearby_scored = _score_train_candidates(
        nearby_candidates,
        journey_date=journey_date,
        quota=quota,
        passenger_count=passenger_count,
        model_store=model_store,
    )
    leg1_scored = _score_train_candidates(
        connecting_leg1_candidates,
        journey_date=journey_date,
        quota=quota,
        passenger_count=passenger_count,
        model_store=model_store,
    )
    leg2_scored = _score_train_candidates(
        connecting_leg2_candidates,
        journey_date=journey_date,
        quota=quota,
        passenger_count=passenger_count,
        model_store=model_store,
    )

    # Compact per-(train, class) confirmation score list for direct trains
    direct_scores: list[dict[str, Any]] = [
        {
            "trainNumber": str(d["trainNumber"]),
            "fromStation": str(d["fromStation"]),
            "toStation": str(d["toStation"]),
            "travelClass": str(d["travelClass"]),
            "statusCategory": d["statusCategory"],
            "confirmationProbability": d["confirmationProbability"],
            "confirmationPercentage": d["confirmationPercentage"],
            "predictionLabel": d["predictionLabel"],
        }
        for d in direct_scored
        if d["statusCategory"] in {"AVAILABLE", "RAC", "WL"}
    ]

    best_direct = max(
        (d for d in direct_scored if d["statusCategory"] != "NO_DATA"),
        key=lambda x: (
            1 if x["statusCategory"] == "AVAILABLE" else 0,
            x["confirmationProbability"],
        ),
        default=None,
    )
    best_direct_prob = best_direct["confirmationProbability"] if best_direct else 0.0

    # 1. Rank Nearby Station Options (Tier 1: live/cached AVAILABLE/RAC/WL; Tier 2: schedule-verified NO_DATA)
    nearby_verified: list[dict[str, Any]] = []
    nearby_unchecked: list[dict[str, Any]] = []
    seen_nearby: set[tuple[str, str, str, str]] = set()
    for item in nearby_scored:
        cat = item["statusCategory"]
        if cat == "REGRET":
            continue
        key = (
            str(item["trainNumber"]),
            str(item["fromStation"]),
            str(item["toStation"]),
            str(item["travelClass"]),
        )
        if key in seen_nearby:
            continue
        seen_nearby.add(key)

        prob = float(item["confirmationProbability"])
        dist_km = float(item.get("distanceKm") or 0.0)
        dur_mins = _parse_duration_minutes(item.get("duration")) or 999

        record = {
            "type": "NEARBY_STATION",
            "confirmationProbability": prob,
            "confirmationPercentage": int(item["confirmationPercentage"]),
            "predictionLabel": item["predictionLabel"],
            "statusCategory": cat,
            "needsLiveCheck": cat == "NO_DATA",
            "distanceKm": round(dist_km, 1),
            "nearbySide": item.get("nearbySide") or "FROM",
            "trainNumber": str(item["trainNumber"]),
            "trainName": str(item.get("trainName") or ""),
            "fromStation": str(item["fromStation"]),
            "toStation": str(item["toStation"]),
            "travelClass": str(item["travelClass"]),
            "status": item.get("status"),
            "departureTime": item.get("departureTime"),
            "arrivalTime": item.get("arrivalTime"),
            "duration": item.get("duration"),
            "fare": item.get("fare"),
        }

        if cat == "NO_DATA":
            # Rank schedule-verified nearby trains by proximity + faster duration
            record["score"] = round(42.0 - 0.35 * dist_km - 0.015 * min(dur_mins, 1800), 2)
            nearby_unchecked.append(record)
        else:
            if cat == "AVAILABLE":
                score = 100.0 - 0.25 * dist_km
            elif prob >= max(0.35, best_direct_prob + 0.05):
                score = prob * 85.0 - 0.25 * dist_km
            else:
                # Keep lower-chance verified options behind better ones rather than dropping completely
                score = prob * 50.0 - 0.30 * dist_km
            record["score"] = round(score, 2)
            nearby_verified.append(record)

    nearby_verified.sort(key=lambda r: r["score"], reverse=True)
    nearby_unchecked.sort(key=lambda r: r["score"], reverse=True)
    nearby_recs = (nearby_verified + nearby_unchecked)[:max_recommendations]

    # 2. Build Valid 1-Stop Connecting Train Combinations (including schedule-verified NO_DATA legs!)
    leg2_by_hub: dict[str, list[dict[str, Any]]] = {}
    for l2 in leg2_scored:
        if l2["statusCategory"] == "REGRET":
            continue
        hub = str(l2["fromStation"]).strip().upper()
        leg2_by_hub.setdefault(hub, []).append(l2)

    conn_verified: list[dict[str, Any]] = []
    conn_unchecked: list[dict[str, Any]] = []
    seen_conn: set[tuple[str, str, str, str, str]] = set()
    for l1 in leg1_scored:
        if l1["statusCategory"] == "REGRET":
            continue
        hub = str(l1["toStation"]).strip().upper()
        matching_l2 = leg2_by_hub.get(hub) or []
        if not matching_l2:
            continue

        l1_arr = _parse_hhmm_minutes(l1.get("arrivalTime"))
        l1_dur = _parse_duration_minutes(l1.get("duration")) or 0
        for l2 in matching_l2:
            if str(l1["trainNumber"]) == str(l2["trainNumber"]):
                continue
            l2_dep = _parse_hhmm_minutes(l2.get("departureTime"))
            l2_dur = _parse_duration_minutes(l2.get("duration")) or 0

            if l1_arr is not None and l2_dep is not None:
                wait_mins = (l2_dep - l1_arr) % 1440
                if wait_mins < min_transfer_minutes or wait_mins > max_transfer_minutes:
                    continue
            else:
                wait_mins = 90

            key = (
                hub,
                str(l1["trainNumber"]),
                str(l1["travelClass"]),
                str(l2["trainNumber"]),
                str(l2["travelClass"]),
            )
            if key in seen_conn:
                continue
            seen_conn.add(key)

            l1_has_status = l1["statusCategory"] != "NO_DATA"
            l2_has_status = l2["statusCategory"] != "NO_DATA"
            both_available = (
                l1["statusCategory"] == "AVAILABLE"
                and l2["statusCategory"] == "AVAILABLE"
            )
            needs_live = not (l1_has_status and l2_has_status)

            if l1_has_status and l2_has_status:
                combined_prob = round(
                    float(l1["confirmationProbability"])
                    * float(l2["confirmationProbability"]),
                    4,
                )
            else:
                combined_prob = 0.0

            total_dur_mins = (
                l1_dur + wait_mins + l2_dur if (l1_dur and l2_dur) else None
            )
            total_fare: float | None = None
            try:
                f1 = float(l1["fare"]) if l1.get("fare") not in (None, "") else None
                f2 = float(l2["fare"]) if l2.get("fare") not in (None, "") else None
                if f1 is not None and f2 is not None:
                    total_fare = round(f1 + f2, 2)
            except (TypeError, ValueError):
                total_fare = None

            conn_item = {
                "type": "CONNECTING_TRAIN",
                "hubStation": hub,
                "hubStationName": l1.get("hubStationName") or hub,
                "bothAvailable": both_available,
                "needsLiveCheck": needs_live,
                "confirmationProbability": combined_prob,
                "confirmationPercentage": int(round(combined_prob * 100)),
                "transferWaitMinutes": wait_mins,
                "transferWaitText": _format_minutes_hm(wait_mins),
                "totalDurationMinutes": total_dur_mins,
                "totalDurationText": _format_minutes_hm(total_dur_mins)
                if total_dur_mins
                else None,
                "totalFare": total_fare,
                "leg1": {
                    "trainNumber": str(l1["trainNumber"]),
                    "trainName": str(l1.get("trainName") or ""),
                    "fromStation": str(l1["fromStation"]),
                    "toStation": hub,
                    "travelClass": str(l1["travelClass"]),
                    "status": l1.get("status"),
                    "statusCategory": l1["statusCategory"],
                    "confirmationPercentage": l1["confirmationPercentage"],
                    "departureTime": l1.get("departureTime"),
                    "arrivalTime": l1.get("arrivalTime"),
                    "duration": l1.get("duration"),
                    "fare": l1.get("fare"),
                },
                "leg2": {
                    "trainNumber": str(l2["trainNumber"]),
                    "trainName": str(l2.get("trainName") or ""),
                    "fromStation": hub,
                    "toStation": str(l2["toStation"]),
                    "travelClass": str(l2["travelClass"]),
                    "status": l2.get("status"),
                    "statusCategory": l2["statusCategory"],
                    "confirmationPercentage": l2["confirmationPercentage"],
                    "departureTime": l2.get("departureTime"),
                    "arrivalTime": l2.get("arrivalTime"),
                    "duration": l2.get("duration"),
                    "fare": l2.get("fare"),
                },
            }

            if not needs_live:
                conn_item["score"] = round(
                    (96.0 if both_available else combined_prob * 82.0)
                    - 0.04 * wait_mins,
                    2,
                )
                conn_verified.append(conn_item)
            else:
                # Prefer shorter total duration + comfortable ~90m layover + any 1 leg already AVAILABLE
                leg_bonus = (
                    15.0
                    if (
                        l1["statusCategory"] == "AVAILABLE"
                        or l2["statusCategory"] == "AVAILABLE"
                    )
                    else 0.0
                )
                dur_pen = 0.02 * min(total_dur_mins or 900, 2400)
                conn_item["score"] = round(
                    40.0 + leg_bonus - 0.04 * abs(wait_mins - 90) - dur_pen, 2
                )
                conn_unchecked.append(conn_item)

    conn_verified.sort(key=lambda r: r["score"], reverse=True)
    conn_unchecked.sort(key=lambda r: r["score"], reverse=True)
    # Deduplicate by train pair (keep best class per leg1+leg2 pair)
    connecting_recs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for c in conn_verified + conn_unchecked:
        pkey = (c["hubStation"], c["leg1"]["trainNumber"], c["leg2"]["trainNumber"])
        if pkey in seen_pairs:
            continue
        seen_pairs.add(pkey)
        connecting_recs.append(c)
        if len(connecting_recs) >= max_recommendations:
            break

    merged = sorted(
        [*nearby_recs[:max_recommendations], *connecting_recs[:max_recommendations]],
        key=lambda r: r["score"],
        reverse=True,
    )[:max_recommendations]

    advice = _build_advice_text(
        from_station=from_station,
        to_station=to_station,
        language=language,
        nearby_recs=nearby_recs,
        connecting_recs=connecting_recs,
    )

    return {
        "bestDirect": (
            {
                "trainNumber": str(best_direct["trainNumber"]),
                "trainName": str(best_direct.get("trainName") or ""),
                "travelClass": str(best_direct["travelClass"]),
                "status": best_direct.get("status"),
                "statusCategory": best_direct["statusCategory"],
                "confirmationProbability": best_direct["confirmationProbability"],
                "confirmationPercentage": best_direct["confirmationPercentage"],
                "predictionLabel": best_direct["predictionLabel"],
            }
            if best_direct
            else None
        ),
        "directScores": direct_scores,
        "nearbyOptions": nearby_recs,
        "connectingOptions": connecting_recs,
        "recommendations": merged,
        "advice": advice,
    }


def _build_advice_text(
    *,
    from_station: str,
    to_station: str,
    language: str,
    nearby_recs: list[dict[str, Any]],
    connecting_recs: list[dict[str, Any]],
) -> str | None:
    top_nearby = nearby_recs[0] if nearby_recs else None
    top_conn = connecting_recs[0] if connecting_recs else None
    if not top_nearby and not top_conn:
        return None

    is_indic = language in {"hi", "hinglish"}
    parts: list[str] = []

    if top_nearby:
        dist_txt = f"{top_nearby['distanceKm']} km" if top_nearby.get("distanceKm") else "nearby"
        if top_nearby["statusCategory"] == "AVAILABLE":
            parts.append(
                f"Nearby Station ({top_nearby['fromStation']} → {top_nearby['toStation']}, {dist_txt}) par Train {top_nearby['trainNumber']} ({top_nearby['travelClass']}) mein confirmed seat ({top_nearby['status']}) available hai!"
                if is_indic
                else f"Confirmed seat ({top_nearby['status']}) available from nearby station {top_nearby['fromStation']} → {top_nearby['toStation']} ({dist_txt}) on Train {top_nearby['trainNumber']} ({top_nearby['travelClass']})."
            )
        elif top_nearby["statusCategory"] == "NO_DATA":
            parts.append(
                f"Nearby station {top_nearby['fromStation']} → {top_nearby['toStation']} ({dist_txt}) se {len(nearby_recs)} alternate train(s) mili hain — neeche 'Check Live' click karke turant seat dekhein."
                if is_indic
                else f"Found {len(nearby_recs)} alternate train(s) via nearby station {top_nearby['fromStation']} → {top_nearby['toStation']} ({dist_txt}) — click 'Check Live' below to see real-time seats."
            )
        else:
            parts.append(
                f"Nearby option: {top_nearby['fromStation']} → {top_nearby['toStation']} ({dist_txt}) par Train {top_nearby['trainNumber']} ({top_nearby['travelClass']}: {top_nearby['status']}, ~{top_nearby['confirmationPercentage']}% chance)."
                if is_indic
                else f"Nearby option: Train {top_nearby['trainNumber']} from {top_nearby['fromStation']} → {top_nearby['toStation']} ({dist_txt}) has {top_nearby['travelClass']} {top_nearby['status']} (~{top_nearby['confirmationPercentage']}% chance)."
            )

    if top_conn:
        hub = top_conn["hubStation"]
        wait_txt = top_conn["transferWaitText"]
        l1 = top_conn["leg1"]
        l2 = top_conn["leg2"]
        if top_conn["bothAvailable"]:
            parts.append(
                f"Connecting option: {hub} par train change karein ({l1['trainNumber']} → {l2['trainNumber']}, {wait_txt} wait) — dono legs confirmed available hain!"
                if is_indic
                else f"Connecting option via {hub} ({l1['trainNumber']} → {l2['trainNumber']}, {wait_txt} layover) has confirmed seats on both legs!"
            )
        elif top_conn.get("needsLiveCheck"):
            parts.append(
                f"{hub} ke via {len(connecting_recs)} connecting train combination(s) mile hain ({l1['trainNumber']} → {l2['trainNumber']}, {wait_txt} wait) — dono legs ka live seat check yahin se karein."
                if is_indic
                else f"Found {len(connecting_recs)} connecting option(s) via {hub} ({l1['trainNumber']} → {l2['trainNumber']}, {wait_txt} layover) — check live seats on each leg below."
            )
        else:
            parts.append(
                f"Connecting option via {hub}: {l1['trainNumber']} → {l2['trainNumber']} ({wait_txt} wait, ~{top_conn['confirmationPercentage']}% combined chance)."
                if is_indic
                else f"Connecting option via {hub}: {l1['trainNumber']} → {l2['trainNumber']} ({wait_txt} layover, ~{top_conn['confirmationPercentage']}% combined chance)."
            )

    return " ".join(parts)
