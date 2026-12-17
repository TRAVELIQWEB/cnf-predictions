from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from app.converter import is_closed_booking_status
from app.features import make_feature_row, FEATURE_COLUMNS
from app.model_store import ModelStore
import pandas as pd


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
    if is_closed_booking_status(active) or "DEPARTED" in active or "CANCELLED" in active or "CHART PREPARED" in active:
        return "REGRET"
    if "AVAILABLE" in active or "CURR_AVBL" in active or "AVL" in active or active == "CNF" or active == "CONFIRMED":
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
    """Attach confirmation_probability and status_category to each candidate train-class snapshot."""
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
        }
        if cat == "AVAILABLE":
            entry["confirmationProbability"] = 0.999
            entry["confirmationPercentage"] = 100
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
                entry["confirmationProbability"] = 0.55 if cat == "RAC" else 0.25
                entry["confirmationPercentage"] = int(round(entry["confirmationProbability"] * 100))
        elif cat == "RAC":
            entry["confirmationProbability"] = 0.78
            entry["confirmationPercentage"] = 78
        elif cat == "WL":
            entry["confirmationProbability"] = 0.30
            entry["confirmationPercentage"] = 30
        elif cat == "NO_DATA":
            entry["confirmationProbability"] = 0.40
            entry["confirmationPercentage"] = 40
        scored.append(entry)

    if feature_rows and model_store is not None and model_store.ready:
        df = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
        probs = model_store.predict_probabilities(df)
        for idx, prob in zip(feature_indices, probs):
            p = round(max(0.0, min(1.0, float(prob))), 4)
            scored[idx]["confirmationProbability"] = p
            scored[idx]["confirmationPercentage"] = int(round(p * 100))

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
    max_recommendations: int = 5,
) -> dict[str, Any]:
    """Score live direct, nearby-station, and 1-stop connecting train options and generate actionable advice."""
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

    # Best direct probability for comparison
    best_direct = max(
        direct_scored,
        key=lambda x: (
            1 if x["statusCategory"] == "AVAILABLE" else 0,
            x["confirmationProbability"],
        ),
        default=None,
    )
    best_direct_prob = best_direct["confirmationProbability"] if best_direct else 0.0

    # 1. Rank Nearby Station Options
    nearby_recs: list[dict[str, Any]] = []
    seen_nearby: set[tuple[str, str, str, str]] = set()
    for item in nearby_scored:
        if item["statusCategory"] in {"REGRET", "NO_DATA"}:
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
        # Only recommend if available or meaningfully better than direct
        if item["statusCategory"] != "AVAILABLE" and prob < max(0.50, best_direct_prob + 0.08):
            continue

        score = (100.0 if item["statusCategory"] == "AVAILABLE" else prob * 85.0) - 0.25 * dist_km
        nearby_recs.append(
            {
                "type": "NEARBY_STATION",
                "score": round(score, 2),
                "confirmationProbability": prob,
                "confirmationPercentage": int(round(prob * 100)),
                "statusCategory": item["statusCategory"],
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
        )
    nearby_recs.sort(key=lambda r: r["score"], reverse=True)

    # 2. Build Valid 1-Stop Connecting Train Combinations (grouped by intermediate hub)
    leg2_by_hub: dict[str, list[dict[str, Any]]] = {}
    for l2 in leg2_scored:
        if l2["statusCategory"] == "REGRET":
            continue
        hub = str(l2["fromStation"]).strip().upper()
        leg2_by_hub.setdefault(hub, []).append(l2)

    connecting_recs: list[dict[str, Any]] = []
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

            # Compute transfer wait time (handling overnight arrival -> next-morning departure)
            if l1_arr is not None and l2_dep is not None:
                wait_mins = (l2_dep - l1_arr) % 1440
                if wait_mins < min_transfer_minutes or wait_mins > max_transfer_minutes:
                    continue
            else:
                wait_mins = 90  # Unknown schedule time fallback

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

            p1 = float(l1["confirmationProbability"])
            p2 = float(l2["confirmationProbability"])
            combined_prob = round(p1 * p2, 4)
            both_available = (
                l1["statusCategory"] == "AVAILABLE" and l2["statusCategory"] == "AVAILABLE"
            )
            if not both_available and combined_prob < max(0.45, best_direct_prob + 0.05):
                continue

            total_dur_mins = l1_dur + wait_mins + l2_dur if (l1_dur and l2_dur) else None
            total_fare: float | None = None
            try:
                f1 = float(l1["fare"]) if l1.get("fare") not in (None, "") else None
                f2 = float(l2["fare"]) if l2.get("fare") not in (None, "") else None
                if f1 is not None and f2 is not None:
                    total_fare = round(f1 + f2, 2)
            except (TypeError, ValueError):
                total_fare = None

            score = (
                (96.0 if both_available else combined_prob * 82.0)
                - 0.04 * wait_mins
            )
            connecting_recs.append(
                {
                    "type": "CONNECTING_TRAIN",
                    "score": round(score, 2),
                    "hubStation": hub,
                    "hubStationName": l1.get("hubStationName") or hub,
                    "bothAvailable": both_available,
                    "confirmationProbability": combined_prob,
                    "confirmationPercentage": int(round(combined_prob * 100)),
                    "transferWaitMinutes": wait_mins,
                    "transferWaitText": _format_minutes_hm(wait_mins),
                    "totalDurationMinutes": total_dur_mins,
                    "totalDurationText": _format_minutes_hm(total_dur_mins) if total_dur_mins else None,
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
            )
    connecting_recs.sort(key=lambda r: r["score"], reverse=True)

    # Combine top nearby + connecting recommendations
    merged = sorted(
        [*nearby_recs[:max_recommendations], *connecting_recs[:max_recommendations]],
        key=lambda r: r["score"],
        reverse=True,
    )[:max_recommendations]

    # 3. Generate Factual User Advice (matching user prompt language)
    advice = _build_advice_text(
        from_station=from_station,
        to_station=to_station,
        language=language,
        best_direct=best_direct,
        top_nearby=nearby_recs[0] if nearby_recs else None,
        top_connecting=connecting_recs[0] if connecting_recs else None,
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
            }
            if best_direct
            else None
        ),
        "nearbyOptions": nearby_recs[:max_recommendations],
        "connectingOptions": connecting_recs[:max_recommendations],
        "recommendations": merged,
        "advice": advice,
    }


def _build_advice_text(
    *,
    from_station: str,
    to_station: str,
    language: str,
    best_direct: dict[str, Any] | None,
    top_nearby: dict[str, Any] | None,
    top_connecting: dict[str, Any] | None,
) -> str | None:
    if not top_nearby and not top_connecting:
        if best_direct and best_direct["statusCategory"] in {"RAC", "WL"}:
            pct = best_direct["confirmationPercentage"]
            if language == "hi":
                return (
                    f"{from_station} से {to_station} में अभी {best_direct['trainNumber']} "
                    f"({best_direct['travelClass']}: {best_direct.get('status')}) का कन्फर्म होने का अनुमान ~{pct}% है।"
                )
            if language == "hinglish":
                return (
                    f"{from_station} → {to_station} mein {best_direct['trainNumber']} "
                    f"({best_direct['travelClass']}: {best_direct.get('status')}) ka confirm chance ~{pct}% hai."
                )
            return (
                f"Best direct option on {from_station} → {to_station} is {best_direct['trainNumber']} "
                f"({best_direct['travelClass']}: {best_direct.get('status')}, ~{pct}% confirmation chance)."
            )
        return None

    parts: list[str] = []
    if top_nearby:
        is_avail = top_nearby["statusCategory"] == "AVAILABLE"
        dist_txt = f"{top_nearby['distanceKm']} km" if top_nearby.get("distanceKm") else "nearby"
        if language == "hi":
            seat_txt = f"कन्फर्म सीट ({top_nearby['status']})" if is_avail else f"{top_nearby['status']} (~{top_nearby['confirmationPercentage']}% चांस)"
            parts.append(
                f"नजदीकी स्टेशन सुझाव: {top_nearby['fromStation']} → {top_nearby['toStation']} ({dist_txt}) से "
                f"ट्रेन {top_nearby['trainNumber']} ({top_nearby['travelClass']}) में {seat_txt} मिल रही है।"
            )
        elif language == "hinglish":
            seat_txt = f"available ticket ({top_nearby['status']})" if is_avail else f"{top_nearby['status']} (~{top_nearby['confirmationPercentage']}% chance)"
            parts.append(
                f"Smart Tip (Nearby Station): Agar aap {top_nearby['fromStation']} → {top_nearby['toStation']} ({dist_txt}) se "
                f"Train {top_nearby['trainNumber']} ({top_nearby['travelClass']}) book karein toh {seat_txt} mil jayega!"
            )
        else:
            seat_txt = f"confirmed seat ({top_nearby['status']})" if is_avail else f"{top_nearby['status']} (~{top_nearby['confirmationPercentage']}% chance)"
            parts.append(
                f"Nearby Station Tip: Boarding/alighting via {top_nearby['fromStation']} → {top_nearby['toStation']} ({dist_txt}) "
                f"on Train {top_nearby['trainNumber']} ({top_nearby['travelClass']}) gives {seat_txt}."
            )

    if top_connecting:
        l1 = top_connecting["leg1"]
        l2 = top_connecting["leg2"]
        hub = top_connecting["hubStation"]
        wait_txt = top_connecting["transferWaitText"]
        if language == "hi":
            parts.append(
                f"कनेक्टिंग ट्रेन सुझाव: {hub} पर ट्रेन बदलें — "
                f"{l1['trainNumber']} ({l1['fromStation']}→{hub}, {l1['travelClass']}: {l1.get('status') or 'Check'}) + "
                f"{l2['trainNumber']} ({hub}→{l2['toStation']}, {l2['travelClass']}: {l2.get('status') or 'Check'}, {wait_txt} इंतज़ार) — "
                f"कन्फर्म टिकट मिलने की संभावना ~{top_connecting['confirmationPercentage']}% है।"
            )
        elif language == "hinglish":
            parts.append(
                f"Connecting Train Option: {hub} par train change karein — "
                f"{l1['trainNumber']} ({l1['fromStation']}→{hub}, {l1['travelClass']}: {l1.get('status') or 'Check'}) + "
                f"{l2['trainNumber']} ({hub}→{l2['toStation']}, {l2['travelClass']}: {l2.get('status') or 'Check'}, {wait_txt} wait) — "
                f"dono legs confirm hone ka chance ~{top_connecting['confirmationPercentage']}% hai."
            )
        else:
            parts.append(
                f"Connecting Train Option via {hub}: take {l1['trainNumber']} ({l1['fromStation']}→{hub}, {l1['travelClass']}: {l1.get('status') or 'Check'}) "
                f"then {l2['trainNumber']} ({hub}→{l2['toStation']}, {l2['travelClass']}: {l2.get('status') or 'Check'}, {wait_txt} layover) "
                f"for ~{top_connecting['confirmationPercentage']}% combined confirmation chance."
            )

    return " ".join(parts)
