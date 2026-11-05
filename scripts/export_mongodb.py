import argparse
import csv
import hashlib
import hmac
import logging
import os
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import dotenv_values, load_dotenv
from pymongo import MongoClient
from pymongo.errors import ConfigurationError

from app.features import FEATURE_COLUMNS, make_feature_row, parse_current_status
from app.holidays import get_festival_features


LOGGER = logging.getLogger("export_mongodb")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ENV_FILE = PROJECT_ROOT / ".env"
CSV_COLUMNS = [
    "booking_group_id",
    *FEATURE_COLUMNS,
    "journey_date",
    "observed_at",
    "outcome_confirmed",
]
READ_PROJECTION = {
    "_id": 1,
    "RBTktres.trainNumber": 1,
    "RBTktres.fromStn": 1,
    "RBTktres.destStn": 1,
    "RBTktres.journeyClass": 1,
    "RBTktres.journeyQuota": 1,
    "RBTktres.journeyDate": 1,
    "RBTktres.bookingDate": 1,
    "RBTktres.numberOfPassenger": 1,
    "RBTktres.bookedQuota": 1,
    "RBTktres.wlType": 1,
    "RBTktres.psgnDtlList.bookingStatus": 1,
    "RBTktres.psgnDtlList.bookingStatusDetails": 1,
    "RBTktres.psgnDtlList.bookingBerthNo": 1,
    "RBTktres.psgnDtlList.bookingWlNo": 1,
    "RBTktres.psgnDtlList.wlNumber": 1,
    "RBTktres.psgnDtlList.bookingStatusIndex": 1,
    "RBTktres.psgnDtlList.currentStatus": 1,
    "RBTktres.psgnDtlList.currentStatusDetails": 1,
    "RBTktres.psgnDtlList.currentBerthNo": 1,
    "RBTktres.psgnDtlList.currentWlNo": 1,
    "RBTktres.psgnDtlList.currentStatusIndex": 1,
    "RBTktres.psgnDtlList.psgnwlType": 1,
    "PnrStatus.dateOfJourney": 1,
    "PnrStatus.chartStatus": 1,
    "PnrStatus.wlType": 1,
    "PnrStatus.passengerList.currentStatus": 1,
    "PnrStatus.passengerList.currentStatusDetails": 1,
    "PnrStatus.passengerList.currentBerthNo": 1,
    "PnrStatus.passengerList.currentWlNo": 1,
    "PnrStatus.passengerList.wlNumber": 1,
    "PnrStatus.passengerList.currentStatusIndex": 1,
    "PnrStatus.passengerList.psgnwlType": 1,
    "PnrStatus.timeStamp": 1,
    "LastStatus.dateOfJourney": 1,
    "LastStatus.chartStatus": 1,
    "LastStatus.wlType": 1,
    "LastStatus.passengerList.currentStatus": 1,
    "LastStatus.passengerList.currentStatusDetails": 1,
    "LastStatus.passengerList.currentBerthNo": 1,
    "LastStatus.passengerList.currentWlNo": 1,
    "LastStatus.passengerList.wlNumber": 1,
    "LastStatus.passengerList.currentStatusIndex": 1,
    "LastStatus.passengerList.psgnwlType": 1,
    "LastStatus.timeStamp": 1,
    "BookedAt": 1,
    "createdAt": 1,
}
SPECIFIC_WAITLIST_TYPES = {
    "GNWL",
    "RLWL",
    "PQWL",
    "TQWL",
    "RSWL",
    "RQWL",
    "CKWL",
}
WAITLIST_TYPES = SPECIFIC_WAITLIST_TYPES | {"WL"}
QUEUE_STATUS_TYPES = WAITLIST_TYPES | {"RAC"}
PREPARED_CHART_VALUES = {
    "CHARTPREPARED",
    "PREPARED",
    "CHARTPREPARATIONCOMPLETED",
}
# IRCTC NGET numeric waitlist type codes mapped to standard waitlist codes
_NUMERIC_WL_TYPE_MAP: dict[int, str] = {
    1: "GNWL",
    2: "PQWL",
    3: "RLWL",
    4: "TQWL",
    5: "RSWL",
    6: "RQWL",
}


class SkipRecord(ValueError):
    pass


def _as_positive_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value if value > 0 else 0
    if isinstance(value, float) and value.is_integer():
        iv = int(value)
        return iv if iv > 0 else 0
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.isdigit():
            iv = int(cleaned)
            return iv if iv > 0 else 0
    return 0


def _resolve_wl_type(passenger: Mapping[str, Any], ticket_wl_type: Any = None) -> str | None:
    for candidate in (passenger.get("psgnwlType"), ticket_wl_type):
        if isinstance(candidate, str):
            cleaned = candidate.strip().upper()
            if cleaned in SPECIFIC_WAITLIST_TYPES:
                return cleaned
            if cleaned.isdigit():
                mapped = _NUMERIC_WL_TYPE_MAP.get(int(cleaned))
                if mapped:
                    return mapped
        elif isinstance(candidate, int) and not isinstance(candidate, bool):
            mapped = _NUMERIC_WL_TYPE_MAP.get(candidate)
            if mapped:
                return mapped
    return None


def _status_severity_rank(status_type: str) -> int:
    if status_type == "CNF":
        return 0
    if status_type == "AVAILABLE":
        return 1
    if status_type == "RAC":
        return 2
    return 3


def _as_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, time.min)
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _status_snapshots(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [item for item in value if isinstance(item, Mapping)]
    return []


def _get_final_status(document: Mapping[str, Any]) -> Mapping[str, Any]:
    candidates: list[tuple[datetime, int, Mapping[str, Any]]] = []
    for source_name, priority in (("PnrStatus", 0), ("LastStatus", 1)):
        for snapshot in _status_snapshots(document.get(source_name)):
            timestamp = _as_datetime(snapshot.get("timeStamp")) or datetime.min.replace(
                tzinfo=timezone.utc
            )
            candidates.append((timestamp, priority, snapshot))

    if not candidates:
        raise SkipRecord("no saved final PNR status")
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def _extract_single_passenger_status(
    passenger: Mapping[str, Any],
    *,
    status_field: str,
    details_field: str,
    berth_field: str,
    wl_no_field: str,
    index_field: str,
    ticket_wl_type: Any = None,
) -> tuple[str, int]:
    raw_status = passenger.get(status_field)
    raw_details = passenger.get(details_field)

    primary_str = raw_status.strip() if isinstance(raw_status, str) else ""
    details_str = raw_details.strip() if isinstance(raw_details, str) else ""

    if not primary_str and not details_str:
        raise SkipRecord("missing passenger status")

    parsed_primary: tuple[str, int] | None = None
    if primary_str:
        try:
            parsed_primary = parse_current_status(primary_str)
        except ValueError:
            parsed_primary = None

    parsed_details: tuple[str, int] | None = None
    if details_str:
        try:
            parsed_details = parse_current_status(details_str)
        except ValueError:
            parsed_details = None

    if parsed_primary is None and parsed_details is None:
        raise SkipRecord("unrecognized passenger status")

    if parsed_primary is not None and parsed_details is not None:
        status_type = (
            parsed_details[0]
            if parsed_primary[0] == "WL" and parsed_details[0] in SPECIFIC_WAITLIST_TYPES
            else parsed_primary[0]
        )
        position = parsed_primary[1] or parsed_details[1]
    elif parsed_primary is not None:
        status_type, position = parsed_primary
    else:
        assert parsed_details is not None
        status_type, position = parsed_details

    # Upgrade generic WL to specific waitlist code (e.g., GNWL) if psgnwlType provides it
    if status_type == "WL":
        specific_wl = _resolve_wl_type(passenger, ticket_wl_type)
        if specific_wl:
            status_type = specific_wl

    # Extract queue position when status string had no embedded number (for *WL and RAC)
    if status_type in QUEUE_STATUS_TYPES and position == 0:
        for explicit_field in (wl_no_field, "wlNumber", berth_field):
            candidate_pos = _as_positive_int(passenger.get(explicit_field))
            if candidate_pos > 0:
                position = candidate_pos
                break

        # Fallback to statusIndex only when NGET berth/details fields are absent from record
        has_nget_fields = any(
            key in passenger for key in (berth_field, details_field, wl_no_field, "wlNumber")
        )
        if position == 0 and not has_nget_fields:
            position = _as_positive_int(passenger.get(index_field))

    return status_type, position


def _parse_passenger_statuses(
    passengers: Any,
    field_name: str,
    index_field_name: str,
    *,
    ticket_wl_type: Any = None,
) -> list[tuple[str, int]]:
    if not isinstance(passengers, Sequence) or isinstance(passengers, (str, bytes)):
        raise SkipRecord("missing passenger status list")

    details_field = (
        "bookingStatusDetails" if field_name == "bookingStatus" else "currentStatusDetails"
    )
    berth_field = "bookingBerthNo" if field_name == "bookingStatus" else "currentBerthNo"
    wl_no_field = "bookingWlNo" if field_name == "bookingStatus" else "currentWlNo"

    statuses: list[tuple[str, int]] = []
    for passenger in passengers:
        if not isinstance(passenger, Mapping):
            raise SkipRecord("invalid passenger status record")
        statuses.append(
            _extract_single_passenger_status(
                passenger,
                status_field=field_name,
                details_field=details_field,
                berth_field=berth_field,
                wl_no_field=wl_no_field,
                index_field=index_field_name,
                ticket_wl_type=ticket_wl_type,
            )
        )
    if not statuses:
        raise SkipRecord("empty passenger status list")
    return statuses


def _initial_booking_status(passengers: Any, *, ticket_wl_type: Any = None) -> str:
    if not isinstance(passengers, Sequence) or isinstance(passengers, (str, bytes)):
        raise SkipRecord("missing booking-time passenger list")

    parsed: list[tuple[str, int]] = []
    for passenger in passengers:
        if not isinstance(passenger, Mapping):
            raise SkipRecord("invalid booking-time passenger record")
        has_booking = (
            isinstance(passenger.get("bookingStatus"), str)
            and bool(passenger["bookingStatus"].strip())
        ) or (
            isinstance(passenger.get("bookingStatusDetails"), str)
            and bool(passenger["bookingStatusDetails"].strip())
        )
        if has_booking:
            status_field = "bookingStatus"
            details_field = "bookingStatusDetails"
            berth_field = "bookingBerthNo"
            wl_no_field = "bookingWlNo"
            index_field = "bookingStatusIndex"
        else:
            status_field = "currentStatus"
            details_field = "currentStatusDetails"
            berth_field = "currentBerthNo"
            wl_no_field = "currentWlNo"
            index_field = "currentStatusIndex"

        try:
            parsed_status = _extract_single_passenger_status(
                passenger,
                status_field=status_field,
                details_field=details_field,
                berth_field=berth_field,
                wl_no_field=wl_no_field,
                index_field=index_field,
                ticket_wl_type=ticket_wl_type,
            )
        except SkipRecord as error:
            msg = str(error)
            if "missing" in msg:
                raise SkipRecord("missing booking-time passenger status") from error
            raise SkipRecord("unrecognized booking-time passenger status") from error
        parsed.append(parsed_status)

    if not parsed:
        raise SkipRecord("empty booking-time passenger list")
    # Select the least-confirmed passenger (WL > RAC > AVAILABLE > CNF, then deepest position)
    status_type, status_number = max(
        parsed,
        key=lambda status: (_status_severity_rank(status[0]), status[1]),
    )
    return f"{status_type} {status_number}" if status_number else status_type


def _confirmed_outcome(final_status: Mapping[str, Any], passenger_count: int) -> int:
    chart_status = final_status.get("chartStatus")
    if not isinstance(chart_status, str):
        raise SkipRecord("chart preparation status is missing")
    normalized_chart_status = re.sub(r"[^A-Z]", "", chart_status.upper())
    if normalized_chart_status not in PREPARED_CHART_VALUES:
        safe_chart_status = re.sub(r"[^A-Za-z0-9 _-]", "", chart_status)[:40]
        raise SkipRecord(
            f"chart is not confirmed as prepared ({safe_chart_status or 'empty status'})"
        )

    statuses = _parse_passenger_statuses(
        final_status.get("passengerList"),
        "currentStatus",
        "currentStatusIndex",
        ticket_wl_type=final_status.get("wlType"),
    )
    if len(statuses) != passenger_count:
        raise SkipRecord("final PNR passenger count does not match the booking")
    if all(status_type == "CNF" for status_type, _ in statuses):
        return 1
    if all(
        status_type == "CNF" or status_type in WAITLIST_TYPES or status_type == "RAC"
        for status_type, _ in statuses
    ):
        return 0
    raise SkipRecord("final outcome contains a canceled or unsupported status")


def document_to_csv_row(document: Mapping[str, Any], id_secret: bytes) -> dict[str, Any]:
    ticket = document.get("RBTktres")
    if not isinstance(ticket, Mapping):
        raise SkipRecord("missing RBTktres booking response")

    journey_date = _as_datetime(ticket.get("journeyDate"))
    observed_at = _as_datetime(
        ticket.get("bookingDate") or document.get("BookedAt") or document.get("createdAt")
    )
    if journey_date is None or observed_at is None:
        raise SkipRecord("missing journey or booking date")

    passenger_count = ticket.get("numberOfPassenger")
    if not isinstance(passenger_count, int) or isinstance(passenger_count, bool):
        passenger_count = len(ticket.get("psgnDtlList", []))
    if passenger_count < 1:
        raise SkipRecord("invalid passenger count")

    # Do not train on booking-time status values that were recorded after the journey.
    railway_timezone = ZoneInfo("Asia/Kolkata")
    observed_local_date = observed_at.astimezone(railway_timezone).date()
    journey_local_date = journey_date.astimezone(railway_timezone).date()
    if observed_local_date > journey_local_date:
        raise SkipRecord("booking-time snapshot is not before the journey date")

    final_status = _get_final_status(document)
    outcome = _confirmed_outcome(final_status, passenger_count)
    current_status = _initial_booking_status(
        ticket.get("psgnDtlList"),
        ticket_wl_type=ticket.get("wlType"),
    )
    try:
        row_features = make_feature_row(
            train_no=str(ticket.get("trainNumber") or ""),
            from_station=str(ticket.get("fromStn") or ""),
            to_station=str(ticket.get("destStn") or ""),
            travel_class=str(ticket.get("journeyClass") or ""),
            quota=str(ticket.get("journeyQuota") or ticket.get("bookedQuota") or ""),
            current_status=current_status,
            journey_date=journey_local_date,
            observed_at=observed_at,
            passenger_count=passenger_count,
        )
    except ValueError as error:
        raise SkipRecord(f"invalid booking-time features ({error})") from error
    booking_id = str(document.get("_id") or "")
    if not booking_id:
        raise SkipRecord("booking record has no MongoDB _id")
    pseudonymous_id = hmac.new(
        id_secret,
        booking_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    return {
        "booking_group_id": pseudonymous_id,
        **row_features,
        "journey_date": journey_local_date.isoformat(),
        "observed_at": observed_at.isoformat(),
        "outcome_confirmed": outcome,
    }


def merge_rows_into_csv(
    new_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    rolling_days: int | None = None,
) -> dict[str, int]:
    merged_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    existing_count = 0
    if output_path.is_file():
        with output_path.open("r", newline="", encoding="utf-8") as existing_file:
            reader = csv.DictReader(existing_file)
            for row in reader:
                existing_count += 1
                row_dict = dict(row)
                if "festival_tag" not in row_dict or not row_dict.get("festival_tag"):
                    fest = get_festival_features(date.fromisoformat(str(row_dict["journey_date"])))
                    row_dict["festival_tag"] = fest.festival_tag
                    row_dict["festival_rush_tier"] = fest.festival_rush_tier
                    row_dict["festival_offset_days"] = fest.festival_offset_days
                    row_dict["is_long_weekend"] = fest.is_long_weekend
                    row_dict["is_vacation_peak"] = fest.is_vacation_peak
                key = (str(row_dict["booking_group_id"]), str(row_dict["observed_at"]))
                merged_by_key[key] = {col: row_dict[col] for col in CSV_COLUMNS}

    for row in new_rows:
        key = (str(row["booking_group_id"]), str(row["observed_at"]))
        merged_by_key[key] = {col: row[col] for col in CSV_COLUMNS}

    rows_list = list(merged_by_key.values())
    dropped_old = 0
    if rolling_days is not None and rolling_days > 0 and rows_list:
        max_jdate = max(date.fromisoformat(str(r["journey_date"])) for r in rows_list)
        min_allowed = max_jdate - timedelta(days=rolling_days)
        kept = [
            r
            for r in rows_list
            if date.fromisoformat(str(r["journey_date"])) >= min_allowed
        ]
        dropped_old = len(rows_list) - len(kept)
        rows_list = kept

    rows_list.sort(key=lambda r: (str(r["journey_date"]), str(r["booking_group_id"])))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            delete=False,
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
        ) as csv_file:
            temporary_path = Path(csv_file.name)
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows_list)
        temporary_path.replace(output_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return {
        "existing_rows": existing_count,
        "merged_total_rows": len(rows_list),
        "expired_rows_dropped": dropped_old,
    }


def export_collection(
    collection: Any,
    output_path: Path,
    id_secret: bytes,
    *,
    limit: int | None = None,
    overwrite: bool = False,
    append: bool = False,
    rolling_days: int | None = None,
    from_date: date | None = None,
    to_date: date | None = None,
) -> dict[str, int]:
    if overwrite and append:
        raise ValueError("Use either --overwrite or --append, not both.")
    if output_path.exists() and not overwrite and not append:
        raise FileExistsError(
            f"{output_path} already exists. Use --overwrite to replace or --append to merge."
        )

    query: dict[str, Any] = {
        "RBTktres.journeyDate": {"$exists": True},
        "RBTktres.psgnDtlList.0": {"$exists": True},
        "RBTktres.trainNumber": {"$exists": True},
        "RBTktres.fromStn": {"$exists": True},
        "RBTktres.destStn": {"$exists": True},
        "RBTktres.journeyClass": {"$exists": True},
    }
    if from_date is not None or to_date is not None:
        railway_timezone = ZoneInfo("Asia/Kolkata")
        journey_date_filter: dict[str, Any] = {"$exists": True}
        if from_date is not None:
            journey_date_filter["$gte"] = datetime.combine(
                from_date,
                time.min,
                tzinfo=railway_timezone,
            ).astimezone(timezone.utc)
        if to_date is not None:
            journey_date_filter["$lt"] = datetime.combine(
                to_date + timedelta(days=1),
                time.min,
                tzinfo=railway_timezone,
            ).astimezone(timezone.utc)
        query["RBTktres.journeyDate"] = journey_date_filter

    counters: Counter[str] = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if append:
        exported_rows: list[dict[str, Any]] = []
        cursor = collection.find(query, projection=READ_PROJECTION).batch_size(500)
        if limit is not None:
            cursor = cursor.limit(limit)
        for document in cursor:
            counters["documents_checked"] += 1
            try:
                row = document_to_csv_row(document, id_secret)
            except SkipRecord as error:
                counters[f"skipped_{str(error).replace(' ', '_')}"] += 1
                continue
            exported_rows.append(row)
            counters["rows_exported"] += 1

        if counters["rows_exported"] == 0 and not output_path.is_file():
            raise RuntimeError(
                "No eligible labeled bookings were exported and no existing CSV is present."
            )
        merge_stats = merge_rows_into_csv(
            exported_rows,
            output_path,
            rolling_days=rolling_days,
        )
        counters.update(merge_stats)
        return dict(counters)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            delete=False,
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
        ) as csv_file:
            temporary_path = Path(csv_file.name)
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            cursor = collection.find(query, projection=READ_PROJECTION).batch_size(500)
            if limit is not None:
                cursor = cursor.limit(limit)

            for document in cursor:
                counters["documents_checked"] += 1
                try:
                    row = document_to_csv_row(document, id_secret)
                except SkipRecord as error:
                    counters[f"skipped_{str(error).replace(' ', '_')}"] += 1
                    continue
                writer.writerow(row)
                counters["rows_exported"] += 1

        if counters["rows_exported"] == 0:
            skip_counts = {
                reason.removeprefix("skipped_").replace("_", " "): count
                for reason, count in counters.items()
                if reason.startswith("skipped_")
            }
            if counters["documents_checked"] == 0:
                details = (
                    "MongoDB returned no bookings matching the date range and required "
                    "booking fields. Check the production database, dates, and collection."
                )
            else:
                details = (
                    f"MongoDB returned {counters['documents_checked']} candidate bookings, "
                    f"but none had a usable saved final outcome. Skip reasons: {skip_counts}"
                )
            raise RuntimeError(
                f"No eligible labeled bookings were exported. {details}"
            )
        temporary_path.replace(output_path)
        temporary_path = None
        return dict(counters)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def get_mongodb_uri(env_file: Path, uri_env: str) -> str:
    if env_file.is_file():
        file_uri = dotenv_values(env_file).get(uri_env)
        if isinstance(file_uri, str) and file_uri.strip():
            return file_uri.strip()
    return os.getenv(uri_env, "").strip()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export privacy-minimized, chart-prepared rail bookings "
            "from the MongoDB railpayrequests collection."
        )
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=SOURCE_ENV_FILE,
        help="Local env file containing the MongoDB URI (default: confirm-prob/.env)",
    )
    parser.add_argument(
        "--uri-env",
        default="MONGODB_URI",
        help="Environment variable containing the MongoDB connection string",
    )
    parser.add_argument(
        "--database",
        default="irctc-dev",
        help="MongoDB database name (default: irctc-dev; pass irctc-prod explicitly for production)",
    )
    parser.add_argument(
        "--collection",
        default="railpayrequests",
        help="Mongoose railpayrequest collection name (default: railpayrequests)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "booking_history.csv",
        help="Destination CSV path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum documents to scan; useful for a small test export",
    )
    parser.add_argument(
        "--from-date",
        type=date.fromisoformat,
        help="Optional inclusive journey date in YYYY-MM-DD format",
    )
    parser.add_argument(
        "--to-date",
        type=date.fromisoformat,
        help="Optional inclusive journey date in YYYY-MM-DD format",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the destination CSV if it already exists",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Merge newly settled bookings into an existing CSV (deduplicated by booking_group_id)",
    )
    parser.add_argument(
        "--rolling-days",
        type=int,
        help="When used with --append, retain only the most recent N journey days",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be greater than zero")
    if args.from_date is not None and args.to_date is not None:
        if args.from_date > args.to_date:
            raise SystemExit("--from-date must be before or equal to --to-date")

    local_env_file = PROJECT_ROOT / ".env"
    if local_env_file.is_file():
        load_dotenv(local_env_file, override=False)
    if args.env_file.is_file():
        load_dotenv(args.env_file, override=False)

    uri = get_mongodb_uri(args.env_file, args.uri_env)
    if not uri:
        raise SystemExit(
            f"MongoDB connection string not found. Set {args.uri_env} "
            f"or provide an .env file with that variable."
        )
    id_secret_text = os.getenv("BOOKING_ID_HMAC_SECRET", "")
    if len(id_secret_text) < 32:
        raise SystemExit(
            "Set BOOKING_ID_HMAC_SECRET to a private, persistent random secret "
            "of at least 32 characters. Keep it unchanged for future exports."
        )

    client = MongoClient(
        uri,
        appName="confirm-prob-export",
        connectTimeoutMS=10000,
        serverSelectionTimeoutMS=10000,
        readPreference="secondaryPreferred",
    )
    try:
        client.admin.command("ping")
        if args.database:
            database = client[args.database]
        else:
            try:
                database = client.get_default_database()
            except ConfigurationError as error:
                raise SystemExit(
                    "The MongoDB URI does not specify a database; use --database DATABASE_NAME."
                ) from error

        collection = database[args.collection]
        summary = export_collection(
            collection,
            args.output,
            id_secret_text.encode("utf-8"),
            limit=args.limit,
            overwrite=args.overwrite,
            append=args.append,
            rolling_days=args.rolling_days,
            from_date=args.from_date,
            to_date=args.to_date,
        )
        LOGGER.info("CSV exported to %s", args.output.resolve())
        LOGGER.info("Export summary: %s", summary)
    finally:
        client.close()


if __name__ == "__main__":
    main()
