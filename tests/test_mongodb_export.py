import csv
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from scripts.export_mongodb import (
    SkipRecord,
    document_to_csv_row,
    export_collection,
    get_mongodb_uri,
)


def _booking_document(
    *,
    booking_status: str = "GNWL/12",
    final_status: str = "CNF/B2/15",
    chart_status: str = "Chart Prepared",
    booking_id: str = "private-mongo-id",
) -> dict:
    return {
        "_id": booking_id,
        "RBTktres": {
            "trainNumber": "12345",
            "fromStn": "NDLS",
            "destStn": "HWH",
            "journeyClass": "3A",
            "journeyQuota": "GN",
            "journeyDate": datetime(2026, 12, 10, tzinfo=timezone.utc),
            "bookingDate": datetime(2026, 11, 1, tzinfo=timezone.utc),
            "numberOfPassenger": 1,
            "psgnDtlList": [
                {
                    "bookingStatus": booking_status,
                    "passengerName": "Private Name",
                    "bookingStatusIndex": 12,
                }
            ],
        },
        "LastStatus": {
            "chartStatus": chart_status,
            "timeStamp": datetime(2026, 12, 9, tzinfo=timezone.utc),
            "passengerList": [
                {
                    "currentStatus": final_status,
                    "passUPN": "private-upn",
                    "currentStatusIndex": 2,
                }
            ],
        },
    }


def test_exports_only_model_features_and_hashed_booking_id() -> None:
    row = document_to_csv_row(_booking_document(), b"a" * 32)

    assert row["train_no"] == "12345"
    assert row["status_type"] == "GNWL"
    assert row["status_number"] == 12
    assert row["outcome_confirmed"] == 1
    assert row["journey_date"] == "2026-12-10"
    assert row["observed_at"].startswith("2026-11-01")
    assert row["booking_group_id"] != "private-mongo-id"
    assert "passengerName" not in row
    assert "passUPN" not in row


def test_extracts_nget_berth_no_and_psgnwl_type_ignoring_status_enum_index() -> None:
    document = _booking_document()
    document["RBTktres"]["journeyQuota"] = "GENERAL"
    document["RBTktres"]["psgnDtlList"] = [
        {
            "bookingStatus": "WL",
            "bookingBerthNo": 34,
            "bookingStatusIndex": 3,
            "psgnwlType": "RLWL",
        }
    ]
    row = document_to_csv_row(document, b"a" * 32)
    assert row["quota"] == "GN"
    assert row["status_type"] == "RLWL"
    assert row["status_number"] == 34


def test_selects_waitlisted_passenger_over_confirmed_co_passenger() -> None:
    document = _booking_document()
    document["RBTktres"]["numberOfPassenger"] = 2
    document["RBTktres"]["psgnDtlList"] = [
        {"bookingStatus": "CNF/B1/22", "bookingBerthNo": 22, "bookingStatusIndex": 0},
        {"bookingStatus": "RAC", "bookingBerthNo": 7, "bookingStatusIndex": 0},
    ]
    document["LastStatus"]["passengerList"] = [
        {"currentStatus": "CNF/B1/22"},
        {"currentStatus": "RAC 2"},
    ]
    row = document_to_csv_row(document, b"a" * 32)
    assert row["status_type"] == "RAC"
    assert row["status_number"] == 7
    assert row["outcome_confirmed"] == 0


def test_labels_booking_not_fully_confirmed_when_any_passenger_remains_waitlisted() -> None:
    document = _booking_document()
    document["RBTktres"]["numberOfPassenger"] = 2
    document["RBTktres"]["psgnDtlList"].append({"bookingStatus": "GNWL 14"})
    document["LastStatus"]["passengerList"].append({"currentStatus": "RAC 2"})

    row = document_to_csv_row(document, b"a" * 32)
    assert row["outcome_confirmed"] == 0
    assert row["passenger_count"] == 2
    assert row["status_number"] == 14


def test_skips_record_without_chart_prepared_outcome() -> None:
    with pytest.raises(SkipRecord, match="chart is not confirmed as prepared"):
        document_to_csv_row(
            _booking_document(chart_status="Chart Not Prepared"),
            b"a" * 32,
        )


def test_uses_status_indices_for_waitlist_without_embedded_position() -> None:
    document = _booking_document(booking_status="GNWL", final_status="GNWL")

    row = document_to_csv_row(document, b"a" * 32)

    assert row["status_type"] == "GNWL"
    assert row["status_number"] == 12
    assert row["outcome_confirmed"] == 0


def test_allows_booking_on_journey_day_when_snapshot_precedes_journey_day() -> None:
    document = _booking_document()
    document["RBTktres"]["journeyDate"] = datetime(
        2026, 12, 10, 10, 0, tzinfo=timezone.utc
    )
    document["RBTktres"]["bookingDate"] = datetime(
        2026, 12, 10, 0, 0, tzinfo=timezone.utc
    )

    row = document_to_csv_row(document, b"a" * 32)

    assert row["days_to_departure"] == 0


def test_uses_railway_local_journey_date_for_utc_midnight_records() -> None:
    document = _booking_document()
    document["RBTktres"]["journeyDate"] = datetime(
        2026, 12, 10, 0, 0, tzinfo=timezone.utc
    )
    document["RBTktres"]["bookingDate"] = datetime(
        2026, 12, 9, 10, 0, tzinfo=timezone.utc
    )

    row = document_to_csv_row(document, b"a" * 32)

    assert row["days_to_departure"] == 1
    assert row["departure_weekday"] == 3


def test_skips_snapshot_after_journey_instead_of_raising_value_error() -> None:
    document = _booking_document()
    document["RBTktres"]["journeyDate"] = datetime(
        2026, 12, 10, 0, 0, tzinfo=timezone.utc
    )
    document["RBTktres"]["bookingDate"] = datetime(
        2026, 12, 10, 20, 0, tzinfo=timezone.utc
    )

    with pytest.raises(SkipRecord, match="booking-time snapshot is not before"):
        document_to_csv_row(document, b"a" * 32)


def test_export_writes_csv_and_refuses_to_overwrite(tmp_path: Path) -> None:
    class FakeCursor:
        def batch_size(self, _: int) -> "FakeCursor":
            return self

        def limit(self, _: int) -> "FakeCursor":
            return self

        def __iter__(self):
            return iter([_booking_document()])

    class FakeCollection:
        def find(self, query: dict, projection: dict) -> FakeCursor:
            assert "RBTktres.psgnDtlList.passengerName" not in projection
            assert "RBTktres.psgnDtlList.bookingStatus" in projection
            assert "RBTktres.psgnDtlList.bookingBerthNo" in projection
            assert query["RBTktres.journeyDate"] == {
                "$exists": True,
                "$gte": datetime(2025, 12, 31, 18, 30, tzinfo=timezone.utc),
                "$lt": datetime(2026, 12, 31, 18, 30, tzinfo=timezone.utc),
            }
            return FakeCursor()

    output = tmp_path / "booking_history.csv"
    summary = export_collection(
        FakeCollection(),
        output,
        b"a" * 32,
        from_date=date(2026, 1, 1),
        to_date=date(2026, 12, 31),
    )

    assert summary["rows_exported"] == 1
    with output.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1
    assert rows[0]["outcome_confirmed"] == "1"
    assert rows[0]["journey_date"] == "2026-12-10"

    with pytest.raises(FileExistsError, match="--overwrite"):
        export_collection(FakeCollection(), output, b"a" * 32)


def test_incremental_append_deduplicates_and_applies_rolling_window(tmp_path: Path) -> None:
    old_doc = _booking_document(booking_id="old-booking")
    old_doc["RBTktres"]["journeyDate"] = datetime(2026, 1, 10, tzinfo=timezone.utc)
    old_doc["RBTktres"]["bookingDate"] = datetime(2026, 1, 1, tzinfo=timezone.utc)

    new_doc = _booking_document(booking_id="new-booking")
    new_doc["RBTktres"]["journeyDate"] = datetime(2026, 12, 10, tzinfo=timezone.utc)
    new_doc["RBTktres"]["bookingDate"] = datetime(2026, 12, 1, tzinfo=timezone.utc)

    class BatchCollection:
        def __init__(self, docs: list[dict]) -> None:
            self._docs = docs

        def find(self, query: dict, projection: dict):
            docs = self._docs

            class _Cursor:
                def batch_size(self, _: int):
                    return self

                def limit(self, _: int):
                    return self

                def __iter__(self):
                    return iter(docs)

            return _Cursor()

    output = tmp_path / "rolling.csv"
    export_collection(BatchCollection([old_doc]), output, b"a" * 32, append=True)
    summary = export_collection(
        BatchCollection([old_doc, new_doc]),
        output,
        b"a" * 32,
        append=True,
        rolling_days=90,
    )
    assert summary["merged_total_rows"] == 1
    assert summary["expired_rows_dropped"] == 1


def test_does_not_replace_existing_csv_when_no_records_can_be_labeled(tmp_path: Path) -> None:
    class FakeCursor:
        def batch_size(self, _: int) -> "FakeCursor":
            return self

        def __iter__(self):
            return iter([_booking_document(chart_status="Chart Not Prepared")])

    class FakeCollection:
        def find(self, query: dict, projection: dict) -> FakeCursor:
            return FakeCursor()

    output = tmp_path / "booking_history.csv"
    output.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        export_collection(FakeCollection(), output, b"a" * 32)
    assert output.read_text(encoding="utf-8") == "existing"


def test_explains_skip_reasons_when_no_final_outcomes_are_eligible(
    tmp_path: Path,
) -> None:
    class FakeCursor:
        def batch_size(self, _: int) -> "FakeCursor":
            return self

        def __iter__(self):
            return iter([_booking_document(chart_status="Chart Not Prepared")])

    class FakeCollection:
        def find(self, query: dict, projection: dict) -> FakeCursor:
            return FakeCursor()

    with pytest.raises(RuntimeError, match="1 candidate bookings") as error:
        export_collection(
            FakeCollection(),
            tmp_path / "booking_history.csv",
            b"a" * 32,
        )
    assert "chart is not confirmed as prepared (Chart Not Prepared)" in str(error.value)


def test_selected_env_file_takes_precedence_over_other_database_uri(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production_env = tmp_path / ".env.production"
    production_env.write_text(
        "DATABASE_URL_MONGO=mongodb://production.example/rail\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATABASE_URL_MONGO", "mongodb://development.example/rail")

    assert get_mongodb_uri(production_env, "DATABASE_URL_MONGO") == (
        "mongodb://production.example/rail"
    )
