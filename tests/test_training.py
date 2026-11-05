import csv
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.features import FEATURE_COLUMNS, LEGACY_FEATURE_COLUMNS
from app.main import create_app
from app.model_store import ModelStore
from scripts.train_model import train


def test_training_creates_model_used_by_prediction_api(tmp_path: Path) -> None:
    data_path = tmp_path / "history.csv"
    model_path = tmp_path / "confirmation_model.joblib"
    columns = [
        "booking_group_id",
        "train_no",
        "from_station",
        "to_station",
        "travel_class",
        "quota",
        "current_status",
        "journey_date",
        "observed_at",
        "passenger_count",
        "outcome_confirmed",
    ]

    with data_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for booking_number in range(120):
            confirmed = booking_number % 2
            writer.writerow(
                {
                    "booking_group_id": f"pseudonym-{booking_number}",
                    "train_no": "12345",
                    "from_station": "NDLS",
                    "to_station": "HWH",
                    "travel_class": "3A",
                    "quota": "GN",
                    "current_status": "GNWL 2" if confirmed else "GNWL 20",
                    "journey_date": (date(2025, 1, 1) + timedelta(days=booking_number)).isoformat(),
                    "observed_at": "2024-12-01T10:00:00+05:30",
                    "passenger_count": 1,
                    "outcome_confirmed": confirmed,
                }
            )

    metrics = train(data_path, model_path)
    assert model_path.is_file()
    assert metrics["test_booking_groups"] > 0
    assert metrics["queue_position_learned"] is True

    model_store = ModelStore(model_path)
    api_key = "test-api-key-for-authentication-32-chars"
    client = TestClient(create_app(model_store, api_key=api_key))
    with client:
        assert client.get("/health/ready").status_code == 200
        low_wl = client.post(
            "/v1/predict",
            json={
                "train_no": "12345",
                "from_station": "NDLS",
                "to_station": "HWH",
                "travel_class": "3A",
                "quota": "GN",
                "current_status": "GNWL 2",
                "journey_date": "2026-12-10",
                "observed_at": "2026-11-01T10:00:00+05:30",
                "passenger_count": 1,
            },
            headers={"X-API-Key": api_key},
        )
        high_wl = client.post(
            "/v1/predict",
            json={
                "train_no": "12345",
                "from_station": "NDLS",
                "to_station": "HWH",
                "travel_class": "3A",
                "quota": "GN",
                "current_status": "GNWL 30",
                "journey_date": "2026-12-10",
                "observed_at": "2026-11-01T10:00:00+05:30",
                "passenger_count": 1,
            },
            headers={"X-API-Key": api_key},
        )
        avail_resp = client.post(
            "/v1/predict/availability",
            json={
                "train_no": "12345",
                "from_station": "NDLS",
                "to_station": "HWH",
                "travel_class": "3A",
                "quota": "GN",
                "availability_status": "AVAILABLE 500",
                "journey_date": "2026-12-10",
                "observed_at": "2026-11-01T10:00:00+05:30",
                "passenger_count": 2,
            },
            headers={"X-API-Key": api_key},
        )

    assert low_wl.status_code == 200
    result = low_wl.json()
    assert 0 <= result["confirmation_probability"] <= 1
    assert result["model_version"].startswith("hgb-")
    assert result["confirmation_probability"] > high_wl.json()["confirmation_probability"]
    assert avail_resp.json()["confirmation_probability"] > 0.99
    assert avail_resp.json()["confirmation_band"] == "VERY_HIGH"


def test_training_accepts_legacy_and_festival_exported_features(tmp_path: Path) -> None:
    # Verify legacy 11-feature CSVs automatically backfill festival columns from journey_date
    legacy_path = tmp_path / "legacy-export.csv"
    model_path = tmp_path / "confirmation_model.joblib"
    legacy_columns = [
        "booking_group_id",
        *LEGACY_FEATURE_COLUMNS,
        "journey_date",
        "observed_at",
        "outcome_confirmed",
    ]

    with legacy_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=legacy_columns)
        writer.writeheader()
        for booking_number in range(120):
            confirmed = booking_number % 2
            writer.writerow(
                {
                    "booking_group_id": f"pseudonym-{booking_number}",
                    "train_no": "12345",
                    "from_station": "NDLS",
                    "to_station": "HWH",
                    "travel_class": "3A",
                    "quota": "GN",
                    "status_type": "GNWL" if confirmed else "RLWL",
                    "status_number": 2 if confirmed else 20,
                    "passenger_count": 1,
                    "days_to_departure": 9,
                    "departure_weekday": 3,
                    "departure_month": 12,
                    "journey_date": (date(2025, 1, 1) + timedelta(days=booking_number)).isoformat(),
                    "observed_at": datetime(2024, 12, 1, tzinfo=timezone.utc).isoformat(),
                    "outcome_confirmed": confirmed,
                }
            )

    metrics = train(legacy_path, model_path)

    assert model_path.is_file()
    assert len(FEATURE_COLUMNS) == 16
    assert metrics["test_booking_groups"] > 0
    assert metrics["validation_strategy"] == "chronological_by_journey_date"
    assert metrics["holdout_start_journey_date"] > "2025-01-01"
    assert metrics["holdout_end_journey_date"] == "2025-04-30"
    assert "average_precision" in metrics
    assert "false_confirmed" in metrics
    assert "waitlist_rac_roc_auc" in metrics
    assert "festival_waitlist_test_rows" in metrics
