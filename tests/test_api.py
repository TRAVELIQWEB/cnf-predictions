import joblib
import numpy as np
from pathlib import Path

from fastapi.testclient import TestClient

from app.features import FEATURE_COLUMNS
from app.main import create_app
from app.model_store import ModelStore

TEST_API_KEY = "test-api-key-for-authentication-32-chars"


class DeterministicModelStore:
    ready = True
    model_version = "test-model-v1"

    def load(self) -> None:
        pass

    def predict_probabilities(self, features) -> list[float]:
        return [float(value) / 100 for value in features["status_number"]]


class DummyEstimator:
    classes_ = np.array([0, 1])

    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict_proba(self, features) -> np.ndarray:
        n = len(features)
        return np.column_stack([np.full(n, 1.0 - self.prob), np.full(n, self.prob)])


def test_health_and_prediction_without_model(tmp_path: Path) -> None:
    client = TestClient(
        create_app(ModelStore(tmp_path / "missing.joblib"), api_key=TEST_API_KEY)
    )

    with client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        response = client.post(
            "/v1/predict",
            json={
                "train_no": "12345",
                "from_station": "NDLS",
                "to_station": "HWH",
                "travel_class": "3A",
                "quota": "GN",
                "current_status": "GNWL 12",
                "journey_date": "2026-11-10",
                "observed_at": "2026-11-04T10:00:00+05:30",
                "passenger_count": 1,
            },
            headers={"X-API-Key": TEST_API_KEY},
        )
        assert response.status_code == 503
        assert response.json()["detail"] == "No trained confirmation model is loaded"


def test_rejects_invalid_status_at_request_boundary(tmp_path: Path) -> None:
    client = TestClient(
        create_app(ModelStore(tmp_path / "missing.joblib"), api_key=TEST_API_KEY)
    )
    response = client.post(
        "/v1/predict",
        json={
            "train_no": "12345",
            "from_station": "NDLS",
            "to_station": "HWH",
            "travel_class": "3A",
            "quota": "GN",
            "current_status": "not-a-status",
            "journey_date": "2026-11-10",
        },
        headers={"X-API-Key": TEST_API_KEY},
    )
    assert response.status_code == 422


def test_prediction_requires_a_configured_strong_api_key(tmp_path: Path) -> None:
    client = TestClient(create_app(ModelStore(tmp_path / "missing.joblib")))
    response = client.post("/v1/predict", json={})
    assert response.status_code == 503
    assert "API_KEY" in response.json()["detail"]


def test_prediction_rejects_missing_or_incorrect_api_key(tmp_path: Path) -> None:
    client = TestClient(
        create_app(ModelStore(tmp_path / "missing.joblib"), api_key=TEST_API_KEY)
    )
    missing_key = client.post("/v1/predict", json={}, headers={})
    incorrect_key = client.post(
        "/v1/predict",
        json={},
        headers={"X-API-Key": "wrong-key"},
    )
    assert missing_key.status_code == 401
    assert incorrect_key.status_code == 401


def test_single_availability_prediction_uses_availability_status() -> None:
    client = TestClient(
        create_app(DeterministicModelStore(), api_key=TEST_API_KEY)
    )
    response = client.post(
        "/v1/predict/availability",
        headers={"X-API-Key": TEST_API_KEY},
        json={
            "train_no": "12345",
            "from_station": "NDLS",
            "to_station": "HWH",
            "travel_class": "3A",
            "quota": "GN",
            "availability_status": "AVL 5",
            "journey_date": "2026-11-10",
            "observed_at": "2026-11-04T10:00:00+05:30",
            "passenger_count": 1,
        },
    )
    assert response.status_code == 200
    assert response.json()["confirmation_probability"] == 0.05
    assert response.json()["confirmation_band"] == "LOW"


def test_bulk_prediction_preserves_order_and_caps_batch_size() -> None:
    client = TestClient(
        create_app(DeterministicModelStore(), api_key=TEST_API_KEY)
    )
    common = {
        "train_no": "12345",
        "from_station": "NDLS",
        "to_station": "HWH",
        "travel_class": "3A",
        "quota": "GN",
        "journey_date": "2026-11-10",
        "observed_at": "2026-11-04T10:00:00+05:30",
        "passenger_count": 1,
    }
    response = client.post(
        "/v1/predict/bulk",
        headers={"X-API-Key": TEST_API_KEY},
        json={
            "predictions": [
                {**common, "current_status": "GNWL 2"},
                {**common, "current_status": "GNWL 20"},
            ]
        },
    )
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [item["index"] for item in predictions] == [0, 1]
    assert [
        item["confirmation_probability"] for item in predictions
    ] == [0.02, 0.2]

    too_many = client.post(
        "/v1/predict/bulk",
        headers={"X-API-Key": TEST_API_KEY},
        json={"predictions": [{**common, "current_status": "CNF"}] * 101},
    )
    assert too_many.status_code == 422


def test_hot_reload_and_model_info_endpoints(tmp_path: Path) -> None:
    model_path = tmp_path / "confirmation_model.joblib"
    joblib.dump(
        {
            "model": DummyEstimator(0.42),
            "model_version": "hgb-v1",
            "trained_at": "2026-11-04T10:00:00+00:00",
            "feature_columns": list(FEATURE_COLUMNS),
            "metrics": {"roc_auc": 0.91},
        },
        model_path,
    )
    store = ModelStore(model_path, reload_interval_seconds=3600)
    client = TestClient(create_app(store, api_key=TEST_API_KEY))
    payload = {
        "train_no": "12345",
        "from_station": "NDLS",
        "to_station": "HWH",
        "travel_class": "3A",
        "quota": "GN",
        "current_status": "GNWL 10",
        "journey_date": "2026-11-10",
        "observed_at": "2026-11-04T10:00:00+05:30",
        "passenger_count": 1,
    }

    with client:
        info = client.get("/v1/model/info", headers={"X-API-Key": TEST_API_KEY})
        assert info.status_code == 200
        assert info.json()["model_version"] == "hgb-v1"

        joblib.dump(
            {
                "model": DummyEstimator(0.88),
                "model_version": "hgb-v2",
                "trained_at": "2026-11-04T12:00:00+00:00",
                "feature_columns": list(FEATURE_COLUMNS),
                "metrics": {"roc_auc": 0.94},
            },
            model_path,
        )
        reload_resp = client.post("/v1/model/reload", headers={"X-API-Key": TEST_API_KEY})
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded"] is True
        assert reload_resp.json()["model_version"] == "hgb-v2"

        pred = client.post("/v1/predict", json=payload, headers={"X-API-Key": TEST_API_KEY})
        assert pred.status_code == 200
        assert pred.json()["confirmation_probability"] == 0.88
        assert pred.json()["prediction_percentage"] == 88
        assert pred.json()["prediction"] == "88% Chance"
        assert pred.json()["confirmation_band"] == "VERY_HIGH"

        regret_pred = client.post(
            "/v1/predict/availability",
            json={
                "train_no": "22210",
                "from_station": "NZM",
                "to_station": "MMCT",
                "travel_class": "2S",
                "quota": "GN",
                "availability_status": "REGRET",
                "journey_date": "2026-11-10",
                "observed_at": "2026-11-05T13:41:37+05:30",
                "passenger_count": 1,
            },
            headers={"X-API-Key": TEST_API_KEY},
        )
        assert regret_pred.status_code == 200
        assert regret_pred.json()["prediction"] == "No More Booking"
        assert regret_pred.json()["prediction_percentage"] == 0

        avail_pred = client.post(
            "/v1/predict/availability",
            json={
                "train_no": "04002",
                "from_station": "NZM",
                "to_station": "DDR",
                "travel_class": "2A",
                "quota": "GN",
                "availability_status": "AVAILABLE-0064",
                "journey_date": "2026-11-10",
                "observed_at": "2026-11-05T14:58:05+05:30",
                "passenger_count": 1,
            },
            headers={"X-API-Key": TEST_API_KEY},
        )
        assert avail_pred.status_code == 200
        # DummyEstimator returns 0.88; verify real >=0.99 formatting via DummyEstimator(0.999)
        joblib.dump(
            {
                "model": DummyEstimator(0.9994),
                "model_version": "hgb-v3",
                "trained_at": "2026-11-05T12:00:00+00:00",
                "feature_columns": list(FEATURE_COLUMNS),
                "metrics": {"roc_auc": 0.94},
            },
            model_path,
        )
        client.post("/v1/model/reload", headers={"X-API-Key": TEST_API_KEY})
        avail_full = client.post(
            "/v1/predict/availability",
            json={
                "train_no": "04002",
                "from_station": "NZM",
                "to_station": "DDR",
                "travel_class": "2A",
                "quota": "GN",
                "availability_status": "AVAILABLE-0064",
                "journey_date": "2026-11-10",
                "observed_at": "2026-11-05T14:58:05+05:30",
                "passenger_count": 1,
            },
            headers={"X-API-Key": TEST_API_KEY},
        )
        assert avail_full.json()["prediction"] == "Available"
        assert avail_full.json()["prediction_percentage"] == 100


def test_converter_function_maps_all_upstream_display_formats() -> None:
    from app.converter import convert_prediction_fields

    assert convert_prediction_fields(0.852, raw_status="RLWL19/WL11") == {
        "confirmation_probability": 0.852,
        "prediction_percentage": 85,
        "prediction": "85% Chance",
        "confirmation_band": "VERY_HIGH",
    }
    assert convert_prediction_fields(0.291, raw_status="PQWL155/WL111") == {
        "confirmation_probability": 0.291,
        "prediction_percentage": 29,
        "prediction": "Low Chance",
        "confirmation_band": "LOW",
    }
    assert convert_prediction_fields(0.9994, raw_status="AVAILABLE-0064", passenger_count=2) == {
        "confirmation_probability": 0.9994,
        "prediction_percentage": 100,
        "prediction": "Available",
        "confirmation_band": "VERY_HIGH",
    }
    assert convert_prediction_fields(0.9994, raw_status="CNF") == {
        "confirmation_probability": 0.9994,
        "prediction_percentage": 100,
        "prediction": "Confirmed",
        "confirmation_band": "VERY_HIGH",
    }
    assert convert_prediction_fields(0.75, raw_status="REGRET") == {
        "confirmation_probability": 0.0,
        "prediction_percentage": 0,
        "prediction": "No More Booking",
        "confirmation_band": "LOW",
    }

