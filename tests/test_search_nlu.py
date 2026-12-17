from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from app.model_store import ModelStore
from app.search_recommender import build_smart_recommendations
from app.search_store import SearchModelStore


SEARCH_MODEL_FILE = Path(__file__).resolve().parents[1] / "models" / "search_nlu_model.joblib"
CONFIRM_MODEL_FILE = Path(__file__).resolve().parents[1] / "models" / "confirmation_model.joblib"


@pytest.mark.skipif(not SEARCH_MODEL_FILE.is_file(), reason="search_nlu_model.joblib not trained yet")
class TestTrainedSearchNLU:
    @classmethod
    def setup_class(cls) -> None:
        cls.store = SearchModelStore(SEARCH_MODEL_FILE)
        cls.store.load()
        assert cls.store.ready

    def test_english_typo_prompt(self) -> None:
        res = self.store.parse("delhi to mumbai train for towmrow")
        assert res["fromStationCode"] == "NDLS"
        assert res["toStationCode"] == "MMCT"
        assert res["dateExplicit"] is True
        assert res["confidence"] >= 0.72
        assert len(res["nearbyFromStations"]) > 0
        assert len(res["nearbyToStations"]) > 0
        assert len(res["corridorHubs"]) > 0

    def test_hinglish_only_sleeper_and_confirmed_typo(self) -> None:
        res = self.store.parse(
            "delhi se jaipur train only sleeper and only confiremed kal ki"
        )
        assert res["fromStationCode"] == "NDLS"
        assert res["toStationCode"] == "JP"
        assert res["travelClasses"] == ["SL"]
        assert res["onlyAvailable"] is True
        assert res["dateExplicit"] is True
        assert res["language"] == "hinglish"
        assert res["confidence"] >= 0.72

    def test_hindi_devanagari_prompt(self) -> None:
        res = self.store.parse("दिल्ली से जयपुर कल स्लीपर सिर्फ कन्फर्म ट्रेन")
        assert res["fromStationCode"] == "NDLS"
        assert res["toStationCode"] == "JP"
        assert res["travelClasses"] == ["SL"]
        assert res["onlyAvailable"] is True
        assert res["language"] == "hi"
        assert res["confidence"] >= 0.72

    def test_inverted_hinglish_word_order(self) -> None:
        res = self.store.parse("mumbai jana hai dilli se parso 3ac tatkal")
        assert res["fromStationCode"] == "NDLS"
        assert res["toStationCode"] == "MMCT"
        assert res["travelClasses"] == ["3A"]
        assert res["quota"] == "TQ"
        assert res["confidence"] >= 0.72

    def test_station_typos_fuzzy_matching(self) -> None:
        res = self.store.parse("jaipr se mubai kal sl")
        assert res["fromStationCode"] == "JP"
        assert res["toStationCode"] == "MMCT"
        assert res["travelClasses"] == ["SL"]

    def test_nearby_and_connecting_recommender(self) -> None:
        model_store = ModelStore(CONFIRM_MODEL_FILE)
        if CONFIRM_MODEL_FILE.is_file():
            model_store.load()

        rec = build_smart_recommendations(
            from_station="NDLS",
            to_station="JP",
            journey_date=date(2026, 12, 20),
            quota="GN",
            passenger_count=1,
            language="hinglish",
            direct_candidates=[
                {
                    "trainNumber": "12916",
                    "trainName": "ASHRAM EXPRESS",
                    "fromStation": "NDLS",
                    "toStation": "JP",
                    "travelClass": "SL",
                    "status": "GNWL 65",
                    "departureTime": "15:20",
                    "arrivalTime": "20:20",
                    "duration": "05:00",
                    "fare": 245,
                }
            ],
            nearby_candidates=[
                {
                    "trainNumber": "12916",
                    "trainName": "ASHRAM EXPRESS",
                    "fromStation": "DEC",
                    "toStation": "JP",
                    "travelClass": "SL",
                    "status": "AVAILABLE-0014",
                    "departureTime": "15:52",
                    "arrivalTime": "20:20",
                    "duration": "04:28",
                    "fare": 235,
                    "distanceKm": 11.4,
                    "nearbySide": "FROM",
                }
            ],
            connecting_leg1_candidates=[
                {
                    "trainNumber": "12015",
                    "trainName": "AJMER SHATABDI",
                    "fromStation": "NDLS",
                    "toStation": "AWR",
                    "travelClass": "CC",
                    "status": "AVAILABLE-0022",
                    "departureTime": "06:10",
                    "arrivalTime": "08:40",
                    "duration": "02:30",
                    "fare": 520,
                    "hubStationName": "Alwar Junction",
                }
            ],
            connecting_leg2_candidates=[
                {
                    "trainNumber": "14716",
                    "trainName": "AWR JP EXP",
                    "fromStation": "AWR",
                    "toStation": "JP",
                    "travelClass": "SL",
                    "status": "AVAILABLE-0040",
                    "departureTime": "09:55",
                    "arrivalTime": "12:15",
                    "duration": "02:20",
                    "fare": 175,
                    "hubStationName": "Alwar Junction",
                }
            ],
            model_store=model_store if model_store.ready else None,
        )
        assert len(rec["nearbyOptions"]) == 1
        assert rec["nearbyOptions"][0]["fromStation"] == "DEC"
        assert rec["nearbyOptions"][0]["statusCategory"] == "AVAILABLE"
        assert len(rec["connectingOptions"]) == 1
        assert rec["connectingOptions"][0]["hubStation"] == "AWR"
        assert rec["connectingOptions"][0]["bothAvailable"] is True
        assert rec["connectingOptions"][0]["transferWaitMinutes"] == 75
        assert rec["advice"] and "DEC" in rec["advice"] and "AWR" in rec["advice"]
