from datetime import date, datetime, timezone

import pytest

from app.features import make_feature_row, normalize_quota, parse_current_status


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("GNWL 12", ("GNWL", 12)),
        ("RLWL/5", ("RLWL", 5)),
        ("GNWL/4/WL", ("GNWL", 4)),
        ("GNWL/4/WL/B2/15", ("GNWL", 4)),
        ("GNWL/18/WL 12", ("GNWL", 12)),
        ("RLWL48/WL39", ("RLWL", 39)),
        ("PQWL155/WL111", ("PQWL", 111)),
        ("GNWL230/WL85", ("GNWL", 85)),
        ("RAC 12/RAC 8", ("RAC", 8)),
        ("RAC/14/RAC 6", ("RAC", 6)),
        ("CNF/B2/15/SU", ("CNF", 0)),
        ("RAC 3", ("RAC", 3)),
        ("CNF", ("CNF", 0)),
        ("CONFIRMED", ("CNF", 0)),
        ("AVAILABLE 5", ("AVAILABLE", 5)),
        ("AVAILABLE-0064", ("AVAILABLE", 64)),
        ("AVAILABLE-0250", ("AVAILABLE", 250)),
        ("CURR_AVBL 12", ("AVAILABLE", 12)),
    ],
)
def test_parse_current_status(raw: str, expected: tuple[str, int]) -> None:
    assert parse_current_status(raw) == expected


def test_rejects_unrecognized_status() -> None:
    with pytest.raises(ValueError, match="current_status"):
        parse_current_status("unknown")


def test_normalizes_quota_aliases_and_generic_wl() -> None:
    assert normalize_quota("general") == "GN"
    assert normalize_quota("tatkal") == "TQ"
    assert normalize_quota("ladies") == "LD"

    gn_row = make_feature_row(
        train_no="12345",
        from_station="NDLS",
        to_station="HWH",
        travel_class="3A",
        quota="GENERAL",
        current_status="WL 15",
        journey_date=date(2026, 11, 10),
        observed_at=datetime(2026, 11, 4, 10, 0, tzinfo=timezone.utc),
        passenger_count=2,
    )
    assert gn_row["quota"] == "GN"
    assert gn_row["status_type"] == "GNWL"
    assert gn_row["status_number"] == 15

    tq_row = make_feature_row(
        train_no="12345",
        from_station="NDLS",
        to_station="HWH",
        travel_class="3A",
        quota="TATKAL",
        current_status="WL 8",
        journey_date=date(2026, 11, 5),
        observed_at=datetime(2026, 11, 4, 10, 0, tzinfo=timezone.utc),
        passenger_count=1,
    )
    assert tq_row["quota"] == "TQ"
    assert tq_row["status_type"] == "TQWL"
    assert tq_row["status_number"] == 8


def test_builds_features_using_railway_local_date() -> None:
    row = make_feature_row(
        train_no="12345",
        from_station="ndls",
        to_station="hwh",
        travel_class="3a",
        quota="gn",
        current_status="GNWL 12",
        journey_date=date(2026, 11, 10),
        observed_at=datetime(2026, 11, 4, 20, 0, tzinfo=timezone.utc),
        passenger_count=2,
    )

    assert row["days_to_departure"] == 5
    assert row["from_station"] == "NDLS"
    assert row["status_type"] == "GNWL"
    assert row["status_number"] == 12
    assert row["passenger_count"] == 2


def test_rejects_journey_before_observation_date() -> None:
    with pytest.raises(ValueError, match="journey_date"):
        make_feature_row(
            train_no="12345",
            from_station="NDLS",
            to_station="HWH",
            travel_class="3A",
            quota="GN",
            current_status="WL 2",
            journey_date=date(2026, 11, 3),
            observed_at=datetime(2026, 11, 4, tzinfo=timezone.utc),
            passenger_count=1,
        )
