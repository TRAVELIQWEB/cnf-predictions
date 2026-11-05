from datetime import date

from app.holidays import get_festival_features


def test_diwali_and_chhath_rush_windows_across_years() -> None:
    # 2026 Diwali is Nov 8; 2 days prior (Nov 6) is peak pre-Diwali outbound rush
    pre_diwali_2026 = get_festival_features(date(2026, 11, 6))
    assert pre_diwali_2026.festival_tag == "DIWALI"
    assert pre_diwali_2026.festival_rush_tier == 3
    assert pre_diwali_2026.festival_offset_days == -2

    # Chhath Puja 2026 is Nov 14 (Diwali + 6 days); Nov 13 is pre-Chhath mega rush
    pre_chhath_2026 = get_festival_features(date(2026, 11, 13))
    assert pre_chhath_2026.festival_tag == "CHHATH"
    assert pre_chhath_2026.festival_rush_tier == 3
    assert pre_chhath_2026.festival_offset_days == -1

    # Future year 2027 Diwali (Oct 29) and Chhath (Nov 4)
    diwali_2027 = get_festival_features(date(2027, 10, 28))
    assert diwali_2027.festival_tag == "DIWALI"
    assert diwali_2027.festival_rush_tier == 3

    chhath_2027 = get_festival_features(date(2027, 11, 4))
    assert chhath_2027.festival_tag == "CHHATH"
    assert chhath_2027.festival_rush_tier == 3


def test_holi_dussehra_eid_and_summer_vacation_features() -> None:
    # 2026 Holi is Mar 4; Mar 2 is pre-Holi outbound rush
    holi = get_festival_features(date(2026, 3, 2))
    assert holi.festival_tag == "HOLI"
    assert holi.festival_rush_tier == 3
    assert holi.festival_offset_days == -2

    # 2026 Dussehra is Oct 20; Oct 18 (Maha Ashtami) is Durga Puja rush
    durga_puja = get_festival_features(date(2026, 10, 18))
    assert durga_puja.festival_tag == "DUSSEHRA_DURGA_PUJA"
    assert durga_puja.festival_rush_tier == 2

    # 2026 Eid-ul-Fitr is Mar 21; Mar 19 is pre-Eid rush
    eid = get_festival_features(date(2026, 3, 19))
    assert eid.festival_tag == "EID"
    assert eid.festival_rush_tier >= 2

    # Mid-May school summer vacation peak
    summer = get_festival_features(date(2026, 5, 20))
    assert summer.is_vacation_peak == 1

    # Quiet mid-February weekday in 2026
    quiet_day = get_festival_features(date(2026, 2, 11))
    assert quiet_day.festival_tag == "NONE"
    assert quiet_day.festival_rush_tier == 0
    assert quiet_day.is_vacation_peak == 0


def test_maha_kumbh_2025_historical_tagging() -> None:
    kumbh_day = get_festival_features(date(2025, 1, 29))
    assert kumbh_day.festival_tag == "KUMBH"
    assert kumbh_day.festival_rush_tier >= 2

