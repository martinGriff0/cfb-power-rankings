"""Config loading: overrides, typo protection, and the 2021 testing floor."""

import pytest

from cfb.config import ConfigError, load_config


def test_default_config_is_valid_and_grades_nothing_before_2021():
    cfg = load_config()
    bt = cfg["backtest"]
    assert bt["oldest_season"] == 2021
    assert min(bt["tune_seasons"] + bt["holdout_seasons"]) >= 2021


def test_decisions_never_use_seasons_before_the_oldest_season():
    with pytest.raises(ConfigError, match="oldest_season"):
        load_config(overrides={"backtest.tune_seasons": [2019, 2023]})
    with pytest.raises(ConfigError, match="oldest_season"):
        load_config(overrides={"backtest.holdout_seasons": [2019]})


def test_2020_is_never_graded_in_any_column():
    with pytest.raises(ConfigError, match="never_grade"):
        load_config(overrides={"backtest.tune_seasons": [2020, 2023]})
    with pytest.raises(ConfigError, match="never_grade"):
        load_config(overrides={"backtest.extra_seasons": [2019, 2020]})


def test_season_rules_hold_under_any_override():
    # Clearing never_grade can't let 2020 back in.
    with pytest.raises(ConfigError, match="never_grade must keep"):
        load_config(overrides={"backtest.never_grade": []})
    # The decision floor can't be switched off, so tuning and extra data can't be made to share a season.
    for floor in (None, "2021", True):
        with pytest.raises(ConfigError, match="oldest_season must be a season year"):
            load_config(overrides={"backtest.oldest_season": floor, "backtest.extra_seasons": [2023]})
    with pytest.raises(ConfigError, match="extra_seasons \\[2023\\] must be before"):
        load_config(overrides={"backtest.extra_seasons": [2019, 2023]})
    # Every graded season belongs to one column.
    with pytest.raises(ConfigError, match="both backtest.tune_seasons and backtest.holdout_seasons"):
        load_config(overrides={"backtest.holdout_seasons": [2024]})
    with pytest.raises(ConfigError, match="tune_seasons must be a list"):
        load_config(overrides={"backtest.tune_seasons": 2023})


def test_extra_data_lines_come_from_their_own_provider_list():
    cfg = load_config()
    assert cfg["lines"]["extra_providers"] == ["teamrankings"]
    assert cfg["lines"]["providers"][0] == "Bovada"  # 2021+ provider order unchanged
    with pytest.raises(ConfigError, match="extra_providers"):
        load_config(overrides={"lines.extra_providers": "teamrankings"})


def test_extra_data_is_pre_2021_and_has_a_warm_up_season():
    cfg = load_config()
    assert all(s < cfg["backtest"]["oldest_season"] for s in cfg["backtest"]["extra_seasons"])
    assert cfg["backtest"]["extra_warmup_from"] < min(cfg["backtest"]["extra_seasons"])
    with pytest.raises(ConfigError, match="extra_seasons"):
        load_config(overrides={"backtest.extra_seasons": [2019, 2021]})
    with pytest.raises(ConfigError, match="extra_warmup_from"):
        load_config(overrides={"backtest.extra_warmup_from": 2017})


def test_settings_have_strict_types():
    for bad in (0.9, True, "1"):
        with pytest.raises(ConfigError, match="talent_lag"):
            load_config(overrides={"preseason.talent_lag": bad})
    with pytest.raises(ConfigError, match="require_pre_kickoff_snapshot"):
        load_config(overrides={"preseason.require_pre_kickoff_snapshot": "false"})  # would read as True
    for bad in (0, 1.5, True):
        with pytest.raises(ConfigError, match="snapshot_min_coverage"):
            load_config(overrides={"preseason.snapshot_min_coverage": bad})


def test_seasons_before_2021_may_still_warm_up_the_ratings():
    cfg = load_config(overrides={"backtest.tune_seasons": [2021, 2022]})
    assert cfg["seasons"]["first"] < cfg["backtest"]["oldest_season"] <= min(cfg["backtest"]["tune_seasons"])


def test_invalid_preseason_settings_are_refused():
    with pytest.raises(ConfigError, match="returning_metric"):
        load_config(overrides={"preseason.returning_metric": "usge"})  # a typo used to mean "everyone average"
    with pytest.raises(ConfigError, match="talent_lag"):
        load_config(overrides={"preseason.talent_lag": 2})


def test_unknown_keys_are_rejected():
    with pytest.raises(ConfigError, match="unknown config key"):
        load_config(overrides={"elo.K": 30})
