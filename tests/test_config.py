"""Config loading: overrides, typo protection, and the 2021 testing floor."""

import pytest

from cfb.config import ConfigError, load_config


def test_default_config_is_valid_and_grades_nothing_before_2021():
    cfg = load_config()
    bt = cfg["backtest"]
    assert bt["oldest_season"] == 2021
    assert min(bt["tune_seasons"] + bt["holdout_seasons"]) >= 2021


def test_grading_a_season_before_the_oldest_season_is_refused():
    with pytest.raises(ConfigError, match="oldest_season"):
        load_config(overrides={"backtest.tune_seasons": [2020, 2023]})
    with pytest.raises(ConfigError, match="oldest_season"):
        load_config(overrides={"backtest.holdout_seasons": [2019]})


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
