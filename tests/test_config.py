"""Config loading: overrides, typo protection, and the 2021 testing floor."""

import pytest

from cfb.config import CONFIG_PATH, ConfigError, load_config


def test_default_config_is_valid_and_grades_nothing_before_2021():
    cfg = load_config()
    bt = cfg["backtest"]
    assert bt["oldest_season"] == 2021
    assert min(bt["tune_seasons"] + bt["holdout_seasons"]) >= 2021


def test_decisions_never_use_seasons_before_the_oldest_season():
    with pytest.raises(ConfigError, match="oldest_season"):
        load_config(overrides={"backtest.tune_seasons": [2019, 2023]})
    with pytest.raises(ConfigError, match="oldest_season"):
        load_config(overrides={"backtest.holdout_seasons": [2019, 2025]})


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
        load_config(overrides={"backtest.holdout_seasons": [2024, 2025]})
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


def test_the_2025_holdout_is_sealed_against_set_sweeps_and_config_files(tmp_path):
    from cfb.__main__ import main

    with pytest.raises(ConfigError, match=r"holdout_seasons must keep \[2025\]"):
        load_config(overrides={"backtest.holdout_seasons": [], "backtest.tune_seasons": [2025]})
    # a custom --config file can't unseal it either
    text = CONFIG_PATH.read_text(encoding="utf-8")
    custom = tmp_path / "custom.yaml"
    custom.write_text(text.replace("holdout_seasons: [2025]", "holdout_seasons: []").replace("tune_seasons: [2023, 2024]", "tune_seasons: [2024, 2025]"), encoding="utf-8")
    assert "holdout_seasons: []" in custom.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="holdout_seasons must keep"):
        load_config(custom)
    # sweeps of backtest.* settings are refused before anything runs (no data, no API)
    assert main(["backtest", "--sweep", "backtest.oldest_season=2022,2023"]) == 2


def test_the_decision_floor_can_rise_but_never_fall_below_2021():
    with pytest.raises(ConfigError, match="can't be before 2021"):
        load_config(overrides={"backtest.oldest_season": 2017, "backtest.extra_seasons": [], "backtest.tune_seasons": [2019, 2023]})
    with pytest.raises(ConfigError, match="must be before 2021"):
        load_config(overrides={"backtest.oldest_season": 2022, "backtest.tune_seasons": [2023, 2024], "backtest.extra_seasons": [2019, 2021]})
    assert load_config(overrides={"backtest.oldest_season": 2022, "backtest.tune_seasons": [2023, 2024]})["backtest"]["oldest_season"] == 2022


def test_the_benchmark_lines_are_teamrankings_closing_only():
    for bad in (["Bovada"], [], None):
        with pytest.raises(ConfigError, match="extra_providers"):
            load_config(overrides={"lines.extra_providers": bad})


def test_an_older_config_file_gets_the_newer_defaults(tmp_path):
    from cfb.config import ADDED_DEFAULTS
    from cfb.engine import Engine

    lines = CONFIG_PATH.read_text(encoding="utf-8").splitlines()
    added = [k.split(".")[1] + ":" for k in ADDED_DEFAULTS]
    older = tmp_path / "older.yaml"
    older.write_text("\n".join(line for line in lines if not line.strip().startswith(tuple(added))), encoding="utf-8")
    cfg = load_config(older)
    assert {k: cfg[k.split(".")[0]][k.split(".")[1]] for k in ADDED_DEFAULTS} == ADDED_DEFAULTS
    Engine(cfg)  # used to raise KeyError: 'points_per_team'


def test_null_and_non_finite_numbers_are_refused():
    for key in ("srs.points_per_team", "srs.total_prior_games", "srs.points_prior_games", "srs.total_season_regression"):
        for bad in (None, float("nan"), float("inf")):
            with pytest.raises(ConfigError):
                load_config(overrides={key: bad})
    with pytest.raises(ConfigError, match="elo.k must be a finite number"):
        load_config(overrides={"elo.k": float("nan")})
