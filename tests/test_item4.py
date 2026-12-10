"""Roadmap item 4: the pre-registered verdict, on made-up runs (no real run is read)."""

from __future__ import annotations

import copy

import pytest

from cfb import item4
from cfb.item4 import calibration_slope, pair_problems, verdict

USABLE = {"high": -0.05, "mean": -0.12}


def p(mean, high):
    return {"mean": mean, "high": high}


def test_each_condition_decides_as_pre_registered():
    seasons = {2021: p(0.02, 0.10), 2022: p(-0.01, 0.08), 2023: p(-0.15, 0.0), 2024: p(-0.09, 0.0)}
    assert verdict(p(-0.12, -0.03), seasons)[0] == "pass"
    assert verdict(p(-0.09, -0.03), seasons)[0] == "fail"  # 1: gain short of -0.10
    assert verdict(p(-0.12, 0.00), seasons)[0] == "fail"  # 1: upper end not below 0
    assert verdict(p(-0.10, -0.01), seasons)[0] == "pass"  # exactly -0.10 counts
    assert verdict(p(-0.12, -0.03), {**seasons, 2024: p(0.0, 0.1)})[0] == "fail"  # 2: a tuning season not below 0
    assert verdict(p(-0.12, -0.03), {**seasons, 2021: p(0.05, 0.15)})[0] == "fail"  # 3: 2021's upper end at the limit
    result, lines = verdict(p(-0.12, -0.03), {**seasons, 2022: p(-0.2, None)})
    assert result == "inconclusive" and "NOT met (2022)" in lines[3]  # 4: an unusable interval
    assert verdict(p(-0.12, None), seasons)[0] == "inconclusive"


def test_calibration_slope_has_an_intercept():
    rows = [{"model_margin": m, "actual_margin": a} for m, a in ((0, 1), (10, 9), (20, 23))]
    assert calibration_slope(rows) == pytest.approx(1.1)  # (100 + 120) / 200
    assert calibration_slope(rows[:1]) is None


# ---- made-up runs ------------------------------------------------------------------------------
TEAMS = [f"T{i}" for i in range(24)]
CONFIG = {"model": {"blend": {"srs": 0.5, "elo": 0.5, "eff": 0}}, "efficiency": {"margin": "per_play"},
          "srs": {"mov_cap": 28}, "backtest": {"tune_seasons": [2023, 2024]}}


def rows(seasons, change):
    """Games where the arm's absolute error differs from the reference's by ``change(i, season)``."""
    out = {"base": [], "arm": []}
    for season in seasons:
        for i in range(240):
            home, away = TEAMS[i % 24], TEAMS[(i * 7 + 5) % 24]
            if home == away:
                away = TEAMS[(i + 1) % 24]
            err = 4.0 + (i % 9)
            common = {"game_id": season * 1000 + i, "season": season, "week": 1 + i % 14,
                      "season_type": "postseason" if i % 40 == 0 else "regular", "home": home, "away": away,
                      "actual_margin": 3 + i % 11, "line_margin": -3.0 - i % 5, "line_provider": "Bovada", "line_kind": "closing",
                      "ats_result": "W" if i % 2 else "L"}
            out["base"].append({**common, "model_error": err, "model_margin": common["actual_margin"] + err})
            arm_err = err + change(i, season)
            out["arm"].append({**common, "model_error": arm_err, "model_margin": common["actual_margin"] + arm_err})
    return out


@pytest.fixture
def fake_runs(monkeypatch):
    runs: dict[str, tuple[dict, list]] = {}

    def add(run_id, seasons, data, eff=0, commit="abc1234", **cfg_changes):
        cfg = copy.deepcopy(CONFIG)
        cfg["model"]["blend"]["eff"] = eff
        cfg["backtest"]["tune_seasons"] = list(seasons)
        for key, value in cfg_changes.items():
            section, name = key.split("__")
            cfg[section][name] = value
        summary = {"run_id": run_id, "git_commit": commit, "tune_seasons": list(seasons), "holdout_seasons": [],
                   "extra_seasons": [], "config": cfg}
        runs[run_id] = (summary, data)

    monkeypatch.setattr(item4, "load_summary", lambda run_id: runs[run_id][0])
    monkeypatch.setattr(item4, "load_rows", lambda run_id: [dict(r) for r in runs[run_id][1]])
    return add


def team_effect(i):
    """Changes that differ by team as well as by game, so the team-clustered interval is usable."""
    return 0.08 * ((i % 24) % 5 - 2) + 0.03 * (i % 4 - 1.5)


def test_a_clear_gain_passes_and_harm_in_an_earlier_season_fails(fake_runs):
    tune = rows((2023, 2024), lambda i, s: -0.5 + team_effect(i))
    good_ctx = rows((2021, 2022), lambda i, s: team_effect(i))
    bad_ctx = rows((2021, 2022), lambda i, s: 0.6 + team_effect(i) if s == 2021 else team_effect(i))
    fake_runs("rb", (2023, 2024), tune["base"])
    fake_runs("ra", (2023, 2024), tune["arm"], eff=0.5)
    fake_runs("cb", (2021, 2022), good_ctx["base"])
    fake_runs("ca", (2021, 2022), good_ctx["arm"], eff=0.5)
    fake_runs("xb", (2021, 2022), bad_ctx["base"])
    fake_runs("xa", (2021, 2022), bad_ctx["arm"], eff=0.5)
    lines = []
    assert item4.report(("rb", "ra"), ("cb", "ca"), out=lines.append) == "pass"
    assert any(line.startswith("VERDICT: PASS") for line in lines)
    assert item4.report(("rb", "ra"), ("xb", "xa"), out=lambda *_: None) == "fail"


def test_only_like_for_like_pairs_are_compared(fake_runs):
    data = rows((2023, 2024), lambda i, s: -0.5)
    fake_runs("b", (2023, 2024), data["base"])
    fake_runs("a", (2023, 2024), data["arm"], eff=0.5)
    assert pair_problems("b", "a", (2023, 2024), primary=True) == []
    fake_runs("a_cap", (2023, 2024), data["arm"], eff=0.5, srs__mov_cap=21)  # a setting outside the blend
    assert "srs.mov_cap" in " ".join(pair_problems("b", "a_cap", (2023, 2024), primary=True))
    fake_runs("a_w", (2023, 2024), data["arm"], eff=1.0)  # another weight: fine as described, not as the arm
    assert pair_problems("b", "a_w", (2023, 2024), primary=False) == []
    assert "pre-registered arm" in " ".join(pair_problems("b", "a_w", (2023, 2024), primary=True))
    fake_runs("a_code", (2023, 2024), data["arm"], eff=0.5, commit="def5678")
    assert "different code" in " ".join(pair_problems("b", "a_code", (2023, 2024), primary=True))
    other = [{**r, "actual_margin": r["actual_margin"] + 1} if r["game_id"] == 2023005 else r for r in data["arm"]]
    fake_runs("a_games", (2023, 2024), other, eff=0.5)
    assert "different games" in " ".join(pair_problems("b", "a_games", (2023, 2024), primary=True))
    moved = [{**r, "line_margin": -3.5} if r["game_id"] == 2023007 else r for r in data["arm"]]
    fake_runs("a_lines", (2023, 2024), moved, eff=0.5)
    assert "different lines" in " ".join(pair_problems("b", "a_lines", (2023, 2024), primary=True))
    fake_runs("b_eff", (2023, 2024), data["base"], eff=0.25)
    assert "must have model.blend.eff 0" in " ".join(pair_problems("b_eff", "a", (2023, 2024), primary=True))
    with pytest.raises(ValueError, match="can't be compared"):
        item4.report(("b", "a_cap"), ("b", "a"), out=lambda *_: None)
