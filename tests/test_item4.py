"""Roadmap item 4: the pre-registered verdict, on made-up runs (no real run is read)."""

from __future__ import annotations

import copy
import math
from datetime import datetime, timezone

import pytest

from cfb import item4
from cfb.data import Game
from cfb.experiments import paired_change
from cfb.item4 import IncompleteInput, exact_change, row_text, summary_problems, upper_below, verdict


def independent(ref: float, arms: list[float]) -> tuple[dict, dict, list]:
    """One game per pair of teams that never meet again: the clustered interval is the plain one."""
    ids = list(range(len(arms)))
    def row(err, i):  # a final margin of 0, so the prediction is the error
        return {"model_error": err, "model_margin": err, "actual_margin": 0, "home": f"H{i}", "away": f"A{i}"}

    base = {i: row(ref, i) for i in ids}
    arm = {i: row(arms[i], i) for i in ids}
    return base, arm, ids


# ---- the registered limits, through the real arithmetic (Astra's build review, finding 1) ---------------
def test_an_exact_gain_of_010_counts_as_met():
    c = exact_change(*independent(1.00, [0.91, 0.89, 0.91, 0.89]))
    assert c["total"] == -40 and c["n"] == 4 and c["total"] <= item4.GAIN_CENTS * c["n"]  # float: -0.09999999999999998


def test_an_upper_end_exactly_at_0_or_015_is_not_below_it():
    at_zero = exact_change(*independent(10.00, [9.01, 10.01, 9.01, 10.01]))  # float upper end: -2.2e-16
    assert at_zero["usable"] and not upper_below(at_zero, 0)
    at_harm = exact_change(*independent(0.90, [0.06, 1.06, 0.06, 1.06]))  # float upper end: 0.14999999999999997
    assert at_harm["usable"] and not upper_below(at_harm, item4.HARM_CENTS)
    one_cent_better = exact_change(*independent(0.90, [0.05, 1.06, 0.06, 1.06]))
    assert upper_below(one_cent_better, item4.HARM_CENTS)


def test_exact_and_float_paired_changes_agree_on_ordinary_data():
    base, arm, ids = {}, {}, []
    for i in range(300):
        h, a = f"T{i % 23}", f"T{(i * 7 + 3) % 23}"
        if h == a:
            a = f"T{(i + 1) % 23}"
        e_b = round(((i * 37) % 41 - 20) / 3, 2)
        e_a = round(e_b * 0.9 + ((i * 13) % 7 - 3) / 10, 2)
        base[i] = {"model_error": e_b, "model_margin": e_b + 3, "actual_margin": 3, "home": h, "away": a}
        arm[i] = {"model_error": e_a, "model_margin": round(e_a + 3, 2), "actual_margin": 3, "home": h, "away": a}
        ids.append(i)
    exact, floating = exact_change(base, arm, ids), paired_change(base, arm, ids)
    for k in ("mean", "se_team", "low", "high"):
        assert exact[k] == pytest.approx(floating[k], rel=1e-9, abs=1e-12)


def make(n: int, mean_cents: float, se_cents: float) -> dict:
    total = round(mean_cents * n)
    big_n = round((se_cents * n * n) ** 2)
    se = math.sqrt(big_n) / (n * n) / 100
    mean = total / n / 100
    return {"n": n, "total": total, "big_n": big_n, "usable": True, "mean": mean, "se_team": se, "low": mean - 1.96 * se, "high": mean + 1.96 * se}


def test_each_condition_decides_as_pre_registered():
    seasons = {2021: make(800, 2, 5), 2022: make(800, -1, 4), 2023: make(800, -15, 6), 2024: make(800, -9, 6)}
    assert verdict(make(1600, -12, 4), seasons)[0] == "pass"
    assert verdict(make(1600, -9, 4), seasons)[0] == "fail"  # 1: short of -0.10
    assert verdict(make(1600, -12, 7), seasons)[0] == "fail"  # 1: upper end not below 0
    assert verdict(make(1600, -12, 4), {**seasons, 2024: make(800, 0, 6)})[0] == "fail"  # 2: 2024 not below 0
    assert verdict(make(1600, -12, 4), {**seasons, 2021: make(800, 6, 5)})[0] == "fail"  # 3: 2021 upper end 0.158
    unusable = {**make(800, -1, 4), "usable": False, "se_team": None, "low": None, "high": None}
    result, lines = verdict(make(1600, -12, 4), {**seasons, 2022: unusable})
    assert result == "inconclusive" and "NOT met (2022)" in lines[3]


def test_undefined_described_numbers_print_as_unavailable():
    empty = item4.describe({}, {}, [])
    assert "no games" in row_text("postseason 2021-22", empty)
    one = item4.describe({1: {"model_error": 3.0, "model_margin": 10.0, "actual_margin": 7, "home": "A", "away": "B"}},
                         {1: {"model_error": 2.0, "model_margin": 9.0, "actual_margin": 7, "home": "A", "away": "B"}}, [1])
    text = row_text("one game", one)
    assert "calibration unavailable -> unavailable" in text and "unusable" in text


# ---- which runs may be judged (finding 2, 3) ---------------------------------------------------------
LIVE_CFG = {"seasons": {"first": 2019}, "data": {"raw_dir": "data/raw"},
            "model": {"blend": {"srs": 0.5, "elo": 0.5, "eff": 0}}, "efficiency": {"margin": "per_play"},
            "srs": {"mov_cap": 28}, "backtest": {"tune_seasons": [2023, 2024], "include_fcs_games": False}}


def cfg_for(seasons, **changes):
    cfg = copy.deepcopy(LIVE_CFG)
    cfg["backtest"]["tune_seasons"] = list(seasons)
    for dotted, value in changes.items():
        section, *rest = dotted.split("__")
        node = cfg[section]
        for part in rest[:-1]:
            node = node[part]
        node[rest[-1]] = value
    return cfg


def rows(seasons, change):
    out = {"base": [], "arm": []}
    for season in seasons:
        for i in range(240):
            home, away = f"T{i % 24}", f"T{(i * 7 + 5) % 24}"
            if home == away:
                away = f"T{(i + 1) % 24}"
            err = 4.0 + (i % 9)
            common = {"game_id": season * 1000 + i, "season": season, "week": 1 + i % 14,
                      "season_type": "postseason" if i % 40 == 0 else "regular", "home": home, "away": away,
                      "actual_margin": 3 + i % 11, "line_margin": -3.0 - i % 5, "line_provider": "Bovada", "line_kind": "closing",
                      "ats_result": "W" if i % 2 else "L"}
            out["base"].append({**common, "model_error": err, "model_margin": common["actual_margin"] + err})
            arm_err = round(err + change(i, season), 2)
            out["arm"].append({**common, "model_error": arm_err, "model_margin": common["actual_margin"] + arm_err})
    return out


def team_effect(i):
    return round(0.08 * ((i % 24) % 5 - 2) + 0.03 * (i % 4 - 1.5), 2)


def schedule(data_rows):
    out = {}
    for r in data_rows:
        out[r["game_id"]] = Game(
            id=r["game_id"], season=r["season"], week=r["week"], season_type=r["season_type"],
            start=datetime(r["season"], 9, 1, tzinfo=timezone.utc), neutral=False, conference_game=False,
            home=r["home"], away=r["away"], home_name=r["home"], away_name=r["away"], home_conf="X", away_conf="X",
            home_points=20 + r["actual_margin"], away_points=20, completed=True)
    return out


@pytest.fixture
def fake(monkeypatch):
    runs: dict[str, tuple[dict, list]] = {}
    reads: list[str] = []

    def add(run_id, seasons, data, commit="abc1234", holdout=(), **cfg_changes):
        summary = {"run_id": run_id, "git_commit": commit, "tune_seasons": list(seasons), "holdout_seasons": list(holdout),
                   "extra_seasons": [], "config": cfg_for(seasons, **cfg_changes)}
        runs[run_id] = (summary, data)

    def load_rows(run_id):
        reads.append(run_id)
        return [dict(r) for r in runs[run_id][1]]

    monkeypatch.setattr(item4, "load_summary", lambda run_id: runs[run_id][0])
    monkeypatch.setattr(item4, "load_rows", load_rows)
    monkeypatch.setattr(item4, "load_config", lambda: copy.deepcopy(LIVE_CFG))
    monkeypatch.setattr(item4, "expected_games", lambda cfg, seasons: {k: v for k, v in schedule(
        [r for rid, (s, data) in runs.items() if tuple(s["tune_seasons"]) == tuple(seasons) for r in data]).items()})
    add.reads = reads
    return add


def standard(fake, tune_change=lambda i, s: -0.5 + team_effect(i), ctx_change=lambda i, s: team_effect(i)):
    t, c = rows((2023, 2024), tune_change), rows((2021, 2022), ctx_change)
    fake("rb", (2023, 2024), t["base"])
    fake("ra", (2023, 2024), t["arm"], model__blend__eff=0.5)
    fake("cb", (2021, 2022), c["base"])
    fake("ca", (2021, 2022), c["arm"], model__blend__eff=0.5)


def test_a_clear_gain_passes_and_harm_in_an_earlier_season_fails(fake):
    standard(fake)
    lines = []
    assert item4.report(("rb", "ra"), ("cb", "ca"), out=lines.append) == "pass"
    assert lines[-1] == "VERDICT: PASS" and any("(retrospective)" in line for line in lines)
    standard(fake, ctx_change=lambda i, s: round(0.6 + team_effect(i), 2) if s == 2021 else team_effect(i))
    assert item4.report(("rb", "ra"), ("cb", "ca"), out=lambda *_: None) == "fail"


def test_only_todays_model_against_the_pre_registered_arm_at_one_clean_commit(fake):
    standard(fake)
    live = item4.flatten(LIVE_CFG)
    assert summary_problems(("rb", "ra"), ("cb", "ca"), [], live) == []
    t = rows((2021, 2022), lambda i, s: team_effect(i))
    cases = {
        "commit across cohorts": dict(run=("ca", (2021, 2022), t["arm"]), kw={"model__blend__eff": 0.5, "commit": "def5678"}),
        "dirty commit": dict(run=("ca", (2021, 2022), t["arm"]), kw={"model__blend__eff": 0.5, "commit": "abc1234-dirty"}),
        "reference with Elo off": dict(run=("cb", (2021, 2022), t["base"]), kw={"model__blend__elo": 0}),
        "another weight as the arm": dict(run=("ca", (2021, 2022), t["arm"]), kw={"model__blend__eff": 1.0}),
        "holdout run": dict(run=("ca", (2021, 2022), t["arm"]), kw={"model__blend__eff": 0.5, "holdout": (2025,)}),
    }
    for name, case in cases.items():
        standard(fake)
        fake(*case["run"], **case["kw"])
        assert summary_problems(("rb", "ra"), ("cb", "ca"), [], live), name
    standard(fake)  # an unregistered change shared by both runs of a pair
    fake("cb", (2021, 2022), t["base"], backtest__include_fcs_games=True)
    fake("ca", (2021, 2022), t["arm"], backtest__include_fcs_games=True, model__blend__eff=0.5)
    assert any("include_fcs_games" in p for p in summary_problems(("rb", "ra"), ("cb", "ca"), [], live))
    standard(fake)  # described runs may change blend and efficiency settings only
    fake("d1", (2023, 2024), t["arm"], model__blend__eff=1.0, efficiency__margin="total")
    fake("d2", (2023, 2024), t["arm"], srs__mov_cap=21)
    problems = summary_problems(("rb", "ra"), ("cb", "ca"), ["d1", "d2"], live)
    assert len(problems) == 1 and "described d2" in problems[0]


def test_a_run_that_cant_be_judged_is_refused_before_its_games_are_read(fake):
    standard(fake)
    t = rows((2021, 2022), lambda i, s: team_effect(i))
    fake("ca", (2021, 2022), t["arm"], model__blend__eff=0.5, holdout=(2025,))
    with pytest.raises(IncompleteInput, match="holdout"):
        item4.report(("rb", "ra"), ("cb", "ca"), out=lambda *_: None)
    assert fake.reads == []  # no per-game file was opened


def test_rows_must_be_exactly_the_cohorts_games(fake):
    standard(fake)
    t = rows((2023, 2024), lambda i, s: -0.5 + team_effect(i))
    short = t["arm"][:-1]
    fake("ra", (2023, 2024), short, model__blend__eff=0.5)
    with pytest.raises(IncompleteInput, match="exactly the cohort's games"):
        item4.report(("rb", "ra"), ("cb", "ca"), out=lambda *_: None)
    standard(fake)
    swapped = [{**r, "home": r["away"], "away": r["home"]} if r["game_id"] == 2023007 else r for r in t["arm"]]
    fake("ra", (2023, 2024), swapped, model__blend__eff=0.5)
    with pytest.raises(IncompleteInput, match="doesn't match the schedule"):
        item4.report(("rb", "ra"), ("cb", "ca"), out=lambda *_: None)
    standard(fake)
    moved = [{**r, "line_margin": -9.5} if r["game_id"] == 2023007 else r for r in t["arm"]]
    fake("ra", (2023, 2024), moved, model__blend__eff=0.5)
    with pytest.raises(IncompleteInput, match="different lines"):
        item4.report(("rb", "ra"), ("cb", "ca"), out=lambda *_: None)


def test_calibration_slope_has_an_intercept():
    rows_ = [{"model_margin": m, "actual_margin": a} for m, a in ((0, 1), (10, 9), (20, 23))]
    assert item4.calibration_slope(rows_) == pytest.approx(1.1)  # (100 + 120) / 200
    assert item4.calibration_slope(rows_[:1]) is None


# ---- Astra's re-check: the verdict judges predictions, not a second column ----------------------------
def test_identical_predictions_cannot_pass_on_stale_stored_errors(fake):
    standard(fake)
    t = rows((2023, 2024), lambda i, s: -0.5 + team_effect(i))
    stale = [{**arm, "model_margin": base["model_margin"]} for base, arm in zip(t["base"], t["arm"])]  # errors left as they were
    fake("ra", (2023, 2024), stale, model__blend__eff=0.5)
    with pytest.raises(IncompleteInput, match="stored error disagrees"):
        item4.report(("rb", "ra"), ("cb", "ca"), out=lambda *_: None)
    same = [dict(base) for base in t["base"]]  # identical predictions with consistent errors: no change, never a pass
    fake("ra", (2023, 2024), same, model__blend__eff=0.5)
    lines = []
    assert item4.report(("rb", "ra"), ("cb", "ca"), out=lines.append) == "inconclusive"  # zero spread: no usable interval
    assert any("1. pooled 2023-24: change +0.000" in line for line in lines)


def test_a_prediction_that_isnt_two_decimal_is_refused(fake):
    standard(fake)
    t = rows((2023, 2024), lambda i, s: -0.5 + team_effect(i))
    odd = [{**r, "model_margin": r["model_margin"] + 0.001} if r["game_id"] == 2023011 else r for r in t["arm"]]
    fake("ra", (2023, 2024), odd, model__blend__eff=0.5)
    with pytest.raises(IncompleteInput, match="two-decimal prediction"):
        item4.report(("rb", "ra"), ("cb", "ca"), out=lambda *_: None)


def test_a_shared_dirty_or_unknown_commit_is_refused(fake):
    live = item4.flatten(LIVE_CFG)
    for commit in ("abc1234-dirty", "unknown"):
        t, c = rows((2023, 2024), lambda i, s: -0.5), rows((2021, 2022), lambda i, s: 0.0)
        fake("rb", (2023, 2024), t["base"], commit=commit)
        fake("ra", (2023, 2024), t["arm"], model__blend__eff=0.5, commit=commit)
        fake("cb", (2021, 2022), c["base"], commit=commit)
        fake("ca", (2021, 2022), c["arm"], model__blend__eff=0.5, commit=commit)
        assert any("one clean commit" in p for p in summary_problems(("rb", "ra"), ("cb", "ca"), [], live)), commit
