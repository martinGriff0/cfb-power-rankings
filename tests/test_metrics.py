"""Grading logic: straight-up, against the spread, line selection, metric summaries."""

import shutil
from datetime import datetime, timezone

import pytest

from cfb.backtest import ats_grade, make_row
from cfb.data import Game
from cfb.experiments import parse_sweep
from cfb.lines import Line, pick_line
from cfb.metrics import group_label, line_bucket_keys, summarize

CFG = {"report": {"early_max_week": 6, "line_buckets": [3, 7, 14], "edge_thresholds": [3, 7, 10]}}


def game(home_pts, away_pts, gid=1, neutral=False):
    return Game(
        id=gid, season=2023, week=3, season_type="regular",
        start=datetime(2023, 9, 16, 19, tzinfo=timezone.utc), neutral=neutral, conference_game=True,
        home="Home U", away="Away U", home_name="Home U", away_name="Away U",
        home_conf="X", away_conf="X", home_points=home_pts, away_points=away_pts, completed=True,
    )  # fmt: skip


def line(margin):
    return Line(margin=margin, provider="Bovada", kind="closing")


def test_ats_grade():
    assert ats_grade(True, actual=8, line=7) == "W"
    assert ats_grade(True, actual=7, line=7) == "P"
    assert ats_grade(True, actual=3, line=7) == "L"
    assert ats_grade(False, actual=3, line=7) == "W"
    assert ats_grade(False, actual=10, line=7) == "L"


def test_model_more_bullish_on_home_than_the_line():
    # Home is a 7-point favorite. Model says +10, so it takes Home. Home wins by 8: covers.
    r = make_row(game(28, 20), model=10.0, srs=9.0, elo=11.0, line=line(7.0), split="tune")
    assert (r["edge"], r["ats_pick"], r["ats_result"]) == (3.0, "Home U", "W")
    assert (r["model_su"], r["line_su"]) == (1, 1)
    assert (r["model_error"], r["line_error"]) == (2.0, -1.0)


def test_model_takes_the_underdog_and_covers():
    # Home -7, model only +2: take Away +7. Home wins by 3: Away covers.
    r = make_row(game(24, 21), model=2.0, srs=2.0, elo=2.0, line=line(7.0), split="tune")
    assert (r["ats_pick"], r["ats_result"], r["model_su"]) == ("Away U", "W", 1)


def test_wrong_straight_up_pick():
    r = make_row(game(17, 24), model=3.5, srs=3.0, elo=4.0, line=line(1.0), split="tune")
    assert (r["model_pick"], r["model_su"], r["line_su"]) == ("Home U", 0, 0)
    assert r["ats_result"] == "L"


def test_push_and_missing_line():
    r = make_row(game(27, 20), model=10.0, srs=10.0, elo=10.0, line=line(7.0), split="tune")
    assert r["ats_result"] == "P"
    r = make_row(game(27, 20), model=10.0, srs=10.0, elo=10.0, line=None, split="tune")
    assert (r["ats_pick"], r["ats_result"], r["line_su"], r["edge"]) == ("", "", None, None)


def test_grades_follow_the_rounded_prediction_stored_in_the_file():
    # 6.996 is stored as 7.0, equal to the line: no ATS pick, exactly as a re-grade of the CSV says.
    r = make_row(game(30, 20), model=6.996, srs=7.0, elo=7.0, line=line(7.0), split="tune")
    assert (r["model_margin"], r["edge"], r["ats_pick"], r["ats_result"]) == (7.0, 0.0, "", "")
    # -0.004 is stored as -0.0: the straight-up pick is the home side, as -0.0 >= 0 says.
    r = make_row(game(20, 24), model=-0.004, srs=0.0, elo=0.0, line=None, split="tune")
    assert (r["model_pick"], r["model_su"]) == ("Home U", 0)


def test_pick_em_line_has_no_line_su():
    r = make_row(game(27, 20), model=1.0, srs=1.0, elo=1.0, line=line(0.0), split="tune")
    assert r["line_su"] is None and r["ats_pick"] == "Home U"


def test_pick_line_provider_priority_and_closing_preference():
    lines = [
        {"provider": "DraftKings", "spread": -3.0, "spreadOpen": -2.5},
        {"provider": "Bovada", "spread": None, "spreadOpen": -4.0},
    ]
    assert pick_line(lines, ["Bovada", "DraftKings"]) == Line(4.0, "Bovada", "opening")
    assert pick_line(lines, ["DraftKings", "Bovada"]) == Line(3.0, "DraftKings", "closing")
    assert pick_line(lines, ["DraftKings"], prefer="opening") == Line(2.5, "DraftKings", "opening")
    assert pick_line(lines, ["ESPN Bet"]) is None


def test_extra_data_never_borrows_or_invents_a_spread():
    # lines.extra_providers is [teamrankings] alone: a game without a teamrankings spread has no line,
    # even when another book has one, and it drops out of every line-based number.
    bovada_only = [{"provider": "Bovada", "spread": -3.0, "spreadOpen": -2.5}, {"provider": "teamrankings", "spread": None, "spreadOpen": None}]
    assert pick_line(bovada_only, ["teamrankings"]) is None
    assert pick_line([{"provider": "teamrankings", "spread": -7.0}], ["teamrankings"]) == Line(7.0, "teamrankings", "closing")
    # the benchmark takes closing spreads only: an opening-only entry is no line, not a stand-in
    opening_only = [{"provider": "teamrankings", "spread": None, "spreadOpen": -3.0}]
    assert pick_line(opening_only, ["teamrankings"], fallback=False) is None
    assert pick_line(opening_only, ["teamrankings"]) == Line(3.0, "teamrankings", "opening")  # 2021+ keeps its fallback
    r = make_row(game(27, 20), model=10.0, srs=10.0, elo=10.0, line=None, split="extra")
    m = summarize([r], [3])
    assert (m["n"], m["n_lined"], m["line_mae"], m["ats"]) == (1, 0, None, "0-0-0")


def test_summarize_counts_edges():
    rows = [
        make_row(game(28, 20, 1), 10.0, 0, 0, line(7.0), "tune"),  # edge 3, W
        make_row(game(24, 21, 2), -1.0, 0, 0, line(7.0), "tune"),  # edge -8, W (away)
        make_row(game(35, 0, 3), 2.0, 0, 0, line(14.0), "tune"),  # edge -12, L
        make_row(game(27, 20, 4), 8.0, 0, 0, line(7.0), "tune"),  # edge 1, P
        make_row(game(20, 27, 5), 3.0, 0, 0, None, "tune"),  # no line
    ]
    m = summarize(rows, [3, 7, 10])
    assert m["n"] == 5 and m["n_lined"] == 4
    assert m["ats"] == "2-1-1" and m["ats_pct"] == pytest.approx(2 / 3)
    assert m["ats3"] == "2-1-0" and m["ats7"] == "1-1-0" and m["ats10"] == "0-1-0"
    assert m["su_pct"] == pytest.approx(3 / 5)  # game 2 (model -1, home won) and game 5 are wrong
    assert m["model_mae"] == pytest.approx((2 + 4 + 33 + 1 + 10) / 5)


def test_line_bucket_names_and_labels():
    keys = [k for k, _, _ in line_bucket_keys([3, 7, 14])]
    assert keys == ["line_0_3", "line_3_7", "line_7_14", "line_14p"]
    assert [group_label(k, CFG) for k in keys] == ["Line <= 3", "Line 3.5-7", "Line 7.5-14", "Line > 14"]
    assert group_label("early", CFG) == "Weeks 1-6" and group_label("s2024", CFG) == "Season 2024"


def test_paired_change_team_clustered_known_answer():
    from cfb.experiments import paired_change

    # Changes in absolute error (B - A): 0, -2, -4 -> mean -2, residuals +2, 0, -2.
    # Team sums: A 2, B 2, C 0, D -2, E -2 -> squares 16; pair sums {A,B} 2, {A,C} 0, {D,E} -2 -> 8.
    # Clustered variance (16 - 8) / 3^2 -> SE sqrt(8)/3; independent SE sqrt(8 / 2 / 3).
    a = {1: {"model_error": 3.0, "home": "A", "away": "B"}, 2: {"model_error": 5.0, "home": "A", "away": "C"},
         3: {"model_error": -6.0, "home": "D", "away": "E"}}  # fmt: skip
    b = {1: {"model_error": -3.0}, 2: {"model_error": 3.0}, 3: {"model_error": 2.0}}
    p = paired_change(a, b, [1, 2, 3])
    assert p["mean"] == pytest.approx(-2.0)
    assert p["se_team"] == pytest.approx(8**0.5 / 3)
    assert p["se"] == pytest.approx((8 / 2 / 3) ** 0.5)
    assert (p["low"], p["high"]) == pytest.approx((-2 - 1.96 * 8**0.5 / 3, -2 + 1.96 * 8**0.5 / 3))


def test_paired_change_with_a_reversed_rematch_known_answer():
    from cfb.experiments import paired_change

    # Changes 4, 0, -1, 3 -> mean 1.5, residuals 2.5, -1.5, -2.5, 1.5. Games: A-B, B-A (rematch,
    # venue reversed), A-C, D-E. Team sums: A -1.5, B 1, C -2.5, D 1.5, E 1.5 -> squares 14.
    # Pair sums: {A,B} 1, {A,C} -2.5, {D,E} 1.5 -> squares 9.5. Clustered variance 4.5 / 16.
    a = {g: {"model_error": e, "home": h, "away": w} for g, e, h, w in
         ((1, 0.0, "A", "B"), (2, 0.0, "B", "A"), (3, 2.0, "A", "C"), (4, 0.0, "D", "E"))}  # fmt: skip
    b = {1: {"model_error": 4.0}, 2: {"model_error": 0.0}, 3: {"model_error": -1.0}, 4: {"model_error": 3.0}}  # |1| - |2| = -1
    p = paired_change(a, b, [1, 2, 3, 4])
    assert p["mean"] == pytest.approx(1.5)
    assert p["se_team"] == pytest.approx(4.5**0.5 / 4)
    assert p["se"] == pytest.approx((17 / 3 / 4) ** 0.5)


def test_unusable_clustered_estimate_is_reported_as_unavailable():
    from cfb.experiments import paired_change

    # One rematch with opposite residuals: every team and pair sum is 0, so the clustered estimate is 0.
    a = {1: {"model_error": 0.0, "home": "A", "away": "B"}, 2: {"model_error": 0.0, "home": "B", "away": "A"}}
    b = {1: {"model_error": 2.0}, 2: {"model_error": 0.0}}
    p = paired_change(a, b, [1, 2])
    assert p["se_team"] is None and p["low"] is None and p["high"] is None
    assert p["se"] > 0  # the independent SE is still reported, but only for reference


def paired_inputs(changes, homes, aways):
    """Run A and run B rows whose absolute errors differ by exactly ``changes`` (B minus A)."""
    base = max(0.0, -min(changes))  # 0 when every change is >= 0, so B's errors are the changes themselves
    a = {i: {"model_error": base, "home": h, "away": w} for i, (h, w) in enumerate(zip(homes, aways))}
    b = {i: {"model_error": base + c} for i, c in enumerate(changes)}
    return a, b, list(a)


# Codex review: a reversed rematch (A-B, then B-A) whose errors change by +0.10 and +0.20. The residuals
# (-0.05, +0.05) cancel in every team and pair sum, so the clustered variance is exactly zero.
ROUNDING_CASE = ([0.10, 0.20], ["A", "B"], ["B", "A"])


def test_a_clustered_variance_that_is_zero_up_to_rounding_is_inconclusive(monkeypatch):
    import cfb.experiments as ex

    a, b, ids = paired_inputs(*ROUNDING_CASE)
    p = ex.paired_change(a, b, ids)
    assert p["mean"] == pytest.approx(0.15)
    assert p["se_team"] is None and p["low"] is None and p["high"] is None
    # Floating point leaves a residue of ~1e-34; read at face value it gave a decisive verdict (the bug).
    monkeypatch.setattr(ex, "NUMERICAL_ZERO", 0.0)
    q = ex.paired_change(a, b, ids)
    assert q["se_team"] is not None and q["se_team"] < 1e-15 and q["low"] > 0


def test_compare_calls_a_rounding_level_variance_inconclusive(monkeypatch):
    import dataclasses

    import cfb.experiments as ex
    from cfb.config import load_config

    first = game(28, 20, 1)  # Home U beats Away U by 8
    rematch = dataclasses.replace(game(17, 24, 2), home="Away U", away="Home U", home_name="Away U", away_name="Home U")
    rows_a = [make_row(first, 8.0, 0, 0, line(3.0), "tune"), make_row(rematch, -7.0, 0, 0, line(3.0), "tune")]
    rows_b = [make_row(first, 8.1, 0, 0, line(3.0), "tune"), make_row(rematch, -7.2, 0, 0, line(3.0), "tune")]
    summary = {"note": "", "git_commit": "x", "timestamp": "t", "config": {}, "metrics": {}}
    monkeypatch.setattr(ex, "load_summary", lambda run: {**summary, "run_id": run})
    monkeypatch.setattr(ex, "load_rows", lambda run: rows_a if run == "A" else rows_b)
    lines = []
    ex.compare_runs("A", "B", load_config(), out=lines.append)
    text = "\n".join(lines)
    assert "Paired MAE change, tune games (2): +0.150; team-clustered SE not available" in text
    assert "-> inconclusive" in text and "likely a real" not in text


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the report page's JavaScript")
def test_report_page_paired_change_matches_the_cli():
    import json
    import subprocess

    from cfb.experiments import paired_change
    from cfb.report import TEMPLATE

    page = TEMPLATE.read_text(encoding="utf-8")
    fn = page[page.index("// BEGIN pairedChange") : page.index("// END pairedChange")]
    cases = {
        "rounding": ROUNDING_CASE,
        "clustered": ([0.0, -2.0, -4.0], ["A", "A", "D"], ["B", "C", "E"]),
        "rematch": ([4.0, 0.0, -1.0, 3.0], ["A", "B", "A", "D"], ["B", "A", "C", "E"]),
        "exact zero": ([2.0, 0.0], ["A", "B"], ["B", "A"]),
    }
    script = fn + f"\nconst cases = {json.dumps(cases)};\n" + (
        "console.log(JSON.stringify(Object.fromEntries(Object.entries(cases).map(([k, c]) => [k, pairedChange(...c)]))));"
    )
    out = subprocess.run([shutil.which("node")], input=script, capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    for name, case in cases.items():
        py = paired_change(*paired_inputs(*case))
        assert js[name]["mean"] == pytest.approx(py["mean"]) and js[name]["se"] == pytest.approx(py["se"]), name
        if py["se_team"] is None:
            assert js[name]["seTeam"] is None and js[name]["lo"] is None, name
        else:
            assert js[name]["seTeam"] == pytest.approx(py["se_team"]), name
            assert (js[name]["lo"], js[name]["hi"]) == pytest.approx((py["low"], py["high"])), name
    assert js["rounding"]["seTeam"] is None and js["clustered"]["seTeam"] == pytest.approx(8**0.5 / 3)


def test_runs_from_before_a_setting_existed_are_labeled_with_what_they_used():
    from cfb.config import flatten, load_config
    from cfb.report import config_diff

    current = flatten(load_config())
    newer = ("preseason.freeze_inputs_from_season", "preseason.capture_snapshots", "preseason.snapshot_min_coverage", "lines.extra_providers")
    lagged = {k: v for k, v in current.items() if k not in newer}  # like r050: talent 15, lag 1, cutoff on
    same_season = {k: v for k, v in lagged.items() if k not in ("preseason.talent_lag", "preseason.require_pre_kickoff_snapshot")}  # like r039
    v1 = {k: v for k, v in lagged.items() if not k.startswith("preseason.")}  # like r001-r032: no prior
    assert config_diff(lagged, [], current) == {}
    assert config_diff(same_season, [], current) == {
        "preseason.talent_lag": [0, 1, True],
        "preseason.require_pre_kickoff_snapshot": [False, True, True],
    }
    assert config_diff(v1, [], current) == {"preseason.talent_weight": [0.0, 15, True]}  # a lag means nothing with the prior off
    extra = config_diff(lagged, [2017, 2018, 2019], current)  # like r054: extra data graded against lines.providers
    assert extra == {"lines.extra_providers": [current["lines.providers"], current["lines.extra_providers"], True]}


def test_compare_shows_what_an_older_run_effectively_used(monkeypatch):
    import copy

    import cfb.experiments as ex
    from cfb.config import load_config

    cfg = load_config()
    same_season = copy.deepcopy(cfg)
    for key in ("talent_lag", "require_pre_kickoff_snapshot"):
        del same_season["preseason"][key]
    configs = {"A": same_season, "B": cfg}
    rows = [make_row(game(28, 20, 1), 3.0, 0, 0, line(1.0), "tune"), make_row(game(21, 20, 2), 3.0, 0, 0, line(1.0), "tune")]
    monkeypatch.setattr(ex, "load_summary", lambda run: {"run_id": run, "note": "", "git_commit": "x", "timestamp": "t", "config": configs[run], "metrics": {}})
    monkeypatch.setattr(ex, "load_rows", lambda run: rows)
    lines = []
    ex.compare_runs("A", "B", cfg, out=lines.append)
    text = "\n".join(lines)
    assert "0 (implied)  ->  1" in text and "False (implied)  ->  True" in text


def test_extra_data_is_its_own_split():
    from cfb.metrics import SPLIT_TITLES, compute, flatten_metrics

    rows = [make_row(game(28, 20, i), 7.0, 7.0, 7.0, line(3.0), split) for i, split in ((1, "tune"), (2, "extra"))]
    metrics = compute(rows, CFG)
    assert set(metrics) == {"tune", "extra"}
    assert "extra.all.model_mae" in flatten_metrics(metrics)
    assert "never used for decisions" in SPLIT_TITLES["extra"]


def test_extra_replay_warms_up_and_applies_the_prior_from_the_first_extra_season():
    from cfb.__main__ import extra_config
    from cfb.config import load_config

    cfg = load_config()
    xcfg = extra_config(cfg, [2017, 2018, 2019], 2016)
    assert xcfg["seasons"]["first"] == 2016 and xcfg["preseason"]["first_season"] == 2017
    assert cfg["seasons"]["first"] == 2019  # the live config is untouched


def test_compare_keeps_flip_totals_separate_by_split(monkeypatch):
    import cfb.experiments as ex
    from cfb.config import load_config

    # Game 1 (tuning): run A picked the winner, run B didn't. Game 2 (extra data): the reverse.
    rows_a = [make_row(game(28, 20, 1), 3.0, 0, 0, line(1.0), "tune"), make_row(game(28, 20, 2), -3.0, 0, 0, line(1.0), "extra")]
    rows_b = [make_row(game(28, 20, 1), -3.0, 0, 0, line(1.0), "tune"), make_row(game(28, 20, 2), 3.0, 0, 0, line(1.0), "extra")]
    summary = {"note": "", "git_commit": "x", "timestamp": "t", "config": {}, "metrics": {}}
    monkeypatch.setattr(ex, "load_summary", lambda run: {**summary, "run_id": run})
    monkeypatch.setattr(ex, "load_rows", lambda run: rows_a if run == "A" else rows_b)
    lines = []
    ex.compare_runs("A", "B", load_config(), out=lines.append)
    text = "\n".join(lines)
    assert "Net change (tune): straight-up -1" in text
    assert "Net change (extra): straight-up +1" in text  # not netted against the tuning flip


def test_parse_sweep():
    assert parse_sweep("elo.k=15,20,25") == ("elo.k", [15, 20, 25])
    assert parse_sweep("elo.k=15:30:5") == ("elo.k", [15, 20, 25, 30])
    assert parse_sweep("srs.hfa=2:3:0.5") == ("srs.hfa", [2.0, 2.5, 3.0])
    assert parse_sweep("srs.fit_hfa=true,false") == ("srs.fit_hfa", [True, False])


# ---- totals against the betting total (roadmap item 3) ------------------------------------------
def test_pick_total_follows_the_spread_rules():
    from cfb.lines import TotalLine, pick_total

    lines = [{"provider": "DraftKings", "overUnder": 51.5, "overUnderOpen": 50.0},
             {"provider": "Bovada", "overUnder": None, "overUnderOpen": 49.5}]
    assert pick_total(lines, ["Bovada", "DraftKings"]) == TotalLine(49.5, "Bovada", "opening")
    assert pick_total(lines, ["DraftKings", "Bovada"]) == TotalLine(51.5, "DraftKings", "closing")
    assert pick_total(lines, ["Bovada"], fallback=False) is None  # the benchmark never falls back
    assert pick_total(lines, ["ESPN Bet"]) is None


def total_row(home_pts, away_pts, model_total, line_total, gid=1):
    from cfb.lines import TotalLine

    tl = None if line_total is None else TotalLine(line_total, "Bovada", "closing")
    return make_row(game(home_pts, away_pts, gid), 3.0, 3.0, 3.0, line(1.0), "tune", total=model_total, total_line=tl)


def test_over_under_grading():
    r = total_row(31, 24, 58.0, 52.5)  # 55 points: model 58 says over 52.5 -> win
    assert (r["actual_total"], r["total_error"], r["line_total_error"], r["total_edge"]) == (55, 3.0, -2.5, 5.5)
    assert (r["ou_pick"], r["ou_result"]) == ("over", "W")
    assert total_row(17, 10, 58.0, 52.5)["ou_result"] == "L"  # 27 points
    under = total_row(17, 10, 41.0, 52.5)  # 27 points: model 41 says under 52.5 -> win
    assert (under["ou_pick"], under["ou_result"]) == ("under", "W")
    assert total_row(28, 24, 60.0, 52.0)["ou_result"] == "P"  # lands on the line
    no_pick = total_row(28, 24, 52.004, 52.0)  # rounded to 52.0 first: no pick, as with spreads
    assert (no_pick["total_edge"], no_pick["ou_pick"], no_pick["ou_result"]) == (0.0, "", "")
    no_line = total_row(28, 24, 55.0, None)
    assert (no_line["line_total"], no_line["ou_result"], no_line["total_error"]) == (None, "", 3.0)


def test_totals_metrics_known_answer():
    from cfb.metrics import summarize

    rows = [
        total_row(31, 24, 58.0, 52.5, 1),  # actual 55: model err +3, line err -2.5, edge 5.5, over W
        total_row(17, 10, 41.0, 52.5, 2),  # actual 27: model err +14, line err +25.5, edge -11.5, under W
        total_row(28, 24, 60.0, 52.0, 3),  # actual 52: model err +8, line err 0, edge 8, push
        total_row(35, 35, 49.0, 52.0, 4),  # actual 70: model err -21, line err -18, edge -3, under L
        total_row(14, 7, 30.0, None, 5),   # no total line: counts for model MAE only
    ]
    m = summarize(rows, [3, 7, 10])
    assert (m["total_n"], m["n_total_lined"]) == (5, 4)
    assert m["total_mae"] == pytest.approx((3 + 14 + 8 + 21 + 9) / 5)
    assert m["total_mae_lined"] == pytest.approx((3 + 14 + 8 + 21) / 4) and m["line_total_mae"] == pytest.approx((2.5 + 25.5 + 0 + 18) / 4)
    assert m["total_mae_vs_line"] == pytest.approx(11.5 - 11.5)
    assert m["total_bias_lined"] == pytest.approx((3 + 14 + 8 - 21) / 4) and m["line_total_bias"] == pytest.approx((-2.5 + 25.5 + 0 - 18) / 4)
    assert (m["ou"], m["ou_pct"]) == ("2-1-1", pytest.approx(2 / 3))
    assert (m["ou3"], m["ou7"], m["ou10"]) == ("2-1-1", "1-0-1", "1-0-0")


def test_runs_without_totals_have_no_totals_metrics():
    from cfb.metrics import summarize

    m = summarize([make_row(game(28, 20), 10.0, 10.0, 10.0, line(7.0), "tune")], [3])
    assert "n_total_lined" not in m and "ou" not in m


def test_totals_table_lists_each_season_before_the_pooled_result():
    from dataclasses import replace

    from cfb.metrics import compute, totals_table

    cfg = {"report": {"early_max_week": 6, "line_buckets": [3, 7, 14], "edge_thresholds": [3, 7, 10]}}
    rows = [total_row(31, 24, 58.0, 52.5, 1), total_row(17, 10, 41.0, 52.5, 2)]
    rows[1]["season"] = 2024
    table = totals_table(compute(rows, cfg), cfg, "tune").splitlines()
    labels = [line[:20].strip() for line in table[1:]]
    assert labels[:3] == ["Season 2023", "Season 2024", "Pooled 2023-2024"]
    assert "Spread <= 3" not in labels or labels.index("Spread <= 3") > 2  # spread-size strata come after the pool
    assert "52.5" not in table[0] and "1-0-0" in table[3]  # band cells carry their W-L-P record


# ---- the totals benchmark and the sealed holdout (Astra item 3 review) --------------------------
def test_totals_are_graded_on_bovada_closing_totals_only():
    from cfb.config import ConfigError, load_config
    from cfb.lines import TotalLine, pick_total

    for bad in (["DraftKings"], ["Bovada", "DraftKings"], []):
        with pytest.raises(ConfigError, match="total_providers"):
            load_config(overrides={"lines.total_providers": bad})
    rule = {"providers": ["Bovada"], "fallback": False}
    assert pick_total([{"provider": "Bovada", "overUnder": None, "overUnderOpen": 47.5}], rule["providers"], fallback=False) is None
    assert pick_total([{"provider": "DraftKings", "overUnder": 48.5}], rule["providers"], fallback=False) is None
    assert pick_total([{"provider": "Bovada", "overUnder": 49.0}], rule["providers"], fallback=False) == TotalLine(49.0, "Bovada", "closing")


def test_the_grading_helper_refuses_the_sealed_holdout_unless_it_is_the_holdout():
    from cfb.backtest import evaluation_rows
    from cfb.config import load_config
    from cfb.lines import TotalLine

    from .synthetic import make_league

    cfg = load_config()
    league = make_league(seasons=(2024, 2025))  # fictional games, labeled with the real seasons
    with pytest.raises(ValueError, match="sealed holdout"):
        evaluation_rows(cfg, league, {}, [2025])
    with pytest.raises(ValueError, match="sealed holdout"):
        evaluation_rows(cfg, league, {}, [2024, 2025], holdout_seasons=[])
    totals = {g.id: TotalLine(50.5, "Bovada", "closing") for g in league[2025]}
    rows = evaluation_rows(cfg, league, {}, [2025], holdout_seasons=[2025], totals=totals)
    assert rows and {r["split"] for r in rows} == {"holdout"} and all(r["line_total"] == 50.5 for r in rows)
    assert {r["season"] for r in evaluation_rows(cfg, league, {}, [2024])} == {2024}  # other seasons as before


def test_extra_data_carries_no_totals_grades():
    from cfb.metrics import compute

    cfg = {"report": {"early_max_week": 6, "line_buckets": [3, 7, 14], "edge_thresholds": [3, 7, 10]}}
    rows = [total_row(31, 24, 58.0, 52.5, 1), total_row(17, 10, 41.0, 52.5, 2)]
    for r in rows:
        r["split"] = "extra"
    metrics = compute(rows, cfg)
    assert "n_total_lined" not in metrics["extra"]["all"] and "ou" not in metrics["extra"]["all"]


# ---- like-with-like comparisons (Astra item 3 review) --------------------------------------------
def test_fingerprints_compare_like_with_like():
    from cfb.experiments import games_fingerprint, line_fingerprint

    a = [make_row(game(28, 20, 1), 3.0, 0, 0, line(0.0), "tune")]
    b = [make_row(game(28, 20, 1), 5.0, 0, 0, Line(-0.0, "Bovada", "closing"), "tune")]  # -0.0 is the same line
    assert games_fingerprint(a) == games_fingerprint(b) and line_fingerprint(a) == line_fingerprint(b)
    corrected = [make_row(game(31, 20, 1), 3.0, 0, 0, line(0.0), "tune")]  # a corrected final score
    assert games_fingerprint(corrected) != games_fingerprint(a) and line_fingerprint(corrected) != line_fingerprint(a)
    other_book = [make_row(game(28, 20, 1), 3.0, 0, 0, Line(0.0, "teamrankings", "closing"), "tune")]
    assert games_fingerprint(other_book) == games_fingerprint(a) and line_fingerprint(other_book) != line_fingerprint(a)


def _compare(monkeypatch, rows_a, rows_b, tune_a=(2023, 2024), tune_b=(2023, 2024)):
    import cfb.experiments as ex
    from cfb.config import load_config
    from cfb.metrics import compute

    cfg = load_config()
    summaries = {
        run: {"run_id": run, "note": "", "git_commit": "x", "timestamp": "t", "config": {}, "tune_seasons": list(tune),
              "metrics": compute(rows, cfg)}
        for run, rows, tune in (("A", rows_a, tune_a), ("B", rows_b, tune_b))
    }
    monkeypatch.setattr(ex, "load_summary", lambda run: summaries[run])
    monkeypatch.setattr(ex, "load_rows", lambda run: rows_a if run == "A" else rows_b)
    lines = []
    ex.compare_runs("A", "B", cfg, out=lines.append)
    return "\n".join(lines)


def test_compare_shows_each_cohort_on_its_own_when_the_games_differ(monkeypatch):
    rows_a = [make_row(game(28, 20, g), 3.0, 0, 0, line(1.0), "tune") for g in (1, 2)]
    rows_b = [make_row(game(28, 20, g), 3.0, 0, 0, line(1.0), "tune") for g in (3, 4)]
    text = _compare(monkeypatch, rows_a, rows_b, tune_b=(2021, 2022))
    assert "graded different games" in text and "Metric changes" not in text and "->" not in text.split("Each run")[-1]
    assert "configured tuning set (2023-2024): 2 games" in text
    assert "context: 2021-2022, not the configured tuning set (2023-2024): 2 games" in text


def test_compare_keeps_ats_apart_when_the_lines_differ(monkeypatch):
    rows_a = [make_row(game(28, 20, 1), 3.0, 0, 0, line(1.0), "tune"), make_row(game(24, 21, 2), 2.0, 0, 0, line(1.0), "tune")]
    rows_b = [make_row(game(28, 20, 1), 9.0, 0, 0, Line(1.0, "DraftKings", "closing"), "tune"),
              make_row(game(24, 21, 2), 0.5, 0, 0, line(1.0), "tune")]
    text = _compare(monkeypatch, rows_a, rows_b)
    assert "Metric changes" in text and "ATS columns show each run's own figure" in text
    assert "each has its own baseline" in text and "unchanged" not in text
    assert "(2 shared games, 1 with the same line)" in text  # ATS flips only on the game with the same line


def test_compare_leaves_out_games_whose_recorded_score_changed(monkeypatch):
    rows_a = [make_row(game(28, 20, g), 3.0, 0, 0, line(1.0), "tune") for g in (1, 2, 3)]
    rows_b = [make_row(game(28, 20, 1), 4.0, 0, 0, line(1.0), "tune"), make_row(game(31, 20, 2), 4.0, 0, 0, line(1.0), "tune"),
              make_row(game(28, 20, 3), 5.0, 0, 0, line(1.0), "tune")]
    text = _compare(monkeypatch, rows_a, rows_b)
    assert "graded different games (or recorded different final margins)" in text  # no metric changes
    assert "1 shared games are left out" in text and "Paired MAE change, tune games (2)" in text


def test_totals_from_cache_to_summary(tmp_path):
    """A small fictional cache, end to end: Bovada closing totals only (an opening-only Bovada total
    and another book's total stay blank), and the band edges are inclusive at exactly 3.0."""
    from cfb.backtest import evaluation_rows
    from cfb.cache import RawCache
    from cfb.config import load_config
    from cfb.lines import load_totals
    from cfb.metrics import compute

    from .synthetic import make_league

    cfg = load_config()
    league = make_league()
    games = sorted((g for g in league[2022] if g.fbs_vs_fbs and g.season_type == "regular"), key=lambda g: g.id)[:4]
    predicted = {r["game_id"]: r["model_total"] for r in evaluation_rows(cfg, league, {}, [2022])}
    quotes = [
        [{"provider": "Bovada", "overUnder": predicted[games[0].id] - 3.0}],  # edge exactly 3.0: in the 3+ band
        [{"provider": "Bovada", "overUnder": round(predicted[games[1].id] - 2.99, 2)}],  # edge 2.99: not in it
        [{"provider": "Bovada", "overUnder": None, "overUnderOpen": 50.0}],  # opening only: no total line
        [{"provider": "DraftKings", "overUnder": 50.0}],  # another book only: no total line
    ]
    cache = RawCache(tmp_path)
    records = [{"id": g.id, "season": 2022, "week": g.week, "lines": q} for g, q in zip(games, quotes)]
    cache.write(cache.week_path("lines", 2022, ("regular", 1)), {"fetched_at": "2023-01-01T00:00:00Z", "records": 4}, records)
    totals = load_totals(cache, [2022], {"providers": cfg["lines"]["total_providers"], "prefer": "closing"}, fallback=False)
    assert set(totals) == {games[0].id, games[1].id}
    rows = evaluation_rows(cfg, league, {}, [2022], totals=totals)
    edges = {r["game_id"]: r["total_edge"] for r in rows if r["line_total"] is not None}
    assert edges == {games[0].id: 3.0, games[1].id: 2.99}
    m = compute(rows, cfg)["tune"]["all"]
    assert m["n_total_lined"] == 2 and sum(int(x) for x in m["ou3"].split("-")) == 1 and m["total_n"] == len(rows)
