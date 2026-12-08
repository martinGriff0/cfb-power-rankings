"""Grading logic: straight-up, against the spread, line selection, metric summaries."""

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
