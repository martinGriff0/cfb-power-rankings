"""Offense/defense ratings and predicted totals (roadmap item 2).

The acceptance test: under the config that was live on 2026-12-08, every SRS margin, blended spread
prediction and ranking matches what the code produced before item 2
(tests/fixtures/item2_live_baseline.json), including after blowouts far past the 28-point margin cap.
Slates and rankings match exactly; margins and predictions match to within ROUNDING, because their
last digits depend on the machine. The fixture stores that config and the test applies it, so it
pins the code's behavior; later tuning of config.yaml doesn't change what it checks.
"""

import json
from pathlib import Path

import pytest

from cfb.config import ConfigError, load_config
from cfb.engine import Engine
from cfb.models import SRSGame, solve_srs, solve_totals
from cfb.rankings import build_rankings, display_week, last_regular_week

from .synthetic import make_blowout_league
from .test_preseason import synthetic_roster

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "item2_live_baseline.json").read_text(encoding="utf-8"))
# The fixture stores its settings flattened, with lists as JSON text (cfb.config.flatten): decode them.
LIVE = {k: json.loads(v) if isinstance(v, str) and v.startswith("[") else v for k, v in FIXTURE["config"].items()}


def g(home, away, home_pts, away_pts, neutral=True):
    return SRSGame(home, away, home_pts - away_pts, neutral, home_pts + away_pts)


# ---- the total half on paper ------------------------------------------------------------------
def test_totals_known_answer():
    # A-B 50, A-C 60, B-C 40 points: 2*points + e_A + e_B = 50, ... with effects summing to 0.
    # Adding all three: 6*points = 150, so points = 25; then e_A = 10, e_B = -10, e_C = 0.
    res = solve_totals([g("A", "B", 30, 20), g("A", "C", 35, 25), g("B", "C", 20, 20)], points=0.0)
    assert res.points == pytest.approx(25.0)
    assert res.effects == pytest.approx({"A": 10.0, "B": -10.0, "C": 0.0})
    assert res.predict("A", "B") == pytest.approx(50.0)


def test_no_games_means_the_priors():
    res = solve_totals([], points=27.5, points_prior_weight=20, prior={"A": 4.0, "B": -4.0}, prior_weight=1, anchor=["A", "B"])
    assert res.points == pytest.approx(27.5) and res.effects == pytest.approx({"A": 4.0, "B": -4.0})


def offense_defense(games, cap=None):
    """Offense, defense and points from the two halves, as the engine combines them."""
    r = solve_srs(games, mov_cap=cap).ratings
    t = solve_totals(games, points=0.0)
    return {k: ((r[k] + t.effects[k]) / 2, (r[k] - t.effects[k]) / 2) for k in r}, t.points


def test_one_game_is_reproduced_point_for_point():
    od, points = offense_defense([g("A", "B", 35, 21)])
    (oa, da), (ob, db) = od["A"], od["B"]
    assert points == pytest.approx(28.0)
    assert (oa, da) == pytest.approx((3.5, 3.5))
    assert points + oa - db == pytest.approx(35.0) and points + ob - da == pytest.approx(21.0)


def test_a_capped_blowout_keeps_its_total_and_splits_the_capped_margin():
    # 70-0 with the 28-point cap: the margin half sees +28 (A +14, B -14), the total half sees all 70
    # points. Offense/defense then read the game as 49-21: the 42 capped points count half each way.
    od, points = offense_defense([g("A", "B", 70, 0)], cap=28)
    (oa, da), (ob, db) = od["A"], od["B"]
    assert oa + da == pytest.approx(14.0)  # offense + defense = the (capped) SRS rating
    assert points * 2 == pytest.approx(70.0)  # the total keeps every point
    assert (points + oa - db, points + ob - da) == pytest.approx((49.0, 21.0))


# ---- acceptance: nothing that existed before item 2 changes ---------------------------------
def run_blowout_league(cfg):
    games = {}

    def record(slate, slate_games, snap):
        for game in slate_games:
            games[str(game.id)] = {
                "slate": list(slate),
                "srs_margin": snap.srs_margin(game.home, game.away, game.neutral),
                "elo_margin": snap.elo_margin(game.home, game.away, game.neutral),
                "predict": snap.predict(game.home, game.away, game.neutral),
                "total": snap.srs_total(game.home, game.away),
            }

    league = make_blowout_league()
    _, timeline = Engine(cfg, synthetic_roster()).run(league, on_slate=record, record_season=2022)
    return league, games, timeline


TOTAL_SETTINGS = [
    {},  # the live config
    {"srs.total_prior_games": 0},
    {"srs.total_prior_games": 5, "srs.total_season_regression": 1.0, "srs.points_prior_games": 0, "srs.points_per_team": 40.0},
]

# Margins and predictions match the fixture to within ROUNDING: relative, with the same absolute floor
# near zero. Their last digits depend on the machine, since the SRS solve runs on whichever OpenBLAS
# kernel numpy picks for the processor. Measured in December 2026 against this Windows-made fixture:
# GitHub's Ubuntu runners were off by up to 7.8e-14 relative, and the recording machine, forced onto
# other OpenBLAS kernels, by up to 4.1e-14. A one-in-a-million change to any of seven model settings
# (SRS home field, its prior, the rating prior, season regression; Elo K, home field, season
# regression) moves 68 to 140 of the 210 values past ROUNDING.
ROUNDING = 1e-9


@pytest.mark.parametrize("total_settings", TOTAL_SETTINGS)
def test_margins_spreads_and_rankings_match_the_code_before_item_2(total_settings):
    cfg = load_config(overrides={**LIVE, **total_settings})
    league, games, timeline = run_blowout_league(cfg)

    # the scenario really has blowouts far past the cap, in both seasons and both directions
    by_id = {game.id: game for gs in league.values() for game in gs}
    assert sorted(game.id for game in by_id.values() if abs(game.margin) > 28) == FIXTURE["capped_games"]
    assert {(by_id[i].season, by_id[i].home_points, by_id[i].away_points) for i in FIXTURE["capped_games"]} >= {(2021, 70, 0), (2022, 3, 66)}

    assert set(games) == set(FIXTURE["games"])
    for gid, before in FIXTURE["games"].items():
        assert games[gid]["slate"] == before["slate"], f"game {gid}: slate changed"  # exact
        for key in ("srs_margin", "elo_margin", "predict"):  # to within ROUNDING (above)
            assert games[gid][key] == pytest.approx(before[key], rel=ROUNDING, abs=ROUNDING), f"game {gid}: {key} changed"

    season = league[2022]
    last = last_regular_week(season)
    weeks = sorted({0} | {display_week(game, last) for game in season if game.played})
    assert [str(w) for w in weeks] == list(FIXTURE["rankings"])
    for week in weeks:
        rows = build_rankings(2022, week, timeline, season, "t")["teams"]
        assert [{k: row[k] for k in before} for row, before in zip(rows, FIXTURE["rankings"][str(week)], strict=True)] == FIXTURE["rankings"][str(week)]


def test_offense_plus_defense_is_the_srs_rating_in_every_snapshot():
    cfg = load_config(overrides=LIVE)
    _, _, timeline = run_blowout_league(cfg)
    for snap in [timeline.preseason] + [s for _, s in timeline.after]:
        for team in snap.fbs:
            assert snap.offense(team) + snap.defense(team) == pytest.approx(snap.srs[team], abs=1e-9)
        assert sum(snap.totals[t] for t in snap.fbs) == pytest.approx(0.0, abs=1e-9)  # FBS average effect is 0


def test_total_effects_carry_over_regressed_and_scoring_level_carries_over():
    cfg = load_config(overrides=LIVE)
    engine = Engine(cfg, synthetic_roster())
    league = make_blowout_league()
    engine.run({2021: league[2021]})
    final_2021, points_2021 = dict(engine.total_final), engine.points_prior
    _, timeline = Engine(cfg, synthetic_roster()).run(league, record_season=2022)
    pre = timeline.preseason  # before any 2022 game
    keep = 1 - cfg["srs"]["total_season_regression"]
    assert pre.points == pytest.approx(points_2021)
    for team in pre.fbs:
        assert pre.totals[team] == pytest.approx(keep * final_2021[team], abs=1e-9)


def test_predicted_totals_are_sensible_on_the_synthetic_league():
    cfg = load_config(overrides=LIVE)
    league, games, _ = run_blowout_league(cfg)
    later = [gid for gid, rec in games.items() if rec["slate"][0] == 2022]
    assert all(20 < games[gid]["total"] < 110 for gid in later)


# ---- outputs --------------------------------------------------------------------------------
def test_rankings_carry_offense_and_defense():
    cfg = load_config(overrides=LIVE)
    league, _, timeline = run_blowout_league(cfg)
    data = build_rankings(2022, 5, timeline, league[2022], "t")
    rows = data["teams"]
    for row in rows:
        assert row["offense"] + row["defense"] == pytest.approx(row["srs"], abs=2e-6)
    assert sorted(r["offense_rank"] for r in rows) == list(range(1, len(rows) + 1))
    best_defense = min(rows, key=lambda r: r["defense_rank"])
    assert best_defense["defense"] == max(r["defense"] for r in rows)
    assert 20 < data["model"]["points_per_team"] < 40


def test_backtest_rows_carry_the_pregame_total():
    from cfb.backtest import evaluation_rows

    cfg = load_config(overrides=LIVE)
    league, games, _ = run_blowout_league(cfg)
    rows = evaluation_rows(cfg, league, {}, [2022], roster=synthetic_roster())
    assert rows
    for row in rows:
        assert row["model_total"] == round(games[str(row["game_id"])]["total"], 2)
        game = next(x for x in league[2022] if x.id == row["game_id"])
        assert row["actual_total"] == game.home_points + game.away_points


def test_total_settings_are_validated():
    for key, bad in (("srs.total_prior_games", -1), ("srs.points_prior_games", "20"), ("srs.points_per_team", 0),
                     ("srs.total_season_regression", 1.5)):
        with pytest.raises(ConfigError, match=key.split(".")[1]):
            load_config(overrides={key: bad})


def test_an_empty_season_is_refused_instead_of_resetting_ratings():
    # Astra item 2 review: an empty middle season used to carry only the FCS pool forward, so the
    # next season started every FBS team at the new-team prior.
    league = make_blowout_league()
    with pytest.raises(ValueError, match="no 2022 games in the cache"):
        Engine(load_config(overrides=LIVE)).run({2021: league[2021], 2022: [], 2023: league[2022]})


# ---- the scoring level and its priors (Astra item 2 review, finding 2) -------------------------
def test_the_level_prior_acts_on_the_published_level():
    # Three 60-point games among three average teams, level prior 28 with 20 pseudo-games:
    # (3 * 30 + 20 * 28) / 23 = 28.261. Before the fix the effects soaked up part of it: 29.612.
    res = solve_totals([g("A", "B", 30, 30), g("A", "C", 30, 30), g("B", "C", 30, 30)],
                       points=28.0, points_prior_weight=20, prior={"A": 0.0, "B": 0.0, "C": 0.0}, prior_weight=1, anchor=["A", "B", "C"])
    assert res.points == pytest.approx(650 / 23)


def test_a_change_in_fbs_membership_does_not_move_the_level():
    # No games: last season's level stands; the priors are centered on this season's FBS teams; the
    # FCS pool (outside the anchor) keeps its own prior. Before the fix the level read 28.583.
    prior = {"A": 2.6, "B": 0.65, "New": 0.0, "FCS": -4.0}
    res = solve_totals([], points=27.5, points_prior_weight=20, prior=prior, prior_weight=1, anchor=["A", "B", "New"])
    assert res.points == pytest.approx(27.5)
    assert res.effects == pytest.approx({"A": 2.6 - 3.25 / 3, "B": 0.65 - 3.25 / 3, "New": -3.25 / 3, "FCS": -4.0})


def test_a_promoted_team_and_the_fcs_pool_at_the_season_boundary():
    from dataclasses import replace

    cfg = load_config(overrides=LIVE)
    league = make_blowout_league()
    first = Engine(cfg, synthetic_roster())
    first.run({2021: league[2021]})
    # 2022: one FCS opponent is now a new FBS team, "Newcomer"
    target = next(x for x in league[2022] if x.away == "FCS")
    promoted = {2021: league[2021], 2022: [replace(x, away="Newcomer", away_name="Newcomer") if x is target else x for x in league[2022]]}
    _, timeline = Engine(cfg, synthetic_roster()).run(promoted, record_season=2022)
    pre = timeline.preseason
    assert pre.points == pytest.approx(first.points_prior)  # last season's final level, exactly
    assert sum(pre.totals[t] for t in pre.fbs) == pytest.approx(0.0, abs=1e-9)
    assert "Newcomer" in pre.fbs and pre.totals["FCS"] == pytest.approx(first.total_final["FCS"])  # FCS pool carried unregressed
    keep = 1 - cfg["srs"]["total_season_regression"]
    shift = sum(keep * first.total_final[t] for t in pre.fbs if t != "Newcomer") / len(pre.fbs)
    assert pre.totals["Newcomer"] == pytest.approx(-shift)  # starts at average, before centering


def test_components_before_a_changed_last_slate_or_postseason_never_move():
    from .synthetic import scramble_from

    cfg = load_config(overrides=LIVE)
    league = make_blowout_league()
    post = sorted({x.slate for x in league[2022] if x.season_type == "postseason"})
    for cutoff in (post[0], post[-1]):  # the whole postseason, then only the last slate
        _, base = Engine(cfg, synthetic_roster()).run(league, record_season=2022)
        _, scrambled = Engine(cfg, synthetic_roster()).run(scramble_from(league, cutoff), record_season=2022)
        pairs = [(base.preseason, scrambled.preseason)] + [(a, b) for (slate, a), (_, b) in zip(base.after, scrambled.after) if slate < cutoff]
        assert len(pairs) > 1
        for a, b in pairs:
            assert a.points == b.points and dict(a.totals) == dict(b.totals)
            assert all(a.offense(t) == b.offense(t) and a.defense(t) == b.defense(t) for t in a.fbs)
        assert base.after[-1][1].points != scrambled.after[-1][1].points  # sanity: the scramble reached the end
