"""Roster-based preseason priors: formula, zero-weight equivalence with v1, data loading."""

import pytest

from cfb.cache import RawCache
from cfb.config import load_config
from cfb.engine import Engine
from cfb.preseason import RosterSignals, blend_prior, load_roster_signals, normal_scores, team_regression

from .synthetic import TEAMS, make_league

PINNED = {"srs.season_regression": 0.35, "elo.season_regression": 0.33, "elo.elo_per_point": 14, "elo.mean": 1500}


def test_normal_scores_are_standings():
    z = normal_scores({"A": 100.0, "B": 500.0, "C": 900.0})
    assert z["B"] == pytest.approx(0.0, abs=1e-12)
    assert z["A"] == pytest.approx(-z["C"]) and z["A"] < 0 < z["C"]
    tied = normal_scores({"A": 1.0, "B": 1.0, "C": 3.0})
    assert tied["A"] == tied["B"] < tied["C"]
    # only the order matters, not the scale: a huge outlier doesn't stretch everyone else
    assert normal_scores({"A": 1.0, "B": 2.0, "C": 10_000.0}) == normal_scores({"A": 1.0, "B": 2.0, "C": 3.0})


def test_team_regression_and_blend_known_answers():
    assert team_regression(0.35, returning_z=1.0, returning_weight=0.1) == pytest.approx(0.25)
    assert team_regression(0.35, returning_z=-1.0, returning_weight=0.1) == pytest.approx(0.45)
    assert team_regression(0.35, returning_z=9.0, returning_weight=0.1) == 0.0  # clamped
    assert team_regression(0.35, returning_z=-9.0, returning_weight=0.1) == 1.0
    assert blend_prior(last=10.0, regression=0.25, target=2.0) == pytest.approx(8.0)


def test_season_start_uses_talent_target_and_returning_production():
    cfg = load_config(overrides={**PINNED, "preseason.talent_weight": 4.0, "preseason.returning_weight": 0.1})
    eng = Engine(cfg, {2022: RosterSignals(talent={"A": 0.5}, returning={"A": 1.0})})
    eng.srs_final = {"A": 10.0, "B": -10.0, "FCS": -25.0}
    eng.elo.ratings = {"A": 1640.0, "B": 1360.0, "FCS": 1000.0}
    eng.start_season(2022, {"A", "B"})
    # A: SRS regression 0.35 - 0.1*1 = 0.25 toward target 4*0.5 = 2 -> 0.75*10 + 0.25*2 = 8.0
    # B: no roster data -> plain v1 regression toward average: 0.65 * -10 = -6.5
    assert eng.srs_prior["A"] == pytest.approx(8.0)
    assert eng.srs_prior["B"] == pytest.approx(-6.5)
    # A: Elo regression 0.33 - 0.1 = 0.23 toward 2 pts * 14 Elo/pt = +28 -> 1500 + 0.77*140 + 0.23*28
    assert eng.elo.ratings["A"] == pytest.approx(1500 + 0.77 * 140 + 0.23 * 28)
    assert eng.elo.ratings["B"] == pytest.approx(1500 + 0.67 * -140)
    assert eng.elo.ratings["FCS"] == 1000.0  # the FCS pool is untouched


def predictions(cfg, roster=None):
    preds = {}

    def record(slate, games, snap):
        for g in games:
            preds[g.id] = snap.predict(g.home, g.away, g.neutral)

    Engine(cfg, roster).run(make_league(), on_slate=record)
    return preds


def synthetic_roster():
    talent = {t: (i - 3.5) / 2 for i, t in enumerate(TEAMS)}
    returning = {t: (3.5 - i) / 3 for i, t in enumerate(TEAMS)}
    return {2022: RosterSignals(talent=talent, returning=returning)}


def test_zero_weights_reproduce_v1_exactly():
    cfg = load_config(overrides={"preseason.talent_weight": 0.0, "preseason.returning_weight": 0.0})
    assert predictions(cfg, synthetic_roster()) == predictions(cfg, None)


def test_nonzero_weights_change_only_seasons_with_roster_data():
    base_cfg = load_config(overrides={"preseason.talent_weight": 0.0})
    on_cfg = load_config(overrides={"preseason.talent_weight": 4.0, "preseason.first_season": 2021})
    league = make_league()
    first_season_ids = {g.id for g in league[2021]}
    base, on = predictions(base_cfg), predictions(on_cfg, synthetic_roster())
    assert all(base[g] == on[g] for g in first_season_ids)  # 2021 has no roster data here
    assert any(base[g] != on[g] for g in base if g not in first_season_ids)


def _game(gid, season, home, home_id, away, away_id, away_class="fbs"):
    return {
        "id": gid, "season": season, "week": 1, "seasonType": "regular", "startDate": f"{season}-09-05T18:00:00.000Z",
        "completed": True, "neutralSite": False, "conferenceGame": False,
        "homeId": home_id, "homeTeam": home, "homeClassification": "fbs", "homeConference": "X", "homePoints": 30,
        "awayId": away_id, "awayTeam": away, "awayClassification": away_class, "awayConference": "Y", "awayPoints": 20,
    }  # fmt: skip


def test_loader_maps_names_drops_fcs_and_treats_academies_as_average(tmp_path):
    cache = RawCache(tmp_path)
    meta = {"fetched_at": "2026-01-01T00:00:00Z", "records": 1}
    # team id 7 is "Old Name" in 2021 and "New Name" in 2022 (a rename between seasons)
    cache.write(cache.week_path("games", 2021, ("regular", 1)), meta, [_game(1, 2021, "Alpha", 1, "Old Name", 7)])
    cache.write(
        cache.week_path("games", 2022, ("regular", 1)),
        meta,
        [_game(2, 2022, "Alpha", 1, "New Name", 7), _game(3, 2022, "Navy", 9, "FCS U", 99, away_class="fcs"),
         _game(4, 2022, "Bravo", 2, "Charlie", 3)],
    )  # fmt: skip
    cache.write(cache.season_path("talent", 2021), meta, [{"year": 2021, "team": "Old Name", "talent": 800}, {"year": 2021, "team": "Alpha", "talent": 500}])
    cache.write(
        cache.season_path("talent", 2022),
        meta,
        [{"year": 2022, "team": t, "talent": v} for t, v in [("Alpha", 900), ("New Name", 650), ("Bravo", 600), ("Charlie", 300), ("Navy", 0), ("FCS U", 100)]],
    )
    cache.write(cache.season_path("returning", 2022), meta, [{"season": 2022, "team": "Alpha", "usage": 0.5}, {"season": 2022, "team": "Navy", "usage": 0.9}, {"season": 2022, "team": "FCS U", "usage": 0.2}])
    cfg = load_config(overrides={"preseason.first_season": 2021, "preseason.talent_exclude": ["Navy"]})
    signals, notes = load_roster_signals(cache, [2021, 2022], cfg)
    assert set(signals[2021].talent) == {"Alpha", "New Name"}  # 2021's "Old Name" mapped to the current name
    s = signals[2022]
    assert set(s.talent) == {"Alpha", "New Name", "Bravo", "Charlie"}  # Navy excluded, FCS U dropped
    assert s.talent_z("Alpha") > s.talent_z("Bravo") > s.talent_z("Charlie")
    assert s.talent_z("Navy") == 0.0  # treated as average
    assert set(s.returning) == {"Alpha", "Navy"}  # academies only skip the talent signal
    assert notes == ["2021: talent 2/2, returning 0/2", "2022: talent 4/5, returning 2/5"]
