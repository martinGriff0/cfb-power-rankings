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
    same_season = {"preseason.talent_lag": 0, "preseason.require_pre_kickoff_snapshot": False}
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
    cfg = load_config(overrides={"preseason.first_season": 2021, "preseason.talent_exclude": ["Navy"], **same_season})
    signals, notes = load_roster_signals(cache, [2021, 2022], cfg)
    assert set(signals[2021].talent) == {"Alpha", "New Name"}  # 2021's "Old Name" mapped to the current name
    s = signals[2022]
    assert set(s.talent) == {"Alpha", "New Name", "Bravo", "Charlie"}  # Navy excluded, FCS U dropped
    assert s.talent_z("Alpha") > s.talent_z("Bravo") > s.talent_z("Charlie")
    assert s.talent_z("Navy") == 0.0  # treated as average
    assert set(s.returning) == {"Alpha", "Navy"}  # academies only skip the talent signal
    assert notes[0].startswith("2021: talent (2021 composite) 2/2, returning 0/2")
    assert notes[1].startswith("2022: talent (2022 composite) 4/5, returning 2/5")


def _two_season_cache(tmp_path, talent_2022_saved="2026-01-01T00:00:00Z"):
    """2021 and 2022 games (team 7 renamed between them) and talent files with OPPOSITE orders, so a
    test can tell which season's file was used."""
    cache = RawCache(tmp_path)
    meta = {"fetched_at": "2026-01-01T00:00:00Z", "records": 1}
    teams = [("Alpha", 1), ("Bravo", 2), ("Charlie", 3), ("Delta", 4)]
    for season, renamed in ((2021, "Old Name"), (2022, "New Name")):
        games = [_game(10 * season, season, renamed, 7, "Alpha", 1)] + [
            _game(10 * season + k, season, home, hid, "Navy", 9) for k, (home, hid) in enumerate(teams[1:], 1)
        ]
        cache.write(cache.week_path("games", season, ("regular", 1)), meta, games)
    order_2021 = [("Old Name", 900), ("Alpha", 700), ("Bravo", 500), ("Charlie", 300), ("Delta", 100), ("Navy", 0)]
    cache.write(cache.season_path("talent", 2021), meta, [{"year": 2021, "team": t, "talent": v} for t, v in order_2021])
    order_2022 = [(t if t != "Old Name" else "New Name", 1000 - v) for t, v in order_2021]
    cache.write(
        cache.season_path("talent", 2022),
        {"fetched_at": talent_2022_saved, "records": 6},
        [{"year": 2022, "team": t, "talent": v} for t, v in order_2022],
    )
    return cache


def test_lagged_talent_uses_the_previous_seasons_file_and_spelling(tmp_path):
    cache = _two_season_cache(tmp_path)
    cfg = load_config(overrides={"preseason.first_season": 2022, "preseason.talent_lag": 1})
    signals, notes = load_roster_signals(cache, [2021, 2022], cfg)
    s = signals[2022]
    # the 2021 file's order (its "Old Name" mapped to today's "New Name"), not the reversed 2022 order
    assert [t for t in sorted(s.talent, key=s.talent_z, reverse=True)] == ["New Name", "Alpha", "Bravo", "Charlie", "Delta"]
    assert 2021 not in signals  # 2021 is only an input
    assert notes[0].startswith("2022: talent (2021 composite) 5/6")


def test_same_season_data_counts_only_from_a_pre_kickoff_snapshot(tmp_path):
    rule = {"preseason.first_season": 2022, "preseason.talent_lag": 0, "preseason.require_pre_kickoff_snapshot": True}
    late = _two_season_cache(tmp_path / "late", talent_2022_saved="2022-09-10T00:00:00Z")  # kickoff was 09-05
    early = _two_season_cache(tmp_path / "early", talent_2022_saved="2022-08-15T00:00:00Z")
    # With the cutoff on, a regular same-season file is never the source, even one saved before kickoff
    for cache in (late, early):
        signals, notes = load_roster_signals(cache, [2021, 2022], load_config(overrides=rule))
        assert dict(signals[2022].talent) == {} and "talent (2022) not used: no pre-kickoff snapshot" in notes[0]

    # The pre-kickoff snapshot is: the same early numbers, saved as one
    regular = early.read(early.season_path("talent", 2022))
    early.write(early.snapshot_path("talent", 2022), regular["meta"], regular["data"])
    signals, notes = load_roster_signals(early, [2021, 2022], load_config(overrides=rule))
    assert signals[2022].talent_z("Delta") > signals[2022].talent_z("New Name")  # the 2022 numbers' own order
    assert "talent (2022 composite, pre-kickoff snapshot)" in notes[0]

    research = {**rule, "preseason.require_pre_kickoff_snapshot": False}  # explicit opt-out, logged in config
    signals, _ = load_roster_signals(late, [2021, 2022], load_config(overrides=research))
    assert len(signals[2022].talent) == 5


def test_unknown_kickoff_fails_closed(tmp_path):
    cache = _two_season_cache(tmp_path, talent_2022_saved="2022-08-15T00:00:00Z")
    regular = cache.read(cache.season_path("talent", 2022))
    cache.write(cache.snapshot_path("talent", 2022), regular["meta"], regular["data"])  # a snapshot exists...
    for path in cache.week_files("games", 2022).values():  # ...but no 2022 schedule to check its date against
        path.unlink()
    cfg = load_config(overrides={"preseason.first_season": 2022, "preseason.talent_lag": 0})
    signals, notes = load_roster_signals(cache, [2021, 2022], cfg)
    assert dict(signals[2022].talent) == {}
    assert "talent (2022 snapshot) not used: no 2022 schedule to check its date against" in notes[0]


def test_from_the_freeze_season_even_lagged_files_must_predate_kickoff(tmp_path):
    cache = _two_season_cache(tmp_path)  # the 2021 file was saved 2026-01-01, after the 2022 opener
    frozen = load_config(overrides={"preseason.first_season": 2022, "preseason.freeze_inputs_from_season": 2022})
    signals, notes = load_roster_signals(cache, [2021, 2022], frozen)
    assert dict(signals[2022].talent) == {} and "talent (2021) not used" in notes[0]
    later = load_config(overrides={"preseason.first_season": 2022, "preseason.freeze_inputs_from_season": 2027})
    signals, _ = load_roster_signals(cache, [2021, 2022], later)
    assert len(signals[2022].talent) == 5  # seasons before the freeze keep their published inputs


class _SnapshotClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, endpoint, **params):
        self.calls += 1
        return self.responses.pop(0)


def test_pre_kickoff_snapshot_capture_retries_until_coverage_then_stops(tmp_path):
    from datetime import timedelta

    from cfb.cache import Fetcher
    from cfb.timeutil import utcnow

    fbs = {f"Team {i}" for i in range(10)}
    partial = [{"team": f"Team {i}", "talent": 500 + i} for i in range(5)]
    full = [{"team": f"Team {i}", "talent": 500 + i} for i in range(10)]
    client = _SnapshotClient([partial, full])
    fetcher = Fetcher(RawCache(tmp_path), client, {}, log=lambda _: None)
    kickoff = utcnow() + timedelta(days=20)

    note = fetcher.capture_snapshot("talent", 2027, fbs, kickoff, min_coverage=0.9)
    saved = fetcher.cache.read(fetcher.cache.snapshot_path("talent", 2027))
    assert "5/10" in note and saved["meta"]["snapshot"] == "pre-kickoff"
    note = fetcher.capture_snapshot("talent", 2027, fbs, kickoff, min_coverage=0.9)  # 50% < 90%: retry
    assert "10/10" in note and client.calls == 2
    assert fetcher.capture_snapshot("talent", 2027, fbs, kickoff, min_coverage=0.9) is None  # good copy: no call
    assert fetcher.capture_snapshot("talent", 2027, fbs, utcnow() - timedelta(days=1)) is None  # after kickoff: never
    assert client.calls == 2
    assert fetcher.cache.read(fetcher.cache.season_path("talent", 2027)) is None  # the regular file is never written


def test_snapshot_coverage_counts_usable_values_not_listed_teams(tmp_path):
    from datetime import timedelta

    from cfb.cache import Fetcher
    from cfb.timeutil import utcnow

    fbs = {f"Team {i}" for i in range(10)}
    blanks = [{"team": f"Team {i}", "talent": None} for i in range(10)]  # every team listed, no values
    client = _SnapshotClient([blanks])
    fetcher = Fetcher(RawCache(tmp_path), client, {}, log=lambda _: None)
    note = fetcher.capture_snapshot("talent", 2027, fbs, utcnow() + timedelta(days=20), min_coverage=0.9)
    assert "not improved" in note
    assert fetcher.cache.read(fetcher.cache.snapshot_path("talent", 2027)) is None  # nothing frozen


def test_a_response_arriving_after_kickoff_never_replaces_the_pre_kickoff_copy(tmp_path):
    from datetime import datetime, timedelta, timezone

    from cfb.cache import Fetcher

    kickoff = datetime(2027, 8, 28, 16, tzinfo=timezone.utc)
    before, after = kickoff - timedelta(hours=1), kickoff + timedelta(minutes=1)
    ticks = iter([before, before, before, after])  # call 1: check, receipt; call 2: check, then a late receipt
    fbs = {f"Team {i}" for i in range(10)}
    partial = [{"team": f"Team {i}", "talent": 500 + i} for i in range(5)]
    full = [{"team": f"Team {i}", "talent": 500 + i} for i in range(10)]
    fetcher = Fetcher(RawCache(tmp_path), _SnapshotClient([partial, full]), {}, log=lambda _: None, clock=lambda: next(ticks))

    assert "saved pre-kickoff snapshot" in fetcher.capture_snapshot("talent", 2027, fbs, kickoff)
    note = fetcher.capture_snapshot("talent", 2027, fbs, kickoff)
    assert "arrived after kickoff" in note and "kept the earlier pre-kickoff copy" in note
    saved = fetcher.cache.read(fetcher.cache.snapshot_path("talent", 2027))
    assert saved["meta"]["snapshot"] == "pre-kickoff" and len(saved["data"]) == 5  # the eligible copy survives


def _research_snapshot_cache(tmp_path):
    """2027 and 2028 schedules (openers on 09-05) and an early, PARTIAL research snapshot of the 2027
    talent numbers: 3 of 5 teams, saved before the 2027 opener."""
    cache = RawCache(tmp_path)
    meta = {"fetched_at": "2027-01-01T00:00:00Z", "records": 1}
    teams = ["Alpha", "Bravo", "Charlie", "Delta", "Echo"]
    for season in (2027, 2028):
        games = [_game(10 * season + k, season, team, k + 1, "Navy", 9) for k, team in enumerate(teams)]
        cache.write(cache.week_path("games", season, ("regular", 1)), meta, games)
    early = [{"year": 2027, "team": t, "talent": 900 - 100 * k} for k, t in enumerate(teams[:3])]
    cache.write(cache.snapshot_path("talent", 2027), {"fetched_at": "2027-08-01T00:00:00Z", "records": 3, "snapshot": "pre-kickoff"}, early)
    full = [{"year": 2027, "team": t, "talent": 900 - 100 * k} for k, t in enumerate(teams)]
    return cache, full


def test_a_research_snapshot_never_becomes_next_seasons_lagged_input(tmp_path):
    cache, full = _research_snapshot_cache(tmp_path)
    live = load_config(overrides={"preseason.first_season": 2028})  # lag 1, inputs frozen from 2027
    signals, notes = load_roster_signals(cache, [2027, 2028], live)
    assert dict(signals[2028].talent) == {} and "talent (2027) missing" in notes[0]  # the partial snapshot isn't used

    # 2028 freezes its own copy of the 2027 numbers before its opener: every team.
    cache.write(cache.season_path("talent", 2027), {"fetched_at": "2028-08-01T00:00:00Z", "records": 5}, full)
    signals, notes = load_roster_signals(cache, [2027, 2028], live)
    assert len(signals[2028].talent) == 5 and notes[0].startswith("2028: talent (2027 composite) 5/6")  # Navy: average

    # A copy saved after the 2028 opener doesn't count.
    cache.write(cache.season_path("talent", 2027), {"fetched_at": "2028-09-10T00:00:00Z", "records": 5}, full)
    signals, notes = load_roster_signals(cache, [2027, 2028], live)
    assert dict(signals[2028].talent) == {} and "talent (2027) not used: saved 2028-09-10" in notes[0]

    # The snapshot is kept for what it is for: testing same-season (2027) inputs.
    research = load_config(overrides={"preseason.first_season": 2027, "preseason.talent_lag": 0})
    signals, notes = load_roster_signals(cache, [2027, 2028], research)
    assert len(signals[2027].talent) == 3
    assert notes[0].startswith("2027: talent (2027 composite, pre-kickoff snapshot) 3/6")


def test_next_season_fetches_its_own_copy_even_when_a_snapshot_exists(tmp_path):
    from datetime import datetime, timezone

    from cfb.cache import Fetcher

    cache, full = _research_snapshot_cache(tmp_path)
    client = _SnapshotClient([full])
    # Before the 2027 opener the regular file is never written: only the snapshot holds 2027's numbers.
    early = Fetcher(cache, client, {}, log=lambda _: None, clock=lambda: datetime(2027, 8, 1, tzinfo=timezone.utc))
    assert early.ensure_season_file("talent", 2027) is False and client.calls == 0
    assert cache.read(cache.season_path("talent", 2027)) is None
    # August 2028, before the 2028 opener: 2028's `update` fetches its own copy of the 2027 numbers.
    fetcher = Fetcher(cache, client, {}, log=lambda _: None, clock=lambda: datetime(2028, 8, 1, tzinfo=timezone.utc))
    assert fetcher.ensure_season_file("talent", 2027) is True and client.calls == 1
    assert len(cache.read(cache.season_path("talent", 2027))["data"]) == 5
    assert len(cache.read(cache.snapshot_path("talent", 2027))["data"]) == 3  # the research snapshot is untouched
    assert fetcher.ensure_season_file("talent", 2027) is False and client.calls == 1  # then frozen: never re-fetched


def test_fetch_plan_covers_every_sweep_arm_and_the_lag_season():
    from cfb.preseason import roster_fetch_plan

    off = load_config(overrides={"preseason.talent_weight": 0, "preseason.returning_weight": 0})
    lagged = load_config(overrides={"preseason.talent_weight": 15, "preseason.talent_lag": 1, "preseason.first_season": 2021})
    returning = load_config(
        overrides={"preseason.talent_weight": 0, "preseason.returning_weight": 0.1, "preseason.first_season": 2023}
    )
    plan = roster_fetch_plan([off, lagged, returning], 2024)
    assert [(f.kind, f.season, f.lagged, f.deadline) for f in plan] == [("talent", y, True, False) for y in (2020, 2021, 2022, 2023)]
    replay = load_config(overrides={"preseason.talent_weight": 0, "preseason.returning_weight": 0.1,
                                    "preseason.first_season": 2023, "preseason.require_pre_kickoff_snapshot": False})
    assert [(f.kind, f.season, f.lagged) for f in roster_fetch_plan([replay], 2024)] == [("returning", 2023, False), ("returning", 2024, False)]
    assert roster_fetch_plan([off], 2024) == []  # weights 0: no API calls


def test_zero_weights_match_pinned_v1_output():
    """Unlike the test above (new engine vs new engine), this compares against predictions made by
    the v1 code itself (commit aa69b96), stored in tests/fixtures."""
    import json
    from pathlib import Path

    fixture = json.loads((Path(__file__).parent / "fixtures" / "v1_synthetic_predictions.json").read_text(encoding="utf-8"))
    cfg = load_config(overrides={**fixture["config"], "preseason.talent_weight": 0.0, "preseason.returning_weight": 0.0})
    preds = predictions(cfg, synthetic_roster())
    assert set(preds) == {int(g) for g in fixture["predictions"]}
    for gid, expected in fixture["predictions"].items():
        assert preds[int(gid)] == pytest.approx(expected, abs=1e-6)


# ---- lagged talent: coverage retries until the next season's opener (Astra item 2 review) --------
SIX = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Navy"]  # the FBS teams of _research_snapshot_cache


def _thin_lagged_copy(tmp_path):
    cache, _ = _research_snapshot_cache(tmp_path)  # 2027 and 2028 openers on 09-05
    thin = [{"year": 2027, "team": t, "talent": 600.0} for t in SIX[:3]]
    cache.write(cache.season_path("talent", 2027), {"fetched_at": "2028-01-10T00:00:00Z", "records": 3}, thin)
    return cache


def _fetcher(cache, responses, *times):
    from datetime import datetime, timezone

    from cfb.cache import Fetcher

    ticks = iter([datetime(*t, tzinfo=timezone.utc) for t in times])
    last = [None]

    def clock():
        last[0] = next(ticks, last[0])
        return last[0]

    client = _SnapshotClient(responses)
    return Fetcher(cache, client, {}, log=lambda _: None, clock=clock), client


def test_a_thin_lagged_copy_is_retried_and_replaced_before_the_next_opener(tmp_path):
    cache = _thin_lagged_copy(tmp_path)
    full = [{"year": 2027, "team": t, "talent": 600.0} for t in SIX]
    fetcher, client = _fetcher(cache, [full], (2028, 8, 1), (2028, 8, 1), (2028, 8, 1), (2028, 8, 8))
    assert fetcher.ensure_season_file("talent", 2027, value_field="talent", min_coverage=0.9) is True
    saved = cache.read(cache.season_path("talent", 2027))
    assert len(saved["data"]) == 6 and saved["meta"]["fbs_coverage"] == "6/6 with a usable talent"
    assert fetcher.ensure_season_file("talent", 2027, value_field="talent", min_coverage=0.9) is False  # complete: frozen
    assert client.calls == 1


def test_a_thin_lagged_copy_is_frozen_once_the_next_season_starts(tmp_path):
    cache = _thin_lagged_copy(tmp_path)
    fetcher, client = _fetcher(cache, [], (2028, 9, 10))
    assert fetcher.ensure_season_file("talent", 2027, value_field="talent", min_coverage=0.9) is False
    assert client.calls == 0 and len(cache.read(cache.season_path("talent", 2027))["data"]) == 3


def test_a_retry_that_arrives_late_or_is_no_better_is_not_saved(tmp_path):
    full = [{"year": 2027, "team": t, "talent": 600.0} for t in SIX]
    cache = _thin_lagged_copy(tmp_path / "late")
    # checked before the 2028 opener, but the response arrives after it: the eligible copy stays
    fetcher, client = _fetcher(cache, [full], (2028, 9, 5, 15), (2028, 9, 5, 19))  # the check at 15:00, receipt at 19:00 (opener 18:00)
    assert fetcher.ensure_season_file("talent", 2027, value_field="talent", min_coverage=0.9) is True
    assert client.calls == 1 and len(cache.read(cache.season_path("talent", 2027))["data"]) == 3
    cache = _thin_lagged_copy(tmp_path / "same")
    fetcher, client = _fetcher(cache, [full[:2]], (2028, 8, 1))
    assert fetcher.ensure_season_file("talent", 2027, value_field="talent", min_coverage=0.9) is True
    assert cache.read(cache.season_path("talent", 2027))["meta"]["fetched_at"] == "2028-01-10T00:00:00Z"


def test_ensure_roster_asks_for_coverage_on_lagged_talent_only():
    from cfb.__main__ import ensure_roster

    calls = []

    class Recorder:
        def ensure_season_file(self, kind, season, **kwargs):
            calls.append((kind, season, kwargs))

    cfg = load_config(overrides={"preseason.returning_weight": 0.1})
    ensure_roster(Recorder(), [cfg], 2024)
    assert ("talent", 2023, {"value_field": "talent", "min_coverage": 0.9, "deadline": False}) in calls
    assert not [c for c in calls if c[0] == "returning"]  # cutoff on: same-season inputs come only from snapshots
    calls.clear()
    replay = load_config(overrides={"preseason.returning_weight": 0.1, "preseason.require_pre_kickoff_snapshot": False})
    ensure_roster(Recorder(), [replay], 2024)
    assert ("returning", 2024, {}) in calls  # an explicit historical replay without the cutoff still fetches them
    calls.clear()
    ensure_roster(Recorder(), [load_config()], 2028)
    assert ("talent", 2027, {"value_field": "talent", "min_coverage": 0.9, "deadline": True}) in calls  # 2028 is frozen
    assert ("talent", 2025, {"value_field": "talent", "min_coverage": 0.9, "deadline": False}) in calls


def test_same_season_inputs_need_the_pre_kickoff_snapshot(tmp_path):
    from cfb.preseason import same_season_capture_warning

    assert same_season_capture_warning(load_config()) is None  # live: lagged talent only
    off = load_config(overrides={"preseason.returning_weight": 0.1, "preseason.capture_snapshots": False})
    assert "returning production is on" in same_season_capture_warning(off)
    # from 2027 on, a season without its pre-kickoff snapshot says so in the coverage notes
    cache, _ = _research_snapshot_cache(tmp_path)
    _, notes = load_roster_signals(cache, [2027, 2028], load_config(overrides={"preseason.first_season": 2028}))
    assert "returning (2028) not used: no pre-kickoff snapshot" in notes[0]


def test_the_lagged_deadline_covers_missing_empty_and_late_files(tmp_path):
    full = [{"year": 2027, "team": t, "talent": 600.0} for t in SIX]
    ask = {"value_field": "talent", "min_coverage": 0.9, "deadline": True}  # 2028 is under the freeze
    # a missing file, after the 2028 opener: not fetched, because a copy saved now couldn't be 2028's input
    cache, _ = _research_snapshot_cache(tmp_path / "missing")
    fetcher, client = _fetcher(cache, [full], (2028, 9, 10))
    assert fetcher.ensure_season_file("talent", 2027, **ask) is False and client.calls == 0
    assert cache.read(cache.season_path("talent", 2027)) is None
    # an empty file: the same
    cache, _ = _research_snapshot_cache(tmp_path / "empty")
    cache.write(cache.season_path("talent", 2027), {"fetched_at": "2028-01-10T00:00:00Z", "records": 0}, [])
    fetcher, client = _fetcher(cache, [full], (2028, 9, 10))
    assert fetcher.ensure_season_file("talent", 2027, **ask) is False and client.calls == 0
    # missing before the opener: fetched and saved
    cache, _ = _research_snapshot_cache(tmp_path / "before")
    fetcher, client = _fetcher(cache, [full], (2028, 8, 1))
    assert fetcher.ensure_season_file("talent", 2027, **ask) is True and len(cache.read(cache.season_path("talent", 2027))["data"]) == 6
    # sent before the opener (15:00) but received after it (19:00; kickoff 18:00): a call, nothing saved
    cache, _ = _research_snapshot_cache(tmp_path / "late")
    fetcher, client = _fetcher(cache, [full], (2028, 9, 5, 15), (2028, 9, 5, 15), (2028, 9, 5, 19))
    assert fetcher.ensure_season_file("talent", 2027, **ask) is True and client.calls == 1
    assert cache.read(cache.season_path("talent", 2027)) is None
    # a consuming season before the freeze has no deadline: fetched whenever it's missing
    cache, _ = _research_snapshot_cache(tmp_path / "unfrozen")
    fetcher, client = _fetcher(cache, [full], (2028, 9, 10))
    assert fetcher.ensure_season_file("talent", 2027, value_field="talent", min_coverage=0.9) is True


def test_without_a_cached_schedule_the_calendar_rule_applies_at_send_and_receipt(tmp_path):
    full = [{"year": 2027, "team": t, "talent": 600.0} for t in SIX]
    cache = _thin_lagged_copy(tmp_path)  # 3 of 6 teams
    for path in cache.week_files("games", 2028).values():  # no 2028 schedule cached
        path.unlink()
    ask = {"value_field": "talent", "min_coverage": 0.9, "deadline": True}
    # sent July 31 (2028 hasn't begun by the calendar), received August 1 (it may have): not saved
    fetcher, client = _fetcher(cache, [full], (2028, 7, 31, 23), (2028, 8, 1, 1))
    assert fetcher.ensure_season_file("talent", 2027, **ask) is True and client.calls == 1
    assert len(cache.read(cache.season_path("talent", 2027))["data"]) == 3
    # from August 1 on, no retry is sent at all
    fetcher, client = _fetcher(cache, [full], (2028, 8, 2))
    assert fetcher.ensure_season_file("talent", 2027, **ask) is False and client.calls == 0
