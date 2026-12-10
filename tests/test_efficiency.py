"""Roadmap item 4, phase 1: efficiency data checks, the research fetch, and the efficiency ledger.

Everything here runs on made-up data: no API call, no cached season.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from cfb.config import ConfigError
from cfb.data import FCS, Game
from cfb.efficiency import ENDPOINT, EffObs, Side, content_hash, fetch_advanced, load_efficiency, validate_season

T0 = datetime(2023, 9, 2, 17, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def no_logged_attempts(monkeypatch):
    """The cap counts requests in data/api_calls.csv; made-up fetches here mustn't depend on the real log."""
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 0)


def game(gid, home, away, week=1, neutral=False, hp=30, ap=20, fcs_away=False, stype="regular", completed=True, day=0):
    return Game(
        id=gid, season=2023, week=week, season_type=stype, start=T0 + timedelta(days=7 * (week - 1) + day),
        neutral=neutral, conference_game=False, home=home, away=FCS if fcs_away else away, home_name=home,
        away_name=away, home_conf="X", away_conf=None if fcs_away else "X", home_points=hp if completed else None,
        away_points=ap if completed else None, completed=completed,
    )


def stats(ppa=0.1, plays=60, sr=0.45):
    return {"ppa": ppa, "plays": plays, "totalPPA": ppa * plays, "successRate": sr, "explosiveness": 1.0}


def rows_for(g, home_off, away_off, week=None, stype=None):
    """Two opposing rows, as CFBD returns them: one team's offense is the other's defense."""
    common = {"gameId": g.id, "season": 2023, "week": g.week if week is None else week,
              "seasonType": stype or g.season_type}
    return [
        {**common, "team": g.home_name, "opponent": g.away_name, "offense": dict(home_off), "defense": dict(away_off)},
        {**common, "team": g.away_name, "opponent": g.home_name, "offense": dict(away_off), "defense": dict(home_off)},
    ]


@pytest.fixture
def season():
    games = [
        game(1, "Alpha", "Bravo", week=1),
        game(2, "Charlie", "Delta", week=1, neutral=True),
        game(3, "Alpha", "Tiny State", week=2, fcs_away=True, hp=56, ap=3),
        game(4, "Bravo", "Charlie", week=2, completed=False),  # cancelled: never played
    ]
    rows = (rows_for(games[0], stats(0.25, 62), stats(-0.05, 58))
            + list(reversed(rows_for(games[1], stats(0.10, 65), stats(0.12, 61))))  # order doesn't matter
            + rows_for(games[2], stats(0.40, 50), stats(-0.30, 48)))
    return games, rows


# ---- the check against the schedule ---------------------------------------------------------------
def test_valid_season_gives_one_pair_per_game_with_sides_from_the_schedule(season):
    games, rows = season
    report = validate_season(rows, games)
    assert report["ok"] and report["fbs_pairs"] == report["fbs_games"] == 2 and report["fcs_pairs"] == 1
    assert report["pairs"][2].home.ppa == pytest.approx(0.10)  # Charlie is the schedule's home side at the neutral site
    assert report["pairs"][2].away.plays == 61
    assert report["unexpected"] == [] and report["duplicates"] == []


def test_a_missing_side_of_an_fbs_game_fails_the_season(season):
    games, rows = season
    report = validate_season([r for r in rows if not (r["gameId"] == 1 and r["team"] == "Bravo")], games)
    assert not report["ok"] and report["missing_fbs"] and report["missing_fbs"][0].startswith("1 ")
    assert 1 not in report["pairs"]


def test_duplicates_conflicts_and_bad_values_fail_the_season(season):
    games, rows = season
    assert not validate_season(rows + [dict(rows[0])], games)["ok"]  # duplicate row
    bad = [dict(r) for r in rows]
    bad[0] = {**bad[0], "defense": stats(-0.06, 58)}  # Alpha's defense no longer equals Bravo's offense
    report = validate_season(bad, games)
    assert not report["ok"] and "offense/defense mismatch in ppa" in report["conflicts_fbs"][0]
    nan = [dict(r) for r in rows]
    nan[0] = {**nan[0], "offense": {**stats(0.25, 62), "ppa": float("nan")}}
    assert not validate_season(nan, games)["ok"]
    zero = [dict(r) for r in rows]
    zero[0] = {**zero[0], "offense": stats(0.25, 0)}
    zero[1] = {**zero[1], "defense": stats(0.25, 0)}
    assert "a missing, non-finite or non-positive value" in validate_season(zero, games)["conflicts_fbs"][0]
    wrong_week = rows_for(games[0], stats(0.25, 62), stats(-0.05, 58), week=2) + rows[2:]
    assert "week" in validate_season(wrong_week, games)["conflicts_fbs"][0]


def test_an_fcs_game_without_a_pair_is_skipped_and_counted_not_fatal(season):
    games, rows = season
    report = validate_season([r for r in rows if r["gameId"] != 3], games)
    assert report["ok"] and report["fcs_pairs"] == 0 and report["missing_fcs"][0].startswith("3 ")


def test_rows_for_unplayed_or_unknown_games_are_listed_not_used(season):
    games, rows = season
    extra = rows_for(games[3], stats(), stats()) + [{**rows[0], "gameId": 999}]
    report = validate_season(rows + extra, games)
    assert report["ok"] and len(report["unexpected"]) == 3 and 4 not in report["pairs"] and 999 not in report["pairs"]


# ---- the research fetch ------------------------------------------------------------------------------
class FakeClient:
    def __init__(self, data):
        self.data, self.calls = data, []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        return self.data


class FakeCache:
    def __init__(self, tmp_path):
        self.tmp = tmp_path

    def season_path(self, kind, year):
        return self.tmp / kind / f"{year}.json"

    read = staticmethod(__import__("cfb.cache", fromlist=["RawCache"]).RawCache.read)
    write = staticmethod(__import__("cfb.cache", fromlist=["RawCache"]).RawCache.write)


def test_fetch_is_one_call_saved_with_provenance_and_never_repeated(tmp_path, monkeypatch, season):
    games, rows = season
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {2023: games})
    cache, client = FakeCache(tmp_path), FakeClient(rows)
    assert "would fetch" in fetch_advanced(client, cache, 2023, dry_run=True) and client.calls == []
    note = fetch_advanced(client, cache, 2023)
    assert client.calls == [(ENDPOINT, {"year": 2023, "seasonType": "both", "excludeGarbageTime": "true"})]
    saved = cache.read(cache.season_path("advanced", 2023))
    meta = saved["meta"]
    assert saved["data"] == rows and meta["sha256"] == content_hash(rows) and meta["records"] == len(rows)
    assert meta["params"] == {"year": 2023, "seasonType": "both", "excludeGarbageTime": "true"} and meta["fetched_at"]
    assert meta["validation"]["ok"] and "pairs" not in meta["validation"] and "2/2 valid pairs" in note
    assert "no call" in fetch_advanced(client, cache, 2023) and len(client.calls) == 1  # saved: never re-fetched


def test_a_failed_check_is_saved_for_review_and_stops_the_fetch(tmp_path, monkeypatch, season):
    games, rows = season
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {2023: games})
    cache = FakeCache(tmp_path)
    with pytest.raises(ConfigError, match="CHECK FAILED"):
        fetch_advanced(FakeClient(rows[1:]), cache, 2023)
    assert cache.read(cache.season_path("advanced", 2023))["meta"]["validation"]["ok"] is False
    with pytest.raises(ConfigError, match="CHECK FAILED"):  # and loading refuses it
        load_efficiency(cache, [2023])


def test_loading_refuses_a_missing_or_edited_file(tmp_path, monkeypatch, season):
    games, rows = season
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {2023: games})
    cache = FakeCache(tmp_path)
    with pytest.raises(ConfigError, match="fetch --season 2023 --advanced"):
        load_efficiency(cache, [2023])
    fetch_advanced(FakeClient(rows), cache, 2023)
    obs, notes = load_efficiency(cache, [2023])
    assert set(obs) == {1, 2, 3} and len(notes) == 1
    path = cache.season_path("advanced", 2023)
    saved = cache.read(path)
    saved["data"][0]["offense"]["ppa"] = 0.99
    cache.write(path, saved["meta"], saved["data"])
    with pytest.raises(ConfigError, match="changed since it was fetched"):
        load_efficiency(cache, [2023])


# ---- the gap check (one call per affected week, pre-registered to need the user's OK) -------------
class WeekClient:
    def __init__(self, week_rows):
        self.week_rows, self.calls = week_rows, []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        return self.week_rows


def _saved_without_game_1(tmp_path, monkeypatch, season):
    games, rows = season
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {2023: games})
    cache = FakeCache(tmp_path)
    with pytest.raises(ConfigError):
        fetch_advanced(FakeClient([r for r in rows if r["gameId"] != 1]), cache, 2023)
    return cache, rows


def test_a_gap_confirmed_by_its_own_week_is_recorded_and_skipped(tmp_path, monkeypatch, season):
    from cfb.efficiency import check_gaps

    cache, rows = _saved_without_game_1(tmp_path, monkeypatch, season)
    path = cache.season_path("advanced", 2023)
    before = cache.read(path)
    dry = WeekClient([])
    assert "would refetch 1 week" in check_gaps(dry, cache, 2023, dry_run=True) and dry.calls == []
    client = WeekClient([r for r in rows if r["gameId"] == 2])  # week 1's own response: game 1 is absent there too
    note = check_gaps(client, cache, 2023)
    assert client.calls == [(ENDPOINT, {"year": 2023, "week": 1, "seasonType": "regular", "excludeGarbageTime": "true"})]
    after = cache.read(path)
    assert after["data"] == before["data"] and after["meta"]["sha256"] == before["meta"]["sha256"]  # rows as fetched
    gap = after["meta"]["confirmed_gaps"]
    assert [e["game_id"] for e in gap] == [1] and gap[0]["week_rows"] == 2 and gap[0]["checked_at"]
    assert after["meta"]["validation"]["ok"] and "+1 confirmed" in note
    obs, _ = load_efficiency(cache, [2023])
    assert set(obs) == {2, 3}  # the gap is skipped, nothing filled in


def test_a_game_present_in_its_week_means_the_season_response_was_incomplete(tmp_path, monkeypatch, season):
    from cfb.efficiency import check_gaps

    cache, rows = _saved_without_game_1(tmp_path, monkeypatch, season)
    with pytest.raises(ConfigError, match="season response was incomplete"):
        check_gaps(WeekClient([r for r in rows if r["gameId"] in (1, 2)]), cache, 2023)
    assert "confirmed_gaps" not in cache.read(cache.season_path("advanced", 2023))["meta"]
    with pytest.raises(ConfigError):
        load_efficiency(cache, [2023])


# ---- the efficiency ledger in the engine ---------------------------------------------------------
def _cfg(eff=None, margin=None, srs=0.5, elo=0.5):
    import copy

    from cfb.config import load_config

    cfg = copy.deepcopy(load_config())
    cfg["model"]["blend"].update({"srs": srs, "elo": elo})
    if eff is not None:
        cfg["model"]["blend"]["eff"] = eff
    else:
        cfg["model"]["blend"].pop("eff", None)
    if margin:
        cfg["efficiency"]["margin"] = margin
    return cfg


def _g(gid, season, week, home, away, hp, ap, neutral=False, fcs_away=False):
    g = game(gid, home, away, week=week, neutral=neutral, hp=hp, ap=ap, fcs_away=fcs_away)
    return Game(**{**g.__dict__, "season": season, "start": datetime(season, 9, 1, 17, tzinfo=timezone.utc) + timedelta(days=7 * week)})


def _obs(hppa, appa, hplays=60, aplays=60, hsr=0.45, asr=0.40):
    return EffObs(Side(hppa, hplays, hppa * hplays, hsr), Side(appa, aplays, appa * aplays, asr))


TEAMS = ["Alpha", "Bravo", "Charlie", "Delta"]


def _league():
    """Two seasons, four FBS teams, one FCS game, a neutral site; efficiency pairs for most games."""
    games = {
        2021: [_g(1, 2021, 1, "Alpha", "Bravo", 47, 7), _g(2, 2021, 2, "Charlie", "Delta", 10, 20),
               _g(3, 2021, 2, "Alpha", "Tiny State", 56, 0, fcs_away=True), _g(4, 2021, 3, "Bravo", "Charlie", 24, 21, neutral=True)],
        2022: [_g(11, 2022, 1, "Delta", "Alpha", 14, 31), _g(12, 2022, 2, "Bravo", "Charlie", 28, 27),
               _g(13, 2022, 3, "Alpha", "Charlie", 35, 10), _g(14, 2022, 3, "Delta", "Bravo", 20, 23, neutral=True)],
    }
    eff = {1: _obs(0.30, 0.10, 60, 60), 2: _obs(0.00, 0.20, 70, 50), 3: _obs(0.50, -0.40, 40, 44),
           4: _obs(0.05, 0.02, 62, 66), 11: _obs(-0.05, 0.25, 58, 64), 12: _obs(0.10, 0.08, 61, 63),
           13: _obs(0.35, -0.02, 59, 57)}  # game 14 has no pair: it just doesn't inform the rating
    return games, eff


def _walk(cfg, eff=None):
    from cfb.engine import Engine

    games, data = _league()
    seen = []
    engine = Engine(cfg, efficiency=data if eff is None else eff)
    final, _ = engine.run(games, on_slate=lambda slate, gs, snap: seen.append((slate, snap)))
    return engine, seen, final


def test_weight_zero_is_exactly_the_two_part_model():
    from cfb.engine import Engine

    games, data = _league()
    base, with_zero = [], []
    Engine(_cfg()).run(games, on_slate=lambda s, gs, snap: base.append(snap))
    Engine(_cfg(eff=0), efficiency=data).run(games, on_slate=lambda s, gs, snap: with_zero.append(snap))
    for a, b in zip(base, with_zero, strict=True):
        assert b.w_eff == 0 and dict(b.eff) == {}
        for h in TEAMS:
            assert a.rating(h) == b.rating(h) and a.offense(h) == b.offense(h) and a.defense(h) == b.defense(h)
            for v in TEAMS:
                for neutral in (False, True):
                    assert a.predict(h, v, neutral) == b.predict(h, v, neutral)  # exact, not approximately
                    assert a.srs_total(h, v) == b.srs_total(h, v)


def test_conversion_and_play_count_follow_the_pre_registered_rules():
    engine, _, _ = _walk(_cfg(eff=0.5))
    d21, d22 = engine.eff_diag[2021], engine.eff_diag[2022]
    assert d21["c"] == 1.0 and d21["L_start"] == 65.0 and d21["c_games"] == 0  # first replayed season: warm-up values
    # 2021's FBS-vs-FBS games, with L frozen before each slate: slate 1 uses 65; slate 2 uses game 1's mean
    # (60); slate 3 uses the mean of games 1-2 (60). The FCS game never enters L or the conversion fit.
    xs = [(0.30 - 0.10) * 65, (0.00 - 0.20) * 60, (0.05 - 0.02) * 60]
    ys = [28, -10, 3]  # 47-7 = 40 is clipped to the 28-point cap
    assert d22["c"] == pytest.approx(sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs))
    assert d22["c_games"] == 3 and d22["c_shares"] == {"2021": pytest.approx(1.0)} and d22["c_clip_rate"] == pytest.approx(1 / 3)
    assert d21["L_end"] == pytest.approx((60 + 60 + 70 + 50 + 62 + 66) / 6) == d22["L_start"]
    assert (d21["fbs_games"], d21["fbs_used"], d21["fcs_games"], d21["fcs_used"]) == (3, 3, 1, 1)
    assert (d22["fbs_games"], d22["fbs_used"]) == (4, 3)  # game 14 has no pair


def test_weight_one_predicts_the_efficiency_rating_alone():
    _, seen, _ = _walk(_cfg(eff=1, srs=0, elo=0))
    for _, snap in seen:
        assert snap.w_eff == 1 and snap.predict("Alpha", "Bravo", False) == pytest.approx(snap.eff_margin("Alpha", "Bravo", False))


def test_no_leak_from_this_slate_or_later_efficiency_data():
    base_engine, base, _ = _walk(_cfg(eff=0.5))
    _, data = _league()
    changed = dict(data)
    changed[12] = _obs(0.90, -0.90, 80, 40)  # 2022 slate 2's own game, and the plays behind L
    engine, seen, _ = _walk(_cfg(eff=0.5), changed)
    later_moved = False
    for (slate_a, a), (slate_b, b) in zip(base, seen, strict=True):
        assert slate_a == slate_b
        before = slate_a[0] < 2022 or slate_a[2] <= 2  # handed out before game 12's result is applied
        moved = any(a.predict(h, v, False) != b.predict(h, v, False) for h in TEAMS for v in TEAMS)
        assert not (before and moved)  # nothing from game 12 reaches its own slate or earlier
        later_moved |= moved and not before
    assert later_moved  # ... and it does reach the next slate, so the test isn't vacuous
    assert engine.eff_diag[2022]["c"] == base_engine.eff_diag[2022]["c"]  # the conversion uses earlier seasons only
    assert engine.eff_diag[2022]["L_start"] == base_engine.eff_diag[2022]["L_start"]


def test_no_leak_from_a_later_seasons_scores_into_the_conversion():
    games, data = _league()
    from cfb.engine import Engine

    base = Engine(_cfg(eff=0.5), efficiency=data)
    base.run(games)
    later = {2021: games[2021], 2022: [Game(**{**g.__dict__, "home_points": g.home_points + 21}) for g in games[2022]]}
    changed = Engine(_cfg(eff=0.5), efficiency=data)
    changed.run(later)
    assert changed.eff_diag[2022]["c"] == base.eff_diag[2022]["c"]  # 2022's own scores don't touch its conversion


def test_the_conversion_must_be_a_positive_number():
    from cfb.engine import Engine

    games, data = _league()
    flipped = {gid: EffObs(o.away, o.home) for gid, o in data.items()}  # sides swapped: efficiency runs against scores
    with pytest.raises(ValueError, match="not a positive number"):
        Engine(_cfg(eff=0.5), efficiency=flipped).run(games)
    with pytest.raises(ValueError, match="needs efficiency data"):
        Engine(_cfg(eff=0.5))


def test_described_margins_use_their_own_inputs():
    totals, _, _ = _walk(_cfg(eff=0.5, margin="total"))
    rates, _, _ = _walk(_cfg(eff=0.5, margin="success_rate"))
    xs_total = [0.30 * 60 - 0.10 * 60, 0.00 * 70 - 0.20 * 50, 0.05 * 62 - 0.02 * 66]
    ys = [28, -10, 3]
    assert totals.eff_diag[2022]["c"] == pytest.approx(sum(x * y for x, y in zip(xs_total, ys)) / sum(x * x for x in xs_total))
    xs_rate = [0.05 * 65, 0.05 * 60, 0.05 * 60]
    assert rates.eff_diag[2022]["c"] == pytest.approx(sum(x * y for x, y in zip(xs_rate, ys)) / sum(x * x for x in xs_rate))


# ---- config and the scheduled job ----------------------------------------------------------------------
def test_blend_and_margin_settings_are_checked():
    from cfb.config import load_config

    assert load_config()["model"]["blend"]["eff"] == 0  # live: off
    for bad in ({"model.blend.eff": -0.5}, {"efficiency.margin": "epa"}, {"model.blend.eff": "0.5"}):
        with pytest.raises(ConfigError):
            load_config(overrides=bad)
    cfg = _cfg(eff=0.5)
    cfg["model"]["blend"]["extra"] = 1
    from cfb.config import validate

    with pytest.raises(ConfigError, match="model.blend takes srs, elo"):
        validate(cfg)


def test_update_refuses_the_efficiency_part_before_any_api_call(monkeypatch):
    import argparse

    import cfb.__main__ as cli

    def no_client(cfg):
        raise AssertionError("update must refuse before making a client")

    monkeypatch.setattr(cli, "make_client", no_client)
    monkeypatch.setattr(cli, "make_cache", no_client)
    with pytest.raises(ConfigError, match="isn't switched on"):
        cli.cmd_update(argparse.Namespace(season=2026, week=None, backfill=False), _cfg(eff=0.5))


def test_a_week_response_that_cant_prove_itself_is_inconclusive(tmp_path, monkeypatch, season):
    from cfb.efficiency import check_gaps

    cache, rows = _saved_without_game_1(tmp_path, monkeypatch, season)
    week1_game2 = [r for r in rows if r["gameId"] == 2]
    bad_responses = {
        "empty": [],
        "another week": [r for r in rows if r["gameId"] == 3],  # week 2's rows
        "one side of a known game": week1_game2[:1],
        "another season type": [{**r, "seasonType": "postseason"} for r in week1_game2],
        "another season": [{**r, "season": 2022} for r in week1_game2],
    }
    for name, response in bad_responses.items():
        with pytest.raises(ConfigError, match="inconclusive"):
            check_gaps(WeekClient(response), cache, 2023)
        assert "confirmed_gaps" not in cache.read(cache.season_path("advanced", 2023))["meta"], name


def test_a_week_with_no_other_known_game_cant_confirm_a_gap(tmp_path, monkeypatch, season):
    from cfb.efficiency import check_gaps

    games, rows = season
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {2023: games})
    cache = FakeCache(tmp_path)
    with pytest.raises(ConfigError):  # weeks 1's two games both missing: nothing left to vouch for the week
        fetch_advanced(FakeClient([r for r in rows if r["gameId"] == 3]), cache, 2023)
    with pytest.raises(ConfigError, match="no other game that week"):
        check_gaps(WeekClient([]), cache, 2023)


def test_the_cap_counts_requests_across_commands(tmp_path, monkeypatch, season):
    games, rows = season
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {2023: games, 2024: games})
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 8)
    client = FakeClient(rows)
    with pytest.raises(ConfigError, match="8 requests already made"):
        fetch_advanced(client, FakeCache(tmp_path), 2023)
    assert client.calls == []  # refused before sending
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 7)
    fetch_advanced(client, FakeCache(tmp_path), 2023)  # the 8th request is allowed
    with pytest.raises(ConfigError, match="8 requests already made"):  # this command's own requests count too
        fetch_advanced(client, FakeCache(tmp_path), 2024)
    assert len(client.calls) == 1


def test_logged_attempts_include_every_item_4_request(tmp_path, monkeypatch):
    monkeypatch.undo()  # the real counter, not the autouse stand-in
    from cfb.efficiency import attempts_logged

    log = tmp_path / "api_calls.csv"
    log.write_text(
        "timestamp_utc,command,calls,remaining,requests\n"
        "t1,fetch 2019 --advanced,1,959,\"/stats/game/advanced?year=2019,seasonType=both,excludeGarbageTime=true\"\n"
        "t2,update 2026,2,958,\"/games?year=2026 | /lines?year=2026\"\n"
        "t3,fetch 2020 2021 --advanced,2,,\"/stats/game/advanced?year=2020,seasonType=both | /stats/game/advanced?year=2021,seasonType=both\"\n",
        encoding="utf-8",
    )
    assert attempts_logged(log) == 3 and attempts_logged(tmp_path / "missing.csv") == 0


def test_the_amended_cap_allows_only_the_three_named_2024_checks():
    from cfb.efficiency import request_allowed

    week = lambda w, year=2024, stype="regular": {"year": year, "week": w, "seasonType": stype, "excludeGarbageTime": "true"}
    assert request_allowed(7, {"year": 2025, "seasonType": "both"})  # within the pre-registered 8: anything
    assert not request_allowed(8, {"year": 2025, "seasonType": "both"})  # the 9th: not a named check
    assert request_allowed(8, week(4)) and request_allowed(9, week(12)) and request_allowed(8, week(14))
    assert not request_allowed(10, week(14))  # 10 is the ceiling, retries included
    for other in (week(5), week(4, year=2023), week(4, stype="postseason")):
        assert not request_allowed(8, other)


class WeeksClient:
    """A different response per requested week."""

    def __init__(self, by_week):
        self.by_week, self.calls = by_week, []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        return self.by_week[params["week"]]


def test_a_confirmed_week_is_kept_when_a_later_week_stops_the_check(tmp_path, monkeypatch):
    from cfb.efficiency import check_gaps

    games = [game(1, "Alpha", "Bravo", week=1), game(2, "Charlie", "Delta", week=1),
             game(5, "Alpha", "Charlie", week=2), game(6, "Bravo", "Delta", week=2)]
    rows = [r for g in games for r in rows_for(g, stats(0.2, 60), stats(0.1, 62))]
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {2023: games})
    cache = FakeCache(tmp_path)
    saved = [r for r in rows if r["gameId"] not in (1, 5)]
    with pytest.raises(ConfigError):
        fetch_advanced(FakeClient(saved), cache, 2023)
    client = WeeksClient({1: [r for r in rows if r["gameId"] == 2], 2: []})  # week 2's response is empty: inconclusive
    with pytest.raises(ConfigError, match="week 2: the week's response is inconclusive"):
        check_gaps(client, cache, 2023)
    meta = cache.read(cache.season_path("advanced", 2023))["meta"]
    assert [e["game_id"] for e in meta["confirmed_gaps"]] == [1]  # week 1's evidence is kept
    assert not meta["validation"]["ok"] and len(client.calls) == 2  # game 5 is still unexplained


# ---- Astra's build review: more of the ledger pinned on made-up games -------------------------------------
def _three_seasons():
    """2021: two FBS games on one slate with unequal volumes, then a third game and a bowl; 2022 adds a
    promoted team (Echo); 2023 one game."""
    games = {
        2021: [_g(1, 2021, 1, "Alpha", "Bravo", 31, 10), _g(2, 2021, 1, "Charlie", "Delta", 14, 21),
               _g(3, 2021, 2, "Alpha", "Charlie", 24, 17), _g(5, 2021, 3, "Bravo", "Tiny State", 45, 0, fcs_away=True)],
        2022: [_g(11, 2022, 1, "Echo", "Alpha", 10, 38), _g(12, 2022, 2, "Bravo", "Delta", 27, 24)],
        2023: [_g(21, 2023, 1, "Charlie", "Echo", 35, 7)],
    }
    bowl = _g(4, 2021, 1, "Delta", "Bravo", 17, 20, neutral=True)
    games[2021].append(Game(**{**bowl.__dict__, "season_type": "postseason", "start": datetime(2022, 1, 1, 20, tzinfo=timezone.utc)}))
    eff = {1: _obs(0.30, 0.00, 60, 60), 2: _obs(-0.10, 0.10, 80, 70), 3: _obs(0.20, 0.05, 64, 66), 4: _obs(0.02, 0.06, 58, 62),
           5: _obs(0.60, -0.50, 40, 45), 11: _obs(-0.20, 0.30, 55, 65), 12: _obs(0.08, 0.01, 70, 60), 21: _obs(0.25, -0.10, 62, 58)}
    return games, eff


def test_play_count_is_frozen_per_slate_and_the_conversion_grows_each_season():
    from cfb.engine import Engine

    games, data = _three_seasons()
    engine = Engine(_cfg(eff=0.5), efficiency=data)
    engine.run(games)
    xs = {round(x, 9) for _, x, _, _ in engine.eff_history}
    slate1 = 65.0  # both week-1 games use the frozen starting value, not each other's plays
    after1 = (60 + 60 + 80 + 70) / 4
    after2 = (60 + 60 + 80 + 70 + 64 + 66) / 6
    expected = {round(0.30 * slate1, 9), round(-0.20 * slate1, 9), round(0.15 * after1, 9), round(-0.04 * after2, 9)}
    assert expected <= xs  # 2021's four FBS games (the bowl is its own, later slate)
    after_bowl = (60 + 60 + 80 + 70 + 64 + 66 + 58 + 62) / 8
    assert engine.eff_diag[2021]["L_end"] == pytest.approx(after_bowl) == engine.eff_diag[2022]["L_start"]
    pairs21 = [(x, y) for s, x, y, _ in engine.eff_history if s == 2021]
    pairs22 = [(x, y) for s, x, y, _ in engine.eff_history if s == 2022]
    fit = lambda pairs: sum(x * y for x, y in pairs) / sum(x * x for x, y in pairs)
    assert engine.eff_diag[2022]["c"] == pytest.approx(fit(pairs21))
    assert engine.eff_diag[2023]["c"] == pytest.approx(fit(pairs21 + pairs22)) != engine.eff_diag[2022]["c"]
    assert engine.eff_diag[2023]["c_shares"].keys() == {"2021", "2022"}


def test_promoted_and_fcs_teams_follow_the_score_srs_prior_rules():
    from cfb.data import FCS
    from cfb.engine import Engine

    games, data = _three_seasons()
    first = Engine(_cfg(eff=0.5), efficiency=data)
    first.run({2021: games[2021]})
    both = Engine(_cfg(eff=0.5), efficiency=data)
    both.run({2021: games[2021], 2022: games[2022]})
    assert both.eff_prior["Echo"] == float(_cfg()["srs"]["new_team_prior"])  # promoted in 2022
    assert both.eff_prior[FCS] == first.eff_final[FCS]  # the shared FCS team carries its rating over


def test_an_empty_conversion_fit_after_the_first_season_stops():
    from cfb.engine import Engine

    games, data = _three_seasons()
    only_fcs = {5: data[5]}  # 2021 has no FBS-vs-FBS pair to fit 2022's conversion on
    with pytest.raises(ValueError, match="no earlier efficiency pairs"):
        Engine(_cfg(eff=0.5), efficiency=only_fcs).run({2021: games[2021], 2022: games[2022]})


def test_plays_must_match_exactly_and_rows_must_carry_their_season(season):
    games, rows = season
    off = [dict(r) for r in rows]
    off[1] = {**off[1], "defense": {**off[1]["defense"], "plays": 62.000001}}  # within the rate tolerance, but plays are counts
    assert "offense/defense mismatch in plays" in validate_season(off, games)["conflicts_fbs"][0]
    wrong_year = [{**r, "season": 2022} if r["gameId"] == 1 else r for r in rows]
    assert "season" in validate_season(wrong_year, games)["conflicts_fbs"][0]


def test_loading_refuses_an_empty_schedule_and_a_game_id_in_two_seasons(tmp_path, monkeypatch, season):
    games, rows = season
    cache = FakeCache(tmp_path)
    monkeypatch.setattr("cfb.efficiency.load_games", lambda c, seasons: {2023: games})
    fetch_advanced(FakeClient(rows), cache, 2023)
    monkeypatch.setattr("cfb.efficiency.load_games", lambda c, seasons: {2023: []})
    with pytest.raises(ConfigError, match="no 2023 schedule"):
        load_efficiency(cache, [2023])
    later = [Game(**{**g.__dict__, "season": 2024}) for g in games]
    monkeypatch.setattr("cfb.efficiency.load_games", lambda c, seasons: {s: (games if s == 2023 else later) for s in seasons})
    fetch_advanced(FakeClient([{**r, "season": 2024} for r in rows]), cache, 2024)
    with pytest.raises(ConfigError, match="more than one season"):
        load_efficiency(cache, [2023, 2024])


def test_a_gap_check_needs_the_weeks_other_games_identical(tmp_path, monkeypatch, season):
    from cfb.efficiency import check_gaps

    cache, rows = _saved_without_game_1(tmp_path, monkeypatch, season)
    revised = [{**r, "offense": {**r["offense"], "ppa": 0.11}} if r["team"] == "Charlie" else r for r in rows if r["gameId"] == 2]
    with pytest.raises(ConfigError, match="known game\\(s\\) differ"):
        check_gaps(WeekClient(revised), cache, 2023)
    assert "confirmed_gaps" not in cache.read(cache.season_path("advanced", 2023))["meta"]


def test_a_saved_file_that_failed_its_check_stops_a_multi_season_fetch(tmp_path, monkeypatch, season):
    games, rows = season
    monkeypatch.setattr("cfb.efficiency.load_games", lambda c, seasons: {2023: games})
    cache = FakeCache(tmp_path)
    with pytest.raises(ConfigError):
        fetch_advanced(FakeClient(rows[1:]), cache, 2023)
    client = FakeClient(rows)
    with pytest.raises(ConfigError, match="failed its check"):
        fetch_advanced(client, cache, 2023)
    assert client.calls == []


# ---- the scheduled job and the report, at weight 0 -----------------------------------------------------
class RecordingClient:
    def __init__(self):
        self.calls, self.remaining = [], None

    def get(self, endpoint, **params):
        self.calls.append((endpoint, tuple(sorted(params.items()))))
        return []


def _update_requests(tmp_path, monkeypatch, cfg):
    import argparse

    import cfb.__main__ as cli
    from cfb.cache import RawCache

    client = RecordingClient()
    monkeypatch.setattr(cli, "make_client", lambda c: client)
    monkeypatch.setattr(cli, "make_cache", lambda c: RawCache(tmp_path))
    monkeypatch.setattr(cli, "finish_api", lambda *a, **k: None)  # no write to data/api_calls.csv
    cli.cmd_update(argparse.Namespace(season=2026, week=None, backfill=False), cfg)
    return client.calls


def test_the_scheduled_update_makes_the_same_requests_with_the_weight_absent_or_zero(tmp_path, monkeypatch):
    absent = _update_requests(tmp_path / "a", monkeypatch, _cfg())
    zero = _update_requests(tmp_path / "b", monkeypatch, _cfg(eff=0))
    assert absent == zero and absent  # a cold cache: games for every season, roster files, lines
    assert not any(endpoint == ENDPOINT for endpoint, _ in absent)


def test_the_report_opens_on_the_latest_tuning_set_run_with_todays_settings(tmp_path, monkeypatch):
    import json as _json
    import shutil

    import cfb.experiments as experiments
    import cfb.report as report

    src = experiments.RUNS_DIR / "r059"
    runs = (("r001", 0, [2023, 2024], "tuning set"), ("r002", 0, [2023, 2024], "tuning set"),  # two of today's model
            ("r003", 0.5, [2023, 2024], "tuning set"), ("r004", 0, [2021, 2022], "context"))  # a later research run; context
    for run_id, eff, tune, cohort in runs:
        folder = tmp_path / run_id
        folder.mkdir()
        shutil.copy(src / "games.csv", folder / "games.csv")
        summary = _json.loads((src / "summary.json").read_text(encoding="utf-8"))
        summary.update(run_id=run_id, tune_seasons=tune, cohort=cohort)
        summary["config"]["model"]["blend"]["eff"] = eff
        summary["config"].setdefault("efficiency", {"margin": "per_play"})
        summary["config"]["backtest"]["tune_seasons"] = tune
        (folder / "summary.json").write_text(_json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(experiments, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(report, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(report, "holdout_looks", lambda: 0)
    assert report.build_payload()["default_run"] == "r002"  # the latest of today's model, not r003 or r004


def test_loading_refuses_a_game_id_scheduled_in_two_seasons_even_as_a_gap(tmp_path, monkeypatch, season):
    from cfb.efficiency import check_gaps

    games, rows = season
    later = [Game(**{**g.__dict__, "season": 2024}) for g in games]
    monkeypatch.setattr("cfb.efficiency.load_games", lambda c, seasons: {s: (games if s == 2023 else later) for s in seasons})
    cache = FakeCache(tmp_path)
    with pytest.raises(ConfigError):  # 2023 lacks game 1: confirmed below as a gap, so it never forms a pair
        fetch_advanced(FakeClient([r for r in rows if r["gameId"] != 1]), cache, 2023)
    check_gaps(WeekClient([r for r in rows if r["gameId"] == 2]), cache, 2023)
    fetch_advanced(FakeClient([{**r, "season": 2024} for r in rows]), cache, 2024)
    with pytest.raises(ConfigError, match="scheduled in more than one season"):
        load_efficiency(cache, [2023, 2024])
