"""Roadmap item 4: the 2026 replication path, on fictional seasons only (no real 2026 efficiency data)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

import cfb.experiments as experiments
from cfb import replication as rep
from cfb.config import CONFIG_PATH, ConfigError, load_config
from cfb.data import Game
from cfb.efficiency import REPLICATION_SEASON, EffObs, Side, fetch_advanced
from cfb.item4 import IncompleteInput, exact_change

TOTAL_COLUMNS = ("model_total", "actual_total", "line_total", "total_error", "line_total_error", "total_edge")


def test_the_replication_season_is_the_same_everywhere():
    assert rep.SEASON == REPLICATION_SEASON == 2026


# ---- completeness: positive evidence that the season is over -----------------------------------------
def record(gid, week, home, away, day, stype="regular", notes=None, completed=True, hp=24, ap=17):
    start = datetime(2026, 8, 29, 19, tzinfo=timezone.utc) + timedelta(days=day)
    return {"id": gid, "season": 2026, "week": week, "seasonType": stype, "startDate": start.isoformat().replace("+00:00", "Z"),
            "neutralSite": stype == "postseason", "conferenceGame": False, "homeTeam": home, "awayTeam": away, "homeId": hash(home) % 10**6,
            "awayId": hash(away) % 10**6, "homeClassification": "fbs", "awayClassification": "fbs", "homeConference": "X",
            "awayConference": "X", "homePoints": hp if completed else None, "awayPoints": ap if completed else None,
            "completed": completed, "notes": notes}


class ScheduleCache:
    def __init__(self, records, fetched_at="2027-01-25T12:00:00Z", all_final=True):
        self.recs, self.fetched_at, self.all_final = records, fetched_at, all_final

    def records(self, kind, season):
        return [dict(r) for r in self.recs] if kind == "games" else []

    def cached_weeks(self, kind, season):
        return {("regular", 1): {"fetched_at": "2026-12-01T00:00:00Z", "all_final": True},
                ("postseason", 1): {"fetched_at": self.fetched_at, "all_final": self.all_final}}


def season(champ_notes="College Football Playoff National Championship Presented by AT&T", champ_final=True, extra_late=False,
           unplayed=False):
    recs = [record(1, 1, "Alpha", "Bravo", 0), record(2, 1, "Charlie", "Delta", 0, completed=not unplayed),
            record(3, 1, "Alpha", "Charlie", 120, "postseason", "Some Bowl"),
            record(4, 1, "Bravo", "Delta", 140, "postseason", champ_notes, completed=champ_final)]
    if extra_late:
        recs.append(record(5, 1, "Echo", "Foxtrot", 150, "postseason", "A later bowl"))
    return recs


def test_a_finished_season_with_a_final_championship_is_complete():
    problems, listing = rep.completeness(ScheduleCache(season()))
    assert problems == [] and len(listing) == 2 and listing[-1]["name"].startswith("College Football Playoff National")


@pytest.mark.parametrize("cache, expected", [
    (ScheduleCache(season(champ_notes="Rose Bowl")), "0 national championship games"),
    (ScheduleCache(season(champ_final=False)), "isn't final"),
    (ScheduleCache(season(extra_late=True)), "isn't the season's latest game"),
    (ScheduleCache(season(), fetched_at="2027-01-10T00:00:00Z"), "fetched after the championship"),
    (ScheduleCache(season(), all_final=False), "fetched after the championship"),
    (ScheduleCache(season(unplayed=True)), "not final"),
])
def test_anything_short_of_positive_evidence_isnt_complete(cache, expected):
    problems, _ = rep.completeness(cache)
    assert any(expected in p for p in problems), problems


# ---- one reading per outcome --------------------------------------------------------------------------
def pair(ref, arms):
    ids = list(range(len(arms)))
    base = {i: {"model_error": ref, "model_margin": ref, "actual_margin": 0, "home": f"H{i}", "away": f"A{i}"} for i in ids}
    arm = {i: {"model_error": a, "model_margin": a, "actual_margin": 0, "home": f"H{i}", "away": f"A{i}"} for i, a in enumerate(arms)}
    return exact_change(base, arm, ids)


def test_each_outcome_has_one_reading():
    assert rep.outcome(pair(10.00, [9.00, 10.00, 9.00, 10.00])) == "replication confirmed"  # upper end -0.01
    assert rep.outcome(pair(10.00, [9.01, 10.01, 9.01, 10.01])) == "directionally consistent"  # upper end exactly 0
    assert rep.outcome(pair(10.00, [9.50, 10.50, 9.50, 10.50])) == "not replicated"  # estimate exactly 0
    assert rep.outcome(pair(10.00, [10.40, 9.80, 10.40, 9.80])) == "not replicated"  # estimate above 0
    assert rep.outcome(pair(10.00, [9.00] * 4)) == "inconclusive"  # a clear gain, but no usable interval


def test_todays_model_is_pinned_to_the_registered_commit():
    """Self-contained: the pinned file is injected, so this passes in the scheduled job's depth-1
    checkout (no fbd5839 there) and after any legitimate later config edit. The replication command
    itself reads the real commit and stays strict."""
    import subprocess

    text = CONFIG_PATH.read_text(encoding="utf-8")
    assert rep.pinned_config_problems(show=lambda spec: text) == []
    changed = text.replace("mov_cap: 28 # margins", "mov_cap: 21 # margins", 1)
    assert changed != text and "srs.mov_cap" in rep.pinned_config_problems(show=lambda spec: changed)[0]

    def missing(spec):  # the historical object isn't in this checkout
        raise subprocess.CalledProcessError(128, ["git", "show", spec], stderr="fatal: invalid object name 'fbd5839'")

    problems = rep.pinned_config_problems(show=missing)
    assert len(problems) == 1 and problems[0].startswith(f"can't read config.yaml at {rep.CONFIG_COMMIT}")


# ---- the one request -------------------------------------------------------------------------------------
class FileCache:
    def __init__(self, tmp_path):
        self.tmp = tmp_path

    def season_path(self, kind, year):
        return self.tmp / kind / f"{year}.json"

    read = staticmethod(__import__("cfb.cache", fromlist=["RawCache"]).RawCache.read)
    write = staticmethod(__import__("cfb.cache", fromlist=["RawCache"]).RawCache.write)


class Client:
    def __init__(self, data):
        self.data, self.calls = data, []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        return self.data


def test_the_one_request_needs_the_flag_a_complete_season_and_room_under_the_ceiling(tmp_path, monkeypatch):
    g = Game(id=7, season=2026, week=1, season_type="regular", start=datetime(2026, 9, 1, tzinfo=timezone.utc), neutral=False,
             conference_game=False, home="Alpha", away="Bravo", home_name="Alpha", away_name="Bravo", home_conf="X", away_conf="X",
             home_points=21, away_points=14, completed=True)
    off = {"ppa": 0.1, "plays": 60, "totalPPA": 6.0, "successRate": 0.45}
    rows = [{"gameId": 7, "season": 2026, "week": 1, "seasonType": "regular", "team": "Alpha", "opponent": "Bravo", "offense": off, "defense": off},
            {"gameId": 7, "season": 2026, "week": 1, "seasonType": "regular", "team": "Bravo", "opponent": "Alpha", "offense": off, "defense": off}]
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {s: [g] for s in seasons})
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 11)
    cache, client = FileCache(tmp_path), Client(rows)
    with pytest.raises(ConfigError, match="11 requests already made"):  # without the flag: the cap
        fetch_advanced(client, cache, 2026)
    monkeypatch.setattr(rep, "completeness", lambda cache, season=2026: (["the national championship isn't final"], []))
    with pytest.raises(ConfigError, match="isn't shown complete"):
        fetch_advanced(client, cache, 2026, replication=True)
    with pytest.raises(ConfigError, match="isn't shown complete"):  # the dry run says so too, not "would fetch"
        fetch_advanced(client, cache, 2026, dry_run=True, replication=True)
    assert client.calls == []
    monkeypatch.setattr(rep, "completeness", lambda cache, season=2026: ([], []))
    with pytest.raises(ConfigError, match="for 2026 only"):
        fetch_advanced(client, cache, 2024, replication=True)
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 12)
    with pytest.raises(ConfigError, match="12 requests already made"):
        fetch_advanced(client, cache, 2026, replication=True)
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 11)
    fetch_advanced(client, cache, 2026, replication=True)
    assert len(client.calls) == 1 and client.calls[0][1]["year"] == 2026


# ---- the path, end to end, with the real evaluator on fictional 2019-2026 -----------------------------------
def league():
    teams = [f"U{i}" for i in range(12)]
    strength = {t: (i - 5.5) * 2.0 for i, t in enumerate(teams)}
    games, eff, gid = {}, {}, 1
    for year in range(2019, 2027):
        games[year] = []
        for week in range(1, 11):
            rest = teams[1:]
            order = [teams[0]] + rest[week % 11:] + rest[:week % 11]
            for k in range(6):
                home, away = order[k], order[11 - k]
                margin = round(strength[home] - strength[away] + 2.5 + ((gid * 37) % 21 - 10) / 2)
                hp, ap = (21 + margin, 21) if margin >= 0 else (21, 21 - margin)
                games[year].append(Game(id=gid, season=year, week=week, season_type="regular",
                                        start=datetime(year, 9, 1, 17, tzinfo=timezone.utc) + timedelta(days=7 * week), neutral=False,
                                        conference_game=False, home=home, away=away, home_name=home, away_name=away, home_conf="X",
                                        away_conf="X", home_points=hp, away_points=ap, completed=True))
                d = margin / 60 + ((gid * 13) % 7 - 3) / 100
                eff[gid] = EffObs(Side(0.1 + d / 2, 62, (0.1 + d / 2) * 62, 0.45), Side(0.1 - d / 2, 64, (0.1 - d / 2) * 64, 0.42))
                gid += 1
    return games, eff


@pytest.fixture
def world(monkeypatch):
    from cfb.backtest import evaluation_rows

    cfg = load_config()
    arm_cfg = json.loads(json.dumps(cfg))
    arm_cfg["model"]["blend"]["eff"] = 0.5
    games, eff = league()
    dev = {y: games[y] for y in range(2019, 2025)}
    stored = {"r061": evaluation_rows(cfg, dev, {}, [2023, 2024], [], None, None),
              "r062": evaluation_rows(arm_cfg, dev, {}, [2023, 2024], [], None, None, eff)}
    state = {"saved": [], "logged": [], "ids": iter(["r076", "r077"]), "complete": True, "have_2026": True}

    class Cache:
        def __init__(self, root):
            pass

        def season_path(self, kind, year):
            return (kind, year)

        def read(self, path):
            return {} if state["have_2026"] else None

    listing = [{"date": "2027-01-19", "name": "College Football Playoff National Championship", "home": "U1", "away": "U2",
                "home_points": 30, "away_points": 27, "final": True}]
    monkeypatch.setattr(rep, "pinned_config_problems", lambda show=None: [])
    monkeypatch.setattr(rep, "completeness", lambda cache, season=2026: ([] if state["complete"] else ["the national championship isn't final"], listing))
    monkeypatch.setattr(rep, "RawCache", Cache)
    monkeypatch.setattr(rep, "load_games", lambda cache, seasons: {y: games[y] for y in seasons})
    monkeypatch.setattr(rep, "load_rows", lambda rid: [dict(r) for r in stored[rid]])
    monkeypatch.setattr(rep, "expected_games", lambda cfg, seasons: {g.id: g for y in seasons for g in games[y]})
    monkeypatch.setattr(rep, "input_pins", lambda cache, seasons: {"efficiency": {}, "talent": {}})
    monkeypatch.setattr(experiments, "git_commit", lambda: "fbd5839")
    monkeypatch.setattr(experiments, "next_run_id", lambda: next(state["ids"]))
    monkeypatch.setattr(experiments, "save_run", lambda summary, rows: state["saved"].append((summary, rows)))
    monkeypatch.setattr(experiments, "append_log", state["logged"].append)
    monkeypatch.setattr(experiments, "log_entry", lambda summary: summary)
    monkeypatch.setattr("cfb.efficiency.load_efficiency", lambda cache, seasons, allow_sealed=False: (eff, []))
    monkeypatch.setattr("cfb.lines.load_lines", lambda *a, **k: {})
    state["run"] = lambda dry=False: rep.replication(dry, roster_for=lambda cache, seasons, cfg: (None, []), out=lambda *_: None)
    return state


def test_the_replication_grades_only_2026_with_2025_as_history(world):
    result = world["run"]()
    assert result in rep.OUTCOMES
    (ref, ref_rows), (arm, arm_rows) = world["saved"]
    assert ref["note"].endswith("REFERENCE, today's model, 2026") and arm["note"].endswith("ARM, SRS/Elo/efficiency thirds, 2026")
    for rows in (ref_rows, arm_rows):
        assert {r["season"] for r in rows} == {2026} and len(rows) == 60  # only 2026 graded, every game
        assert all(r[k] is None for r in rows for k in TOTAL_COLUMNS)
    assert "2025" in arm["efficiency"]["seasons"]  # 2025 was replayed as history, with its efficiency data
    record = arm["item4_replication"]
    assert record["outcome"] == result and record["n"] == 60 and record["pins"]["config_commit"] == "fbd5839"
    assert record["pins"]["settings_hash_reference"] != record["pins"]["settings_hash_arm"]
    assert not any("total" in key for split in arm["metrics"].values() for group in split.values() for key in group)
    assert len(world["logged"]) == 2 and ref["holdout_evaluated"] is False


def test_an_incomplete_season_stops_the_run_and_a_dry_run_says_so(world):
    world["complete"] = False
    with pytest.raises(IncompleteInput, match="isn't final"):
        world["run"]()
    assert world["saved"] == []
    world["have_2026"] = False
    assert world["run"](dry=True) == "not ready" and world["saved"] == []
    world["complete"] = True
    assert world["run"](dry=True) == "ready to fetch"
