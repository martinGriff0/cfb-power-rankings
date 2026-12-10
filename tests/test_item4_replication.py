"""Roadmap item 4: the 2026 replication, on fictional seasons and a fictional on-disk cache only.

No real 2026 efficiency data is read and no CFBD request is made: the client here is a stand-in."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import cfb.experiments as experiments
from cfb import replication as rep
from cfb.api import log_calls
from cfb.cache import RawCache
from cfb.config import CONFIG_PATH, ConfigError, load_config
from cfb.data import Game
from cfb.efficiency import ENDPOINT, REPLICATION_ORDINAL, REPLICATION_SEASON, EffObs, Side
from cfb.item4 import IncompleteInput, exact_change

TOTAL_COLUMNS = ("model_total", "actual_total", "line_total", "total_error", "line_total_error", "total_edge")
TEAMS = {name: i + 1 for i, name in enumerate(["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"])}
TITLE = "College Football Playoff National Championship Presented by AT&T"


def test_the_replication_season_and_request_are_fixed():
    assert rep.SEASON == REPLICATION_SEASON == 2026 and REPLICATION_ORDINAL == 12


def test_only_the_title_game_itself_counts_as_the_championship():
    for notes in (TITLE, "CFP National Championship presented by AT&T", "College Football Playoff National Championship"):
        assert rep.is_title_game(notes), notes
    for notes in ("Preview of next year's national championship", "Rose Bowl Game (College Football Playoff Semifinal)",
                  "FCS National Championship", "", None):
        assert not rep.is_title_game(notes), notes


# ---- a fictional 2026 schedule on disk ----------------------------------------------------------------------
def record(gid, week, home, away, day, stype="regular", notes=None, completed=True, hp=24, ap=17):
    start = datetime(2026, 8, 29, 19, tzinfo=timezone.utc) + timedelta(days=day)
    return {"id": gid, "season": 2026, "week": week, "seasonType": stype, "startDate": start.isoformat().replace("+00:00", "Z"),
            "neutralSite": stype == "postseason", "conferenceGame": False, "homeTeam": home, "awayTeam": away,
            "homeId": TEAMS[home], "awayId": TEAMS[away], "homeClassification": "fbs", "awayClassification": "fbs",
            "homeConference": "X", "awayConference": "X", "homePoints": hp if completed else None,
            "awayPoints": ap if completed else None, "completed": completed, "notes": notes}


def schedule(title=TITLE, title_final=True, late_extra=False, unplayed=False):
    recs = [record(1, 1, "Alpha", "Bravo", 0), record(2, 1, "Charlie", "Delta", 0, completed=not unplayed),
            record(3, 2, "Echo", "Foxtrot", 7), record(4, 1, "Alpha", "Charlie", 120, "postseason", "Some Bowl"),
            record(5, 1, "Bravo", "Delta", 140, "postseason", title, completed=title_final)]
    if late_extra:
        recs.append(record(6, 1, "Echo", "Foxtrot", 150, "postseason", "A later bowl"))
    return recs


def write_schedule(cache: RawCache, recs, post_fetched="2027-01-25T12:00:00Z", post_final=True):
    groups: dict = {}
    for r in recs:
        groups.setdefault((r["seasonType"], r["week"]), []).append(r)
    for key, group in groups.items():
        post = key[0] == "postseason"
        meta = {"fetched_at": post_fetched if post else "2026-12-01T00:00:00Z", "week_end": None, "records": len(group),
                "all_final": (post_final if post else True) and all(r["completed"] for r in group)}
        cache.write(cache.week_path("games", 2026, key), meta, group)


def test_a_finished_season_with_a_final_title_game_is_complete(tmp_path):
    cache = RawCache(tmp_path)
    write_schedule(cache, schedule())
    problems, listing = rep.completeness(cache)
    assert problems == [] and [g["id"] for g in listing] == [4, 5]


@pytest.mark.parametrize("recs, kwargs, expected", [
    (schedule(title="Preview of next year's national championship"), {}, "0 College Football Playoff"),
    (schedule(title_final=False), {}, "isn't final"),
    (schedule(late_extra=True), {}, "isn't the season's latest game"),
    (schedule(), {"post_fetched": "2027-01-10T00:00:00Z"}, "fetched after the championship"),
    (schedule(), {"post_final": False}, "fetched after the championship"),
    (schedule(unplayed=True), {}, "not final: [2]"),
])
def test_anything_short_of_positive_evidence_isnt_complete(tmp_path, recs, kwargs, expected):
    cache = RawCache(tmp_path)
    write_schedule(cache, recs, **kwargs)
    problems, _ = rep.completeness(cache)
    assert any(expected in p for p in problems), problems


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

    def missing(spec):
        raise subprocess.CalledProcessError(128, ["git", "show", spec], stderr="fatal: invalid object name 'fbd5839'")

    problems = rep.pinned_config_problems(show=missing)
    assert len(problems) == 1 and problems[0].startswith(f"can't read config.yaml at {rep.CONFIG_COMMIT}")


# ---- the one request, through the command line, on a fictional on-disk cache ---------------------------------
def advanced_rows(recs):
    out = []
    for r in recs:
        if not r["completed"]:
            continue
        common = {"gameId": r["id"], "season": 2026, "week": r["week"], "seasonType": r["seasonType"]}
        h = {"ppa": 0.2, "plays": 60, "totalPPA": 12.0, "successRate": 0.45}
        a = {"ppa": 0.1, "plays": 62, "totalPPA": 6.2, "successRate": 0.40}
        out += [{**common, "team": r["homeTeam"], "opponent": r["awayTeam"], "offense": h, "defense": a},
                {**common, "team": r["awayTeam"], "opponent": r["homeTeam"], "offense": a, "defense": h}]
    return out


class StandInClient:
    """Stands in for the CFBD client: records each request; never touches the network."""

    def __init__(self, rows, delay=0.0):
        self.rows, self.delay, self.calls, self.remaining = rows, delay, [], None
        self.lock = threading.Lock()

    def get(self, endpoint, **params):
        from cfb.api import CallRecord

        with self.lock:
            self.calls.append(CallRecord(endpoint, dict(params)))
        time.sleep(self.delay)
        return self.rows


def ledger_with(path: Path, n: int) -> None:
    lines = ["timestamp_utc,command,calls,remaining,requests"]
    lines += [f"2026-12-10T15:00:{i:02d}Z,fetch,1,900,\"{ENDPOINT}?year=2019,seasonType=both\"" for i in range(n)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def cli(tmp_path, monkeypatch):
    import cfb.__main__ as main_mod

    cache = RawCache(tmp_path / "raw")
    recs = schedule()
    write_schedule(cache, recs)
    ledger = tmp_path / "api_calls.csv"
    ledger_with(ledger, 11)
    client = StandInClient(advanced_rows(recs))
    monkeypatch.setattr("cfb.efficiency.LEDGER", ledger)
    ready = {"extra": []}
    monkeypatch.setattr(rep, "ready_problems", lambda c, cfg, roster_for, out: (lambda p, l: (p + ready["extra"], l))(*rep.completeness(c)))
    monkeypatch.setattr(main_mod, "make_cache", lambda cfg: cache)
    monkeypatch.setattr(main_mod, "make_client", lambda cfg: client)
    monkeypatch.setattr(main_mod, "finish_api", lambda c, command: log_calls(c, command, path=ledger))
    return {"cache": cache, "client": client, "ledger": ledger, "recs": recs, "ready": ready, "client_box": main_mod,
            "run": lambda *args: main_mod.main(["fetch", "--season", "2026", "--advanced", *args])}


def digest_of(cache):
    return rep.manifest_digest(rep.schedule_manifest(cache))


def test_the_request_needs_the_owners_confirmed_manifest_and_is_made_once(cli, capsys):
    from cfb.efficiency import attempts_logged

    digest = digest_of(cli["cache"])
    assert cli["run"]("--replication", "--dry-run") == 0
    out = capsys.readouterr().out
    assert f"Manifest: {digest}" in out and "would be refused: no owner-confirmed manifest" in out and TITLE in out
    assert cli["run"]("--replication", "--dry-run", "--confirmed", digest) == 0
    assert "would be made" in capsys.readouterr().out and cli["client"].calls == []
    assert cli["run"]("--replication", "--confirmed", "0123456789abcdef") == 2  # not the confirmed list
    assert cli["run"]("--replication") == 2  # no confirmation at all
    assert cli["client"].calls == []
    assert cli["run"]("--replication", "--confirmed", digest) == 0
    assert len(cli["client"].calls) == 1
    assert cli["client"].calls[0].params == {"year": 2026, "seasonType": "both", "excludeGarbageTime": "true"}
    saved = cli["cache"].read(cli["cache"].season_path("advanced", 2026))
    assert saved["meta"]["replication"]["ordinal"] == 12 and saved["meta"]["replication"]["manifest"] == digest
    reservation = json.loads(rep.reservation_path(cli["cache"]).read_text(encoding="utf-8"))
    assert reservation["ordinal"] == 12 and reservation["manifest"] == digest
    assert attempts_logged() == 12  # the ledger recorded it
    assert cli["run"]("--replication", "--confirmed", digest) == 2  # never twice
    assert len(cli["client"].calls) == 1


def test_no_other_path_or_ledger_state_admits_a_2026_request(cli):
    from cfb.efficiency import PARAMS, fetch_advanced, request_allowed

    with pytest.raises(ConfigError, match="only by the pre-registered replication request"):
        fetch_advanced(cli["client"], cli["cache"], 2026)  # the ordinary fetch: refused outright
    cli["ledger"].unlink()  # a checkout with no ledger at all
    with pytest.raises(ConfigError, match="only by the pre-registered replication request"):
        fetch_advanced(cli["client"], cli["cache"], 2026)
    for used in (0, 3, 11):  # whatever the ledger says, no 2026 request passes without the flag
        assert not request_allowed(used, {"year": 2026, **PARAMS})
        assert not request_allowed(used, {"year": 2026, "week": 1, **PARAMS})
    assert [request_allowed(used, {"year": 2026, **PARAMS}, replication=True) for used in (10, 11, 12)] == [False, True, False]
    digest = digest_of(cli["cache"])
    assert cli["run"]("--replication", "--confirmed", digest) == 2  # 0 logged, not 11
    ledger_with(cli["ledger"], 3)  # a shortened ledger
    assert cli["run"]("--replication", "--confirmed", digest) == 2
    ledger_with(cli["ledger"], 11)
    assert cli["run"]("--replication", "--lines", "--confirmed", digest) == 2  # nothing else in that command
    assert cli["client"].calls == []


def test_a_schedule_changed_after_confirmation_is_refused(cli):
    digest = digest_of(cli["cache"])
    recs = [dict(r) for r in cli["recs"]]
    recs[2]["homePoints"] = 31  # a corrected score after the owner confirmed the list
    write_schedule(cli["cache"], recs)
    assert cli["run"]("--replication", "--confirmed", digest) == 2
    assert cli["client"].calls == []


def test_the_request_isnt_reserved_when_the_scoring_couldnt_use_it(cli):
    digest = digest_of(cli["cache"])
    cli["ready"]["extra"] = ["history efficiency data isn't usable: no 2019 efficiency data"]
    assert cli["run"]("--replication", "--confirmed", digest) == 2
    assert cli["client"].calls == [] and not rep.reservation_path(cli["cache"]).exists()


def test_a_client_that_cant_send_doesnt_spend_the_request(cli, monkeypatch):
    from cfb.api import ApiError
    from cfb.efficiency import attempts_logged

    class NoKey(StandInClient):
        def _connect(self):
            raise ApiError("CFBD_API_KEY is not set")

    no_key = NoKey(advanced_rows(cli["recs"]))
    monkeypatch.setattr(cli["client_box"], "make_client", lambda cfg: no_key)
    assert cli["run"]("--replication", "--confirmed", digest_of(cli["cache"])) == 2
    assert no_key.calls == [] and not rep.reservation_path(cli["cache"]).exists() and attempts_logged() == 11


def test_simultaneous_fetches_make_exactly_one_request(cli):
    digest = digest_of(cli["cache"])
    slow = StandInClient(advanced_rows(cli["recs"]), delay=0.3)
    start, errors = threading.Barrier(2), []

    def attempt():
        start.wait()
        try:
            rep.fetch_replication(slow, cli["cache"], digest, out=lambda *_: None)
        except ConfigError as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(slow.calls) == 1 and len(errors) == 1 and "reserved" in errors[0]


# ---- the scoring run, with the real evaluator on fictional 2019-2026 ------------------------------------------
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
def world(tmp_path, monkeypatch):
    from cfb.backtest import evaluation_rows

    cfg = load_config()
    arm_cfg = json.loads(json.dumps(cfg))
    arm_cfg["model"]["blend"]["eff"] = 0.5
    games, eff = league()
    dev = {y: games[y] for y in range(2019, 2025)}
    stored = {"r061": evaluation_rows(cfg, dev, {}, [2023, 2024], [], None, None),
              "r062": evaluation_rows(arm_cfg, dev, {}, [2023, 2024], [], None, None, eff)}
    raw = tmp_path / "raw"
    (raw / "advanced").mkdir(parents=True)
    f2026 = raw / "advanced" / "2026.json"
    f2026.write_text("{}", encoding="utf-8")
    digest = "feedfacecafebeef"
    (raw / "advanced" / "2026.request.json").write_text(json.dumps({"ordinal": 12, "manifest": digest}), encoding="utf-8")
    state = {"read_2026": 0, "lines_calls": [], "dirty": [], "notes": [], "receipt": {"ordinal": 12, "manifest": digest},
             "fail_save": None, "dry": False}

    class Cache:
        def __init__(self, root):
            self.raw_dir = raw

        def season_path(self, kind, year):
            return raw / kind / f"{year}.json"

        def read(self, path):
            if Path(path) == f2026:
                assert not state["dry"], "a dry run must not open the 2026 file"
                state["read_2026"] += 1
                return {"meta": {"replication": state["receipt"], "sha256": "x"}, "data": []}
            return None

    def load_lines(cache, seasons, lines_cfg, fallback=True, final_only=False):
        state["lines_calls"].append((list(seasons), lines_cfg, fallback, final_only))
        return {}

    state["load_lines"] = load_lines

    real_save = experiments.save_run

    def save_run(summary, rows):
        if state["fail_save"] == summary["run_id"]:
            state["fail_save"] = None
            raise RuntimeError("interrupted")
        return real_save(summary, rows)

    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(experiments, "RUNS_DIR", runs)
    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "log.csv")
    monkeypatch.setattr(experiments, "save_run", save_run)
    monkeypatch.setattr(experiments, "git_commit", lambda: "abc1234")
    monkeypatch.setattr(rep, "STATE_PATH", tmp_path / "item4-replication.json")
    monkeypatch.setattr(rep, "LOCK_PATH", tmp_path / "item4-replication.lock")
    monkeypatch.setattr(rep, "pinned_config_problems", lambda show=None: [])
    monkeypatch.setattr(rep, "completeness", lambda cache, season=2026: ([], []))
    monkeypatch.setattr(rep, "schedule_manifest", lambda cache, season=2026, first=2019: {"fixed": True})
    monkeypatch.setattr(rep, "manifest_digest", lambda manifest: digest)
    monkeypatch.setattr(rep, "uncommitted_inputs", lambda: state["dirty"])
    monkeypatch.setattr(rep, "RawCache", Cache)
    monkeypatch.setattr(rep, "load_games", lambda cache, seasons: {y: games[y] for y in seasons})
    monkeypatch.setattr(rep, "load_rows", lambda rid: [dict(r) for r in stored[rid]])
    monkeypatch.setattr(rep, "expected_games", lambda cfg, seasons: {g.id: g for y in seasons for g in games[y]})
    monkeypatch.setattr(rep, "input_pins", lambda cache, seasons: {"efficiency": {}, "talent": {}})
    monkeypatch.setattr("cfb.efficiency.load_efficiency", lambda cache, seasons, allow_sealed=False: (eff, []))
    monkeypatch.setattr("cfb.lines.load_lines", load_lines)

    def no_totals(*a, **k):
        raise AssertionError("the spread-only path must not fit totals")

    monkeypatch.setattr("cfb.engine.solve_totals", no_totals)
    state["run"] = lambda dry=False, resume=False: rep.replication(dry, roster_for=lambda cache, seasons, cfg: (None, state["notes"]),
                                                                  out=lambda *_: None, resume=resume)
    state["runs"], state["digest"] = runs, digest
    return state


def saved_summary(world, run_id):
    return json.loads((world["runs"] / run_id / "summary.json").read_text(encoding="utf-8"))


def test_the_replication_grades_only_2026_spread_only_on_bovada_closing(world):
    result = world["run"]()
    assert result in rep.OUTCOMES
    st = json.loads(rep.STATE_PATH.read_text(encoding="utf-8"))
    assert st["status"] == "complete" and st["outcome"] == result
    ref, arm = saved_summary(world, st["reference"]), saved_summary(world, st["arm"])
    assert ref["note"].endswith("REFERENCE, today's model, 2026") and arm["note"].endswith("ARM, SRS/Elo/efficiency thirds, 2026")
    for s in (ref, arm):
        rec = s["item4_replication"]
        assert rec["outcome"] == result and rec["n"] == 60 and set(rec["pins"]["settings"]) == {"reference", "arm"}
        assert not any("total" in k for split in s["metrics"].values() for group in split.values() for k in group)
    rows = experiments.load_rows(st["arm"])
    assert {r["season"] for r in rows} == {2026} and all(r[k] is None for r in rows for k in TOTAL_COLUMNS)
    assert "2025" in arm["efficiency"]["seasons"]  # history replayed with its efficiency data
    assert world["lines_calls"][-1] == ([2026], rep.BOVADA_CLOSING, False, True)  # final Bovada closing quotes only
    assert len(experiments.read_log()) == 2
    with pytest.raises(IncompleteInput, match="doesn't run twice"):
        world["run"]()


def test_an_interrupted_run_resumes_into_the_same_two_ids(world):
    first_ids = ("r001", "r002")
    world["fail_save"] = first_ids[1]  # stop after the reference is saved and logged
    with pytest.raises(RuntimeError, match="interrupted"):
        world["run"]()
    st = json.loads(rep.STATE_PATH.read_text(encoding="utf-8"))
    assert (st["status"], st["reference"], st["arm"]) == ("started", *first_ids)
    assert [r["run_id"] for r in experiments.read_log()] == ["r001"]
    with pytest.raises(IncompleteInput, match="in progress or was interrupted"):  # never by accident
        world["run"]()
    world["run"](resume=True)
    st = json.loads(rep.STATE_PATH.read_text(encoding="utf-8"))
    assert (st["status"], st["reference"], st["arm"]) == ("complete", *first_ids)
    assert [r["run_id"] for r in experiments.read_log()] == ["r001", "r002"]  # one row each, no second pair
    assert sorted(p.name for p in world["runs"].iterdir()) == ["r001", "r002"]


@pytest.mark.parametrize("change, expected", [
    ({"dirty": [" M data/raw/lines/2026/postseason_w01.json"]}, "inputs aren't committed"),
    ({"receipt": {"ordinal": 12, "manifest": "0000000000000000"}}, "isn't request 12's receipt"),
    ({"receipt": {"ordinal": 11, "manifest": "feedfacecafebeef"}}, "isn't request 12's receipt"),
    ({"notes": ["2026: talent (2025) missing, returning 0/12"]}, "lagged talent"),
])
def test_the_run_stops_before_scoring_when_inputs_cant_be_vouched_for(world, change, expected):
    world.update(change)
    with pytest.raises(IncompleteInput, match=expected):
        world["run"]()
    assert experiments.read_log() == [] and list(world["runs"].iterdir()) == []  # nothing reserved, saved or logged
    assert not rep.STATE_PATH.exists()


def test_a_dry_run_checks_presence_only_and_reads_no_2026_data(world):
    world["dry"] = True
    assert world["run"](dry=True) == "fetched"
    assert world["read_2026"] == 0 and experiments.read_log() == []


def test_a_resume_while_the_scorer_is_still_running_is_refused(world, monkeypatch):
    """The reviewer's case: --resume starts while the original scorer is still active."""
    paused, release, results = threading.Event(), threading.Event(), {}
    real_lines = world["load_lines"]

    def slow_lines(*a, **k):
        if k.get("final_only"):  # the scoring phase's own call, made while the lock is held
            paused.set()
            release.wait(5)
        return real_lines(*a, **k)

    monkeypatch.setattr("cfb.lines.load_lines", slow_lines)

    def first():
        results["first"] = world["run"]()

    a = threading.Thread(target=first)
    a.start()
    try:
        assert paused.wait(5)
        with pytest.raises(IncompleteInput, match="another replication scorer is running"):
            world["run"](resume=True)  # the reviewer's case: the lock refuses it
        with pytest.raises(IncompleteInput, match="another replication scorer is running|in progress or was interrupted"):
            world["run"]()
    finally:
        release.set()
        a.join(10)
    assert results["first"] in rep.OUTCOMES
    assert [r["run_id"] for r in experiments.read_log()] == ["r001", "r002"]  # one pair, logged once


def test_an_interruption_while_writing_the_state_leaves_nothing_that_blocks_recovery(world, monkeypatch):
    real_write = rep.write_state
    calls = {"n": 0}

    def failing_write(state):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("interrupted while recording the start")
        return real_write(state)

    monkeypatch.setattr(rep, "write_state", failing_write)
    with pytest.raises(RuntimeError, match="interrupted while recording"):
        world["run"]()
    assert not rep.STATE_PATH.exists() and list(world["runs"].iterdir()) == []  # no marker, no empty run folders
    assert world["run"]() in rep.OUTCOMES  # recovery needs nothing special
    assert [r["run_id"] for r in experiments.read_log()] == ["r001", "r002"]


def test_a_resume_with_changed_inputs_is_refused(world):
    rep.STATE_PATH.write_text(json.dumps({"status": "started", "reference": "r001", "arm": "r002", "pins": {"other": 1}}),
                              encoding="utf-8")
    with pytest.raises(IncompleteInput, match="inputs have changed since it started"):
        world["run"](resume=True)


def test_an_unreadable_state_file_stops_everything(world):
    rep.STATE_PATH.write_text("", encoding="utf-8")
    with pytest.raises(IncompleteInput, match="unreadable"):
        world["run"]()


def test_spread_only_replays_hold_no_total_at_all():
    from cfb.engine import Engine

    games, _ = league()
    engine = Engine(load_config(), fit_totals=False)
    engine.run({2019: games[2019]})
    assert engine.played and all(g.total is None for g in engine.played)


def test_only_quotes_cached_after_the_final_count(tmp_path):
    from cfb.lines import load_lines

    cache = RawCache(tmp_path)
    quote = [{"provider": "Bovada", "spread": -3.5, "spreadOpen": -3.0}]
    cache.write(cache.week_path("lines", 2026, ("regular", 1)), {"fetched_at": "x", "records": 2, "all_final": False}, [
        {"id": 1, "homeScore": 24, "awayScore": 17, "lines": quote},
        {"id": 2, "homeScore": None, "awayScore": None, "lines": quote},  # cached before the game finished
    ])
    assert set(load_lines(cache, [2026], rep.BOVADA_CLOSING, fallback=False)) == {1, 2}
    assert set(load_lines(cache, [2026], rep.BOVADA_CLOSING, fallback=False, final_only=True)) == {1}


def test_an_interrupted_log_rewrite_keeps_every_logged_row(tmp_path, monkeypatch):
    import csv

    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "log.csv")
    experiments.append_log({"run_id": "r001", "note": "a"})
    experiments.append_log({"run_id": "r002", "note": "b"})

    def broken(self, rows):
        raise RuntimeError("interrupted mid-write")

    monkeypatch.setattr(csv.DictWriter, "writerows", broken)
    with pytest.raises(RuntimeError):
        experiments.append_log({"run_id": "r003", "note": "c"})
    monkeypatch.undo()
    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "log.csv")
    assert [r["run_id"] for r in experiments.read_log()] == ["r001", "r002"]


# ---- request 12 is bound to the pinned configuration --------------------------------------------------------
def test_the_replication_commands_refuse_any_config_override(cli, tmp_path):
    import shutil

    import cfb.__main__ as main_mod

    digest = digest_of(cli["cache"])
    assert cli["run"]("--replication", "--confirmed", digest, "--set", "data.max_calls_per_run=0") == 2
    other = tmp_path / "other.yaml"
    shutil.copy(CONFIG_PATH, other)
    assert main_mod.main(["--config", str(other), "fetch", "--season", "2026", "--advanced", "--replication", "--confirmed", digest]) == 2
    assert main_mod.main(["--config", str(other), "item4-replication", "--dry-run"]) == 2
    assert cli["client"].calls == [] and not rep.reservation_path(cli["cache"]).exists()


def test_a_client_limited_to_no_request_is_refused_before_reserving(cli, monkeypatch):
    from cfb.api import CFBDClient

    zero = CFBDClient("not-a-real-key", max_calls=0)
    assert rep.client_problems(zero) and "allows no request" in rep.client_problems(zero)[0]
    assert rep.client_problems(CFBDClient("not-a-real-key", max_calls=40)) == []
    assert "isn't ready" in rep.client_problems(CFBDClient(None))[0]  # no API key
