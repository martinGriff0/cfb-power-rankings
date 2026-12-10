"""Roadmap item 4: the registered 2025 holdout look, on made-up games only (2025 itself is never read)."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone

import pytest

import cfb.experiments as experiments
from cfb import item4
from cfb.config import ConfigError, load_config
from cfb.data import FCS, Game
from cfb.item4 import IncompleteInput, holdout_decision, match_problems

TOTAL_COLUMNS = ("model_total", "actual_total", "line_total", "total_error", "line_total_error", "total_edge")


def game(gid, season, week, home, away, hp, ap):
    return Game(id=gid, season=season, week=week, season_type="regular",
                start=datetime(season, 9, 1, 17, tzinfo=timezone.utc) + timedelta(days=7 * week), neutral=False,
                conference_game=False, home=home, away=away, home_name=home, away_name=away, home_conf="X", away_conf="X",
                home_points=hp, away_points=ap, completed=True)


# ---- spread-only rows and metrics -------------------------------------------------------------------
def test_spread_only_rows_and_metrics_carry_no_totals():
    from cfb.backtest import evaluation_rows
    from cfb.metrics import compute

    games = {2021: [game(1, 2021, 1, "A", "B", 31, 20), game(2, 2021, 2, "C", "D", 17, 24)],
             2022: [game(11, 2022, 1, "A", "C", 28, 27), game(12, 2022, 2, "B", "D", 10, 35)]}
    cfg = load_config()
    normal = evaluation_rows(cfg, games, {}, [2022], [2022], None, None)
    spread_only = evaluation_rows(cfg, games, {}, [2022], [2022], None, None, spreads_only=True)
    assert all(r["actual_total"] is not None for r in normal)  # control: totals are normally recorded
    for r in spread_only:
        assert all(r[k] is None for k in TOTAL_COLUMNS) and r["ou_pick"] == r["ou_result"] == ""
        assert r["model_margin"] is not None and r["split"] == "holdout"
    assert [r["model_margin"] for r in spread_only] == [r["model_margin"] for r in normal]  # spreads untouched
    metrics = compute(spread_only, cfg, spreads_only=True)
    assert not any("total" in key for split in metrics.values() for group in split.values() for key in group)


# ---- the parity rule and item 1's rule -----------------------------------------------------------------
def rows(errors, finals=None):
    finals = finals or [3] * len(errors)
    return [{"game_id": i, "model_margin": round(f + e, 2), "actual_margin": f, "model_error": round(e, 2),
             "home": f"H{i}", "away": f"A{i}"} for i, (e, f) in enumerate(zip(errors, finals))]


def test_parity_needs_the_same_games_predictions_and_finals():
    stored = rows([1.5, -2.25, 4.0])
    assert match_problems(rows([1.5, -2.25, 4.0]), stored, "x") == []
    assert "prediction differs" in " ".join(match_problems(rows([1.5, -2.24, 4.0]), stored, "x"))  # one cent
    assert "game ids differ" in " ".join(match_problems(rows([1.5, -2.25]), stored, "x"))
    assert "final margin differs" in " ".join(match_problems(rows([1.5, -2.25, 4.0], [3, 3, 7]), stored, "x"))
    assert "repeated game ids" in " ".join(match_problems(rows([1.5, -2.25, 4.0]) + rows([1.5]), stored, "x"))


def test_item_1s_rule_at_its_boundary():
    def pair(ref, arms):
        return rows([ref] * len(arms)), rows(arms)

    assert holdout_decision(*pair(10.00, [9.00, 10.00, 9.00, 10.00]))[0] == "pass"  # upper end -0.01
    assert holdout_decision(*pair(10.00, [9.01, 10.01, 9.01, 10.01]))[0] == "not passed"  # upper end exactly 0
    assert holdout_decision(*pair(10.00, [9.50] * 4))[0] == "inconclusive"  # no spread: no usable interval


# ---- 2025 stays sealed until the authorized look ----------------------------------------------------------
class FakeCache:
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


def season_2025():
    games = [game(1, 2025, 1, "A", "B", 45, 3), game(2, 2025, 1, "C", "D", 21, 20)]
    data = []
    for g, (hp, ap) in zip(games, ((0.4, 60), (0.1, 62))):
        common = {"gameId": g.id, "season": 2025, "week": 1, "seasonType": "regular"}
        off_h = {"ppa": hp, "plays": ap, "totalPPA": hp * ap, "successRate": 0.5}
        off_a = {"ppa": -0.1, "plays": 58, "totalPPA": -0.1 * 58, "successRate": 0.4}
        data += [{**common, "team": g.home_name, "opponent": g.away_name, "offense": off_h, "defense": off_a},
                 {**common, "team": g.away_name, "opponent": g.home_name, "offense": off_a, "defense": off_h}]
    return games, data


def test_the_sealed_season_is_fetched_only_for_the_authorized_look(tmp_path, monkeypatch):
    from cfb.efficiency import check_gaps, fetch_advanced, load_efficiency

    games, data = season_2025()
    monkeypatch.setattr("cfb.efficiency.load_games", lambda cache, seasons: {s: games for s in seasons})
    cache = FakeCache(tmp_path)
    client = Client(data)
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 10)
    with pytest.raises(ConfigError, match="sealed holdout"):
        fetch_advanced(client, cache, 2025)
    assert client.calls == []
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 11)  # the one pre-registered request is spent
    with pytest.raises(ConfigError, match="11 requests already made"):
        fetch_advanced(client, cache, 2025, holdout_look=True)
    monkeypatch.setattr("cfb.efficiency.attempts_logged", lambda *a, **k: 10)
    fetch_advanced(client, cache, 2025, holdout_look=True)
    assert len(client.calls) == 1
    meta = cache.read(cache.season_path("advanced", 2025))["meta"]["validation"]
    assert meta["ok"] and meta["plays_per_offense_close"] is None and meta["plays_per_offense_blowout"] is None
    with pytest.raises(ConfigError, match="read only by item 4's registered look"):
        load_efficiency(cache, [2025])
    assert set(load_efficiency(cache, [2025], allow_sealed=True)[0]) == {1, 2}
    with pytest.raises(ConfigError, match="isn't pre-registered"):
        check_gaps(client, cache, 2025)


# ---- the look, end to end, with every 2025 input made up -----------------------------------------------
def dev_rows(eff):
    out = []
    for i in range(40):
        f = 3 + i % 7
        err = round(4.0 + (i % 5) - (0.3 if eff else 0.0), 2)
        out.append({"game_id": 2023000 + i, "split": "tune", "season": 2023, "model_margin": round(f + err, 2),
                    "actual_margin": f, "model_error": err, "home": f"T{i % 9}", "away": f"T{(i + 4) % 9}"})
    return out


def look_rows(eff, shift=0.0, drop=0):
    out = []
    for i in range(240 - drop):
        f = 3 + i % 11
        err = 4.0 + (i % 9)
        if eff:
            err = err - 0.6 + 0.08 * ((i % 24) % 5 - 2) + 0.03 * (i % 4 - 1.5)
        err = round(err + shift, 2)
        out.append({"game_id": 2025000 + i, "split": "holdout", "season": 2025, "model_margin": round(f + err, 2),
                    "actual_margin": f, "model_error": err, "home": f"T{i % 24}", "away": f"T{(i * 7 + 5) % 24 or 1}"})
    return out


@pytest.fixture
def world(monkeypatch, tmp_path):
    state = {"looks": 2, "have_2025": True, "reference_shift": 0.0, "arm_drop": 0, "r052_error": None, "calls": [], "saved": [],
             "logged": [], "replaced": [], "rendered": 0, "rows_read": []}
    r052 = [dict(r) for r in look_rows(False)]

    def evaluation_rows(cfg, games, lines, eval_seasons, holdout_seasons=(), roster=None, totals=None, efficiency=None,
                        diagnostics=None, spreads_only=False):
        """Follows the real evaluator: only evaluated seasons give rows; holdout seasons must be evaluated."""
        assert set(holdout_seasons) <= set(eval_seasons) and spreads_only
        eff = float(cfg["model"]["blend"].get("eff", 0) or 0)
        state["calls"].append((eff, tuple(eval_seasons), tuple(holdout_seasons)))
        out = dev_rows(eff) if 2023 in eval_seasons else []
        if 2025 in eval_seasons:
            out += look_rows(eff, 0.0 if eff else state["reference_shift"], state["arm_drop"] if eff else 0)
        return out

    def load_rows(run_id):
        state["rows_read"].append(run_id)
        if run_id == "r052" and state["r052_error"]:
            raise state["r052_error"]
        return {"r061": dev_rows(0), "r062": dev_rows(0.5), "r052": r052 + dev_rows(0)}[run_id]

    class Cache:
        def __init__(self, root):
            pass

        def season_path(self, kind, year):
            return (kind, year)

        def read(self, path):
            return {} if state["have_2025"] else None

    monkeypatch.setattr(experiments, "git_commit", lambda: "c145282")
    monkeypatch.setattr(experiments, "holdout_looks", lambda: state["looks"])
    monkeypatch.setattr(experiments, "next_run_id", lambda: "r075")
    monkeypatch.setattr(experiments, "save_run", lambda summary, rows: state["saved"].append((summary, rows)))
    monkeypatch.setattr(experiments, "append_log", lambda entry: state["logged"].append(entry))
    monkeypatch.setattr(experiments, "replace_log_entry", lambda entry: state["replaced"].append(entry))
    monkeypatch.setattr(experiments, "log_entry", lambda summary: summary)
    monkeypatch.setattr("cfb.backtest.evaluation_rows", evaluation_rows)
    monkeypatch.setattr("cfb.efficiency.load_efficiency", lambda cache, seasons, allow_sealed=False: ({}, []))
    monkeypatch.setattr("cfb.lines.load_lines", lambda *a, **k: {})
    monkeypatch.setattr("cfb.metrics.compute", lambda rows, cfg, spreads_only=False: {"spreads_only": spreads_only})
    monkeypatch.setattr(item4, "load_summary", lambda rid: {"holdout_seasons": [2025], "holdout_evaluated": True})
    monkeypatch.setattr(item4, "summary_problems", lambda *a: [])
    monkeypatch.setattr(item4, "load_rows", load_rows)
    monkeypatch.setattr(item4, "load_games", lambda cache, seasons: {})
    monkeypatch.setattr(item4, "RawCache", Cache)
    state["run"] = lambda dry=False: item4.holdout_look(
        dry, roster_for=lambda cache, seasons, cfg: (None, []), render=lambda: state.__setitem__("rendered", state["rendered"] + 1),
        out=lambda *_: None)
    return state


def test_a_failed_check_stops_before_anything_about_2025(world):
    world["looks"] = 3
    with pytest.raises(IncompleteInput, match="registered as the third"):
        world["run"]()
    assert world["calls"] == [] and world["saved"] == [] and world["logged"] == [] and world["rows_read"] == []


def test_a_dry_run_checks_the_frozen_models_and_never_reads_2025(world):
    world["have_2025"] = False
    assert world["run"](dry=True) == "ready to fetch"
    assert all(2025 not in seasons for _, seasons, _ in world["calls"])
    assert "r052" not in world["rows_read"] and world["saved"] == [] and world["logged"] == []


def test_the_look_is_counted_before_any_2025_evaluation(world):
    world["r052_error"] = RuntimeError("disk failure")
    with pytest.raises(RuntimeError):
        world["run"]()
    (started, rows), = world["saved"]
    assert started["item4_holdout"]["verdict"] == "started" and started["holdout_evaluated"] and rows == []
    assert len(world["logged"]) == 1 and world["replaced"] == []  # counted as the third look, never completed


def test_a_parity_mismatch_ends_the_look_inconclusive_before_scoring(world):
    world["reference_shift"] = 0.01  # today's model off r052 by one cent everywhere
    assert world["run"]() == "inconclusive"
    assert not any(eff and 2025 in seasons for eff, seasons, _ in world["calls"])  # the arm never ran on 2025
    final, rows = world["saved"][-1]
    assert rows == [] and final["games"] == 0 and final["holdout_evaluated"]
    assert final["item4_holdout"]["verdict"] == "inconclusive" and "prediction differs" in final["item4_holdout"]["reason"]
    assert len(world["logged"]) == 1 and len(world["replaced"]) == 1  # one log row: started, then completed


def test_the_arm_must_cover_exactly_the_matched_games(world):
    world["arm_drop"] = 1
    assert world["run"]() == "inconclusive"
    assert "game ids differ" in world["saved"][-1][0]["item4_holdout"]["reason"]


def test_an_exact_parity_match_leads_to_item_1s_rule_without_totals(world):
    assert world["run"]() == "pass"  # the made-up arm gains about 0.6 with a team structure
    final, rows = world["saved"][-1]
    assert final["item4_holdout"]["verdict"] == "pass" and final["item4_holdout"]["high"] < 0
    assert final["metrics"] == {"spreads_only": True} and final["total_line_source"].startswith("not graded")
    assert final["holdout_evaluated"] and final["config"]["model"]["blend"]["eff"] == 0.5
    assert sum(r["split"] == "holdout" for r in rows) == 240
    assert len(world["logged"]) == 1 and len(world["replaced"]) == 1 and world["rendered"] == 1


# ---- the full path with the REAL evaluator, on made-up seasons 2019-2025 -----------------------------------
def made_up_league():
    from cfb.efficiency import EffObs, Side

    teams = [f"U{i}" for i in range(12)]
    strength = {t: (i - 5.5) * 2.0 for i, t in enumerate(teams)}
    games, eff, gid = {}, {}, 1
    for season in range(2019, 2026):
        games[season] = []
        for week in range(1, 11):
            rest = teams[1:]
            order = [teams[0]] + rest[week % 11:] + rest[:week % 11]
            for k in range(6):
                home, away = order[k], order[11 - k]
                margin = round(strength[home] - strength[away] + 2.5 + ((gid * 37) % 21 - 10) / 2)
                hp, ap = (21 + margin, 21) if margin >= 0 else (21, 21 - margin)
                games[season].append(game(gid, season, week, home, away, hp, ap))
                d = margin / 60 + ((gid * 13) % 7 - 3) / 100
                eff[gid] = EffObs(Side(0.1 + d / 2, 62, (0.1 + d / 2) * 62, 0.45), Side(0.1 - d / 2, 64, (0.1 - d / 2) * 64, 0.42))
                gid += 1
    return games, eff


def test_the_full_look_with_the_real_evaluator(monkeypatch):
    import json

    from cfb.backtest import evaluation_rows

    cfg = load_config()
    arm_cfg = json.loads(json.dumps(cfg))
    arm_cfg["model"]["blend"]["eff"] = 0.5
    games, eff = made_up_league()
    dev = {s: games[s] for s in range(2019, 2025)}
    stored = {  # produced exactly as the backtests produced r061, r062 and r052
        "r061": evaluation_rows(cfg, dev, {}, [2023, 2024], [], None, None),
        "r062": evaluation_rows(arm_cfg, dev, {}, [2023, 2024], [], None, None, eff),
        "r052": evaluation_rows(cfg, games, {}, [2023, 2024, 2025], [2025], None, None),
    }
    saved, logged, replaced = [], [], []

    class Cache:
        def __init__(self, root):
            pass

        def season_path(self, kind, year):
            return (kind, year)

        def read(self, path):
            return {}

    monkeypatch.setattr(experiments, "git_commit", lambda: "c145282")
    monkeypatch.setattr(experiments, "holdout_looks", lambda: 2)
    monkeypatch.setattr(experiments, "next_run_id", lambda: "r075")
    monkeypatch.setattr(experiments, "save_run", lambda summary, rows: saved.append((summary, rows)))
    monkeypatch.setattr(experiments, "append_log", logged.append)
    monkeypatch.setattr(experiments, "replace_log_entry", replaced.append)
    monkeypatch.setattr(experiments, "log_entry", lambda summary: summary)
    monkeypatch.setattr("cfb.efficiency.load_efficiency", lambda cache, seasons, allow_sealed=False: (eff, []))
    monkeypatch.setattr("cfb.lines.load_lines", lambda *a, **k: {})
    monkeypatch.setattr(item4, "load_summary", lambda rid: {"holdout_seasons": [2025], "holdout_evaluated": True})
    monkeypatch.setattr(item4, "summary_problems", lambda *a: [])
    monkeypatch.setattr(item4, "load_rows", lambda rid: [dict(r) for r in stored[rid]])
    monkeypatch.setattr(item4, "load_games", lambda cache, seasons: {s: games[s] for s in seasons})
    monkeypatch.setattr(item4, "RawCache", Cache)
    lines = []
    result = item4.holdout_look(False, roster_for=lambda cache, seasons, cfg: (None, []), out=lines.append)
    final, rows = saved[-1]
    look = final["item4_holdout"]
    assert result in ("pass", "not passed") and look["verdict"] == result and look["n"] == 60  # every 2025 game scored
    holdout = [r for r in rows if r["split"] == "holdout"]
    assert len(holdout) == 60 and {r["game_id"] for r in holdout} == {r["game_id"] for r in stored["r052"] if r["split"] == "holdout"}
    assert all(r[k] is None for r in rows for k in TOTAL_COLUMNS)
    assert not any("total" in key for split in final["metrics"].values() for group in split.values() for key in group)
    assert len(logged) == 1 and len(replaced) == 1 and any(line.startswith("VERDICT:") for line in lines)


def test_the_evaluator_refuses_a_holdout_season_it_wouldnt_replay():
    from cfb.backtest import evaluation_rows

    games, _ = made_up_league()
    with pytest.raises(ValueError, match="must also be among the evaluated seasons"):
        evaluation_rows(load_config(), games, {}, [2023, 2024], [2025], None, None)
