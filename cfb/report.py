"""Render docs/backtest.html: one self-contained page (data embedded, no build step).

The page gets every logged run (config, metrics, per-game predictions) as JSON inside a
<script type="application/json"> tag; all charts and the compare view are computed in the
browser from that. Per-game data is stored once in a shared game table, and each run only
carries its predicted margins aligned to it, which keeps the file small.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import ROOT, flatten, load_config
from .experiments import (
    RUNS_DIR, cohort, cohort_label, existing_run_ids, games_fingerprint, holdout_looks, implied_settings, line_fingerprint,
    load_rows, load_summary,
)  # fmt: skip
from .lines import source_summary
from .metrics import group_label
from .timeutil import iso, utcnow

TEMPLATE = Path(__file__).parent / "templates" / "backtest.html"
OUT_PATH = ROOT / "docs" / "backtest.html"
GAME_FIELDS = ("id", "season", "week", "type", "date", "home", "away", "neutral", "conf", "actual", "line", "src", "split")


def config_diff(flat: dict, extra_seasons, current: dict) -> dict:
    """{key: [this run's value, current value, implied?]} for every setting where they differ. A setting
    added after the run counts only where we know what the run effectively used (implied_settings)."""
    implied = implied_settings(flat, extra_seasons)
    used = {**implied, **flat}
    return {k: [used[k], current[k], k in implied] for k in sorted(set(current) & set(used)) if used[k] != current[k]}


def build_payload() -> dict:
    cfg = load_config()
    current = flatten(cfg)
    games: dict[str, list] = {k: [] for k in GAME_FIELDS}
    index: dict[int, int] = {}
    runs, preds = [], {}
    group_keys: list[str] = []
    sources: dict[str, int] = {}  # line sources ("Bovada closing", ...) stored as small codes: equality is all the page needs
    for run_id in existing_run_ids():
        if not (RUNS_DIR / run_id / "summary.json").exists():
            continue
        s = load_summary(run_id)
        if not s.get("games"):  # an item 4 holdout look that ended before scoring: logged, nothing to show
            continue
        flat = flatten(s["config"])
        run_preds: dict[int, float] = {}
        # Each game is stored once, with the first run's line, line source and final margin; a run that
        # differs keeps its own value here, so every per-run figure and comparison uses that run's own.
        line_diff: dict[int, float | None] = {}
        src_diff: dict[int, int] = {}
        actual_diff: dict[int, int] = {}
        rows = load_rows(run_id)
        by_split: dict[str, list[dict]] = {}
        for r in rows:
            by_split.setdefault(r["split"], []).append(r)
        for r in rows:
            src = sources.setdefault(f"{r['line_provider']} {r['line_kind']}" if r.get("line_provider") else "", len(sources))
            i = index.get(r["game_id"])
            if i is None:
                i = index[r["game_id"]] = len(games["id"])
                for key, value in (
                    ("id", r["game_id"]), ("season", r["season"]), ("week", r["week"]),
                    ("type", "P" if r["season_type"] == "postseason" else "R"), ("date", r["date"]),
                    ("home", r["home"]), ("away", r["away"]), ("neutral", r["neutral"]),
                    ("conf", r["conference_game"]), ("actual", r["actual_margin"]),
                    ("line", r["line_margin"]), ("src", src), ("split", r["split"]),
                ):  # fmt: skip
                    games[key].append(value)
            else:
                if games["line"][i] != r["line_margin"]:  # this run used a different line config
                    line_diff[i] = r["line_margin"]
                if games["src"][i] != src:
                    src_diff[i] = src
                if games["actual"][i] != r["actual_margin"]:  # a corrected final score
                    actual_diff[i] = r["actual_margin"]
            run_preds[i] = r["model_margin"]
        preds[run_id] = run_preds
        for split in s["metrics"].values():
            group_keys += [k for k in split if k not in group_keys]
        runs.append(
            {
                "id": run_id,
                "timestamp": s["timestamp"],
                "commit": s["git_commit"],
                "note": s["note"],
                "sweep": s["sweep"],
                "tune": s["tune_seasons"],
                "holdout": s["holdout_seasons"],
                "extra": s.get("extra_seasons") or [],
                "lines": s["line_source"],
                "total_lines": s.get("total_line_source") or "",
                "games": s["games"],
                "config": flat,
                "diff": config_diff(flat, s.get("extra_seasons"), current),
                "implied": implied_settings(flat, s.get("extra_seasons")),
                "cohort": cohort(s, cfg["backtest"]["tune_seasons"]),
                "cohort_label": cohort_label(s, cfg["backtest"]["tune_seasons"]),
                "games_fp": {k: games_fingerprint(v) for k, v in by_split.items()},  # same value = same games, same outcomes
                "line_fp": {k: line_fingerprint(v) for k, v in by_split.items()},  # ... and the same lines
                "line_src": {k: source_summary(v) for k, v in by_split.items()},
                "line_diff": line_diff,
                "src_diff": src_diff,
                "actual_diff": actual_diff,
                "metrics": s["metrics"],
            }
        )
    n = len(games["id"])
    tuning = [r["id"] for r in runs if r["cohort"] == "tuning set"]
    live = [r["id"] for r in runs if r["cohort"] == "tuning set" and not r["diff"]]
    seasons = [g for g in group_keys if g.startswith("s") and g[1:].isdigit()]
    others = [g for g in group_keys if g not in seasons]
    ordered = others[:1] + sorted(seasons) + others[1:]  # "all", seasons, then the rest
    return {
        "generated": iso(utcnow()),
        "tune_seasons": cfg["backtest"]["tune_seasons"],
        "holdout_seasons": cfg["backtest"]["holdout_seasons"],
        "holdout_looks": holdout_looks(),
        "holdout_warn_after": cfg["backtest"]["holdout_warn_after"],
        "line_note": f"{cfg['lines']['providers'][0]} {cfg['lines']['prefer']} spread; extra data: TeamRankings closing spread",
        "edges": cfg["report"]["edge_thresholds"],
        "groups": [{"key": k, "label": group_label(k, cfg)} for k in ordered],
        # the latest tuning-set run with today's settings, so a research run never becomes the landing view
        "default_run": live[-1] if live else (tuning[-1] if tuning else (runs[-1]["id"] if runs else None)),
        "sources": sorted(sources, key=sources.get),  # code -> line source
        "runs": runs,
        "games": games,
        "preds": {rid: [p.get(i) for i in range(n)] for rid, p in preds.items()},
    }


def render_backtest_report(out_path: Path = OUT_PATH) -> Path:
    payload = json.dumps(build_payload(), ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")  # keep any "</script>" in team names/notes inert
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8", newline="\n")
    return out_path
