"""Roadmap item 4: the 2026 replication (pre-registered in the README, 2026-12-10, signed off by the owner).

    python -m cfb item4-replication [--dry-run]

Two frozen models: today's model is ``config.yaml`` at commit ``CONFIG_COMMIT``, and the arm changes
only ``model.blend.eff`` to 0.5. Offline and spread-only: both replay 2019-2026 with every season's
efficiency data as history (2025 included, never graded) and grade only 2026. Order:
  1. checks that read no 2026 efficiency data: the pinned config, a clean commit, and positive evidence
     that 2026 is over (the national championship present, final and latest; the postseason files
     fetched after it and final; every game final), with the postseason listed for the owner;
  2. both frozen models must reproduce r061 and r062 exactly on 2023-24 (a dry run stops here);
  3. the replication itself, recorded as two runs with role notes and the inputs pinned by hash.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from typing import Callable

import yaml

from .cache import RawCache
from .config import CONFIG_PATH, ROOT, flatten, load_config
from .data import load_games
from .experiments import load_rows
from .item4 import ARM_EFF, DEV_TUNE, IncompleteInput, TUNE, clean_commit, describe, exact_change, expected_games, \
    match_problems, row_text, upper_below
from .timeutil import iso, parse_time, utcnow

SEASON = 2026
CONFIG_COMMIT = "fbd5839"  # "today's model", as pre-registered
CONTEXT_POSTSEASON = {2024: 46, 2025: 46}  # earlier seasons' postseason game counts: context only
CHAMPIONSHIP = "national championship"
OUTCOMES = ("inconclusive", "replication confirmed", "directionally consistent", "not replicated")


# ---- step 1: checks that read no 2026 efficiency data ------------------------------------------------
def completeness(cache: RawCache, season: int = SEASON) -> tuple[list[str], list[dict]]:
    """Positive evidence that the season is over. Returns (problems, the postseason list); no problem
    means complete. Reads only the cached schedule (game records and their files' fetch metadata)."""
    raw = cache.records("games", season)
    problems: list[str] = []
    post = sorted((r for r in raw if r.get("seasonType") == "postseason"), key=lambda r: (r.get("startDate") or "", r["id"]))
    champs = [r for r in post if CHAMPIONSHIP in (r.get("notes") or "").lower()]
    if len(champs) != 1:
        problems.append(f"{len(champs)} national championship games on file (exactly one is needed)")
    else:
        champ = champs[0]
        if not (champ.get("completed") and champ.get("homePoints") is not None and champ.get("awayPoints") is not None):
            problems.append("the national championship isn't final")
        latest = max(raw, key=lambda r: (r.get("startDate") or "", r["id"]))
        if latest["id"] != champ["id"]:
            problems.append("the national championship isn't the season's latest game")
        kickoff = parse_time(champ["startDate"])
        metas = {k: m for k, m in cache.cached_weeks("games", season).items() if k[0] == "postseason"}
        stale = sorted(f"{k[0]} week {k[1]}" for k, m in metas.items()
                       if not m.get("all_final") or parse_time(m["fetched_at"]) <= kickoff)
        if not metas or stale:
            problems.append(f"the postseason files aren't all fetched after the championship and final ({', '.join(stale) or 'none on file'})")
    games = load_games(cache, [season]).get(season) or []
    unplayed = sorted(g.id for g in games if not g.played)
    if not games:
        problems.append(f"no {season} schedule on file")
    if unplayed:
        problems.append(f"{len(unplayed)} game(s) not final, e.g. {unplayed[:5]}")
    listing = [{"date": (r.get("startDate") or "")[:10], "name": r.get("notes") or "", "home": r.get("homeTeam"),
                "away": r.get("awayTeam"), "home_points": r.get("homePoints"), "away_points": r.get("awayPoints"),
                "final": bool(r.get("completed"))} for r in post]
    return problems, listing


def pinned_config_problems(show: Callable[[str], str] | None = None) -> list[str]:
    """Today's model is config.yaml at CONFIG_COMMIT: the file in use must have the same settings."""
    def git_show(spec: str) -> str:
        return subprocess.run(["git", "show", spec], cwd=ROOT, capture_output=True, text=True, check=True).stdout

    try:
        pinned = yaml.safe_load((show or git_show)(f"{CONFIG_COMMIT}:config.yaml"))
    except (OSError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        return [f"can't read config.yaml at {CONFIG_COMMIT}: {exc}"]
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        current = yaml.safe_load(fh)
    differs = sorted(k for k in set(flatten(pinned)) | set(flatten(current)) if flatten(pinned).get(k) != flatten(current).get(k))
    return [f"config.yaml differs from {CONFIG_COMMIT} in {differs}"] if differs else []


def settings_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(flatten(cfg), sort_keys=True, default=str).encode()).hexdigest()


def outcome(c: dict) -> str:
    """One reading each (pre-registered): unusable interval -> inconclusive, whatever the estimate;
    upper end strictly below 0 -> confirmed; estimate below 0 otherwise -> directionally consistent;
    estimate 0 or above -> not replicated. Exact hundredths throughout."""
    if not c["usable"]:
        return "inconclusive"
    if upper_below(c, 0):
        return "replication confirmed"
    return "directionally consistent" if c["total"] < 0 else "not replicated"


def input_pins(cache: RawCache, seasons: range) -> dict:
    """sha256 of every efficiency file (as recorded at fetch) and of the lagged talent inputs."""
    pins: dict = {"efficiency": {}, "talent": {}}
    for s in seasons:
        obj = cache.read(cache.season_path("advanced", s))
        pins["efficiency"][str(s)] = obj["meta"].get("sha256") if obj else None
        path = cache.season_path("talent", s - 1)
        pins["talent"][str(s - 1)] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return pins


# ---- the path ---------------------------------------------------------------------------------------
def replication(dry_run: bool, roster_for: Callable, render: Callable = lambda: None, out: Callable = print) -> str:
    from .backtest import evaluation_rows
    from .efficiency import load_efficiency
    from .experiments import append_log, git_commit, line_fingerprint, log_entry, next_run_id, save_run
    from .lines import load_lines, source_summary
    from .metrics import compute

    cfg = load_config()
    cache = RawCache(ROOT / cfg["data"]["raw_dir"])
    problems = pinned_config_problems()
    if float(cfg["model"]["blend"].get("eff", 0) or 0) != 0:
        problems.append("config.yaml isn't today's model (model.blend.eff must be 0)")
    commit = git_commit()
    if not clean_commit(commit):
        problems.append(f"the model code or config isn't committed ({commit})")
    missing, listing = completeness(cache)
    out(f"{SEASON} postseason on file ({len(listing)} games; for context, "
        + ", ".join(f"{y}: {n}" for y, n in CONTEXT_POSTSEASON.items()) + "):")
    for g in listing:
        score = f"{g['home_points']}-{g['away_points']}" if g["final"] else "not final"
        out(f"  {g['date']}  {g['home']} vs {g['away']}  {score}  {g['name']}")
    out("Season complete: " + ("yes" if not missing else "NO (" + "; ".join(missing) + ")"))
    problems += missing
    if problems and not dry_run:
        raise IncompleteInput("the replication can't start (no 2026 efficiency data read, nothing logged): " + "; ".join(problems))

    arm_cfg = json.loads(json.dumps(cfg))
    arm_cfg["model"]["blend"]["eff"] = ARM_EFF
    first = int(cfg["seasons"]["first"])
    dev = range(first, max(TUNE) + 1)
    eff_dev, _ = load_efficiency(cache, dev, allow_sealed=True)
    games_dev = load_games(cache, dev)
    roster_dev, _ = roster_for(cache, dev, cfg)
    lines_dev = load_lines(cache, list(TUNE), cfg["lines"])
    for rid, run_cfg, eff in ((DEV_TUNE[0], cfg, None), (DEV_TUNE[1], arm_cfg, eff_dev)):
        found = match_problems(evaluation_rows(run_cfg, games_dev, lines_dev, list(TUNE), [], roster_dev, None, eff, None,
                                               spreads_only=True), load_rows(rid), f"{rid} (2023-24)")
        if found:
            raise IncompleteInput("the frozen models don't reproduce the graded runs: " + "; ".join(found))
    out(f"Frozen models reproduce {DEV_TUNE[0]} and {DEV_TUNE[1]} exactly on 2023-24.")
    have = cache.read(cache.season_path("advanced", SEASON)) is not None
    if dry_run:
        state = "ready" if not problems and have else ("ready to fetch" if not problems else "not ready")
        out(f"Dry run: {state}. {SEASON} efficiency data: " + ("fetched." if have else
            f"not fetched (the one request, once the owner confirms the list: python -m cfb fetch --season {SEASON} --advanced --replication)."))
        if problems:
            out("Not ready: " + "; ".join(problems))
        return state
    if not have:
        raise IncompleteInput(f"no {SEASON} efficiency data: python -m cfb fetch --season {SEASON} --advanced --replication")

    seasons = range(first, SEASON + 1)
    eff_all, _ = load_efficiency(cache, seasons, allow_sealed=True)  # 2025 as history only
    games = load_games(cache, seasons)
    roster, _ = roster_for(cache, seasons, cfg)
    lines = load_lines(cache, [SEASON], cfg["lines"])
    diag: dict = {}
    reference = evaluation_rows(cfg, games, lines, [SEASON], [], roster, None, None, None, spreads_only=True)
    arm = evaluation_rows(arm_cfg, games, lines, [SEASON], [], roster, None, eff_all, diag, spreads_only=True)
    expected = expected_games(cfg, (SEASON,))
    checks = []
    for label, rows in (("today's model", reference), ("the arm", arm)):
        if {r["game_id"] for r in rows} != set(expected) or len(rows) != len(expected):
            checks.append(f"{label} doesn't hold exactly the {SEASON} games")
    checks += match_problems(arm, reference, f"the arm vs today's model ({SEASON})", predictions=False)
    if line_fingerprint(reference) != line_fingerprint(arm):
        checks.append("the two runs used different lines")
    if checks:
        raise IncompleteInput("the replication stopped before scoring: " + "; ".join(checks))
    ref_by = {r["game_id"]: r for r in reference}
    arm_by = {r["game_id"]: r for r in arm}
    c = exact_change(ref_by, arm_by, sorted(ref_by))
    result = outcome(c)
    pins = {"config_commit": CONFIG_COMMIT, "settings_hash_reference": settings_hash(cfg), "settings_hash_arm": settings_hash(arm_cfg),
            **input_pins(cache, seasons)}
    record = {"outcome": result, "n": c["n"], "mean": c["mean"], "low": c["low"], "high": c["high"], "pins": pins}
    for role, run_cfg, rows, extra in (("REFERENCE, today's model", cfg, reference, {}),
                                       ("ARM, SRS/Elo/efficiency thirds", arm_cfg, arm, {"item4_replication": record,
                                        "efficiency": {"margin": "per_play", "seasons": {str(k): v for k, v in sorted(diag.items())}}})):
        summary = {"run_id": next_run_id(), "timestamp": iso(utcnow()), "git_commit": commit,
                   "note": f"item 4 replication (retrospective): {role}, {SEASON}", "sweep": "", "tune_seasons": [SEASON],
                   "holdout_seasons": [], "holdout_evaluated": False, "cohort": "context", "extra_seasons": [],
                   "line_source": source_summary(rows), "total_line_source": "not graded: spread-only replication",
                   "roster_notes": [], "games": len(rows), "seconds": 0, "config": run_cfg,
                   "metrics": compute(rows, run_cfg, spreads_only=True), **extra}
        save_run(summary, rows)
        append_log(log_entry(summary))
        out(f"Run {summary['run_id']} logged: {summary['note']}")
    render()
    out(row_text(f"{SEASON}", describe(ref_by, arm_by, sorted(ref_by))))
    out(f"OUTCOME: {result.upper()} (activation stays a separate owner decision)")
    return result
