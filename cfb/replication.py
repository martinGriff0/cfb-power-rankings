"""Roadmap item 4: the 2026 replication (pre-registered in the README, 2026-12-10, signed off by the owner).

    python -m cfb item4-replication [--dry-run]
    python -m cfb fetch --season 2026 --advanced --replication [--confirmed MANIFEST] [--dry-run]

Two frozen models: today's model is ``config.yaml`` at commit ``CONFIG_COMMIT``, and the arm changes only
``model.blend.eff`` to 0.5. Offline and spread-only: both replay 2019-2026 with every season's
efficiency data as history (2025 included, never graded) and grade only 2026; no total is fitted,
predicted, stored, printed or reported.

The one request (exactly the 12th item 4 request) is made only from the cache, with no schedule
refresh, and only when: the season is shown complete; the request ledger shows exactly eleven earlier
requests; the owner has confirmed this exact schedule-and-input manifest (its hash, ``--confirmed``);
and a reservation file is created exclusively before sending, so a second command, a retry or a lost
process can't spend it again. The scoring run checks that the 2026 file came from that request for
the same manifest, that every input is committed, and records its pins before evaluating; its two run
records are reserved up front, so an interrupted run resumes into the same ids and a finished one
can't run twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Callable

import yaml

from .cache import RawCache
from .config import CONFIG_PATH, ROOT, ConfigError, flatten, load_config
from .data import load_games
from .experiments import load_rows
from .item4 import ARM_EFF, DEV_TUNE, IncompleteInput, TUNE, clean_commit, describe, exact_change, expected_games, \
    match_problems, row_text, upper_below
from .timeutil import iso, parse_time, utcnow

SEASON = 2026  # = cfb.efficiency.REPLICATION_SEASON
CONFIG_COMMIT = "fbd5839"  # "today's model", as pre-registered
CONTEXT_POSTSEASON = {2024: 46, 2025: 46}  # earlier seasons' postseason game counts: context only
TITLE = re.compile(r"^(college football playoff|cfp) national championship\b", re.IGNORECASE)  # the title game itself
OUTCOMES = ("inconclusive", "replication confirmed", "directionally consistent", "not replicated")
BOVADA_CLOSING = {"providers": ["Bovada"], "prefer": "closing"}  # with fallback off: nothing else counts for ATS
STATE_PATH = ROOT / "experiments" / "item4-replication.json"  # the run pair: reserved ids, status, outcome


def is_title_game(notes: str | None) -> bool:
    return bool(TITLE.match((notes or "").strip()))


def _canon(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


# ---- evidence that the season is over, and the manifest the owner confirms -----------------------------
def completeness(cache: RawCache, season: int = SEASON) -> tuple[list[str], list[dict]]:
    """Positive evidence that the season is over, from the cached schedule only. Returns (problems,
    the postseason list); no problem means complete."""
    raw = cache.records("games", season)
    problems: list[str] = []
    post = sorted((r for r in raw if r.get("seasonType") == "postseason"), key=lambda r: (r.get("startDate") or "", r["id"]))
    titles = [r for r in post if is_title_game(r.get("notes"))]
    if len(titles) != 1:
        problems.append(f"{len(titles)} College Football Playoff national championship games on file (exactly one is needed)")
    else:
        champ = titles[0]
        if not (champ.get("completed") and champ.get("homePoints") is not None and champ.get("awayPoints") is not None):
            problems.append("the national championship isn't final")
        kickoff = parse_time(champ["startDate"])
        later = [r["id"] for r in raw if r["id"] != champ["id"] and parse_time(r["startDate"]) >= kickoff]
        if later:
            problems.append(f"the national championship isn't the season's latest game (also at or after it: {later})")
        metas = {k: m for k, m in cache.cached_weeks("games", season).items() if k[0] == "postseason"}
        stale = sorted(f"{k[0]} week {k[1]}" for k, m in metas.items()
                       if not m.get("all_final") or parse_time(m["fetched_at"]) <= kickoff)
        if not metas or stale:
            problems.append(f"the postseason files aren't all fetched after the championship and final ({', '.join(stale) or 'none on file'})")
    games = load_games(cache, [season]).get(season) or []
    if not games:
        problems.append(f"no {season} schedule on file")
    unplayed = sorted(g.id for g in games if not g.played)
    if unplayed:  # every one listed: a genuine cancellation goes to the owner for a documented ruling
        problems.append(f"{len(unplayed)} game(s) not final: {unplayed}")
    listing = [{"id": r["id"], "date": (r.get("startDate") or "")[:10], "name": r.get("notes") or "", "home": r.get("homeTeam"),
                "away": r.get("awayTeam"), "home_points": r.get("homePoints"), "away_points": r.get("awayPoints"),
                "final": bool(r.get("completed"))} for r in post]
    return problems, listing


def schedule_manifest(cache: RawCache, season: int = SEASON, first: int = 2019) -> dict:
    """What the owner confirms: the season's cached game records and their files' fetch metadata, its
    cached lines, and the history inputs (efficiency hashes as recorded, talent file hashes)."""
    files = {f"{k[0]}_w{int(k[1]):02d}": {"fetched_at": m.get("fetched_at"), "all_final": m.get("all_final"), "records": m.get("records")}
             for k, m in sorted(cache.cached_weeks("games", season).items())}
    efficiency, talent = {}, {}
    for y in range(first, season):
        obj = cache.read(cache.season_path("advanced", y))
        efficiency[str(y)] = obj["meta"].get("sha256") if obj else None
    for y in range(first - 1, season):
        path = Path(cache.season_path("talent", y))
        talent[str(y)] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return {
        "season": season,
        "games_sha256": _canon(sorted(cache.records("games", season), key=lambda r: r["id"])),
        "game_files": files,
        "lines_sha256": _canon(sorted(cache.records("lines", season), key=lambda r: r["id"])),
        "inputs": {"efficiency": efficiency, "talent": talent},
    }


def manifest_digest(manifest: dict) -> str:
    return _canon(manifest)[:16]


def show_listing(listing: list[dict], out: Callable) -> None:
    out(f"{SEASON} postseason on file ({len(listing)} games; for context, " + ", ".join(f"{y}: {n}" for y, n in CONTEXT_POSTSEASON.items()) + "):")
    for g in listing:
        score = f"{g['home_points']}-{g['away_points']}" if g["final"] else "not final"
        out(f"  {g['date']}  {g['home']} vs {g['away']}  {score}  {g['name']}  [{g['id']}]")


# ---- the one request --------------------------------------------------------------------------------------
def reservation_path(cache: RawCache) -> Path:
    return Path(cache.raw_dir) / "advanced" / f"{SEASON}.request.json"


def reserve(cache: RawCache, digest: str, params: dict) -> None:
    """Create the reservation exclusively, before sending: whoever creates it owns request 12."""
    from .efficiency import REPLICATION_ORDINAL

    path = reservation_path(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ConfigError(f"request {REPLICATION_ORDINAL} is already reserved ({path.name}): it can't be made again") from None
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"ordinal": REPLICATION_ORDINAL, "manifest": digest, "params": params, "reserved_at": iso(utcnow()),
                   "pid": os.getpid()}, fh, indent=1)


def preflight(cache: RawCache, confirmed: str | None) -> tuple[list[str], str, list[dict], dict]:
    """Everything the request depends on, from the cache and the ledger only."""
    from .efficiency import REPLICATION_ORDINAL, attempts_logged

    problems, listing = completeness(cache)
    manifest = schedule_manifest(cache)
    digest = manifest_digest(manifest)
    used = attempts_logged()
    if used != REPLICATION_ORDINAL - 1:
        problems.append(f"the request ledger shows {used} item 4 requests; this request must be exactly the {REPLICATION_ORDINAL}th")
    if reservation_path(cache).exists():
        problems.append(f"request {REPLICATION_ORDINAL} is already reserved or spent")
    if Path(cache.season_path("advanced", SEASON)).exists():
        problems.append(f"{SEASON} efficiency data is already on file")
    if confirmed is None:
        problems.append("no owner-confirmed manifest (--confirmed)")
    elif confirmed != digest:
        problems.append(f"the confirmed manifest {confirmed} isn't this cache's {digest}: the schedule or inputs changed")
    return problems, digest, listing, manifest


def fetch_replication(client, cache: RawCache, confirmed: str | None, dry_run: bool = False, out: Callable = print) -> str:
    """The pre-registered request, from the cache only (no schedule refresh). A dry run applies exactly
    the same decision and spends nothing."""
    from .efficiency import PARAMS, REPLICATION_ORDINAL, _guarded_get, save_season_response

    problems, digest, listing, manifest = preflight(cache, confirmed)
    show_listing(listing, out)
    out(f"Manifest: {digest}")
    if dry_run:
        verdict = "would be made" if not problems else "would be refused: " + "; ".join(problems)
        return f"{SEASON} replication request ({REPLICATION_ORDINAL}th item 4 request): {verdict}"
    if problems:
        raise ConfigError(f"the {SEASON} replication request isn't made: " + "; ".join(problems))
    params = {"year": SEASON, **PARAMS}
    reserve(cache, digest, params)
    games = load_games(cache, [SEASON]).get(SEASON) or []
    data = _guarded_get(client, replication=True, **params)
    return save_season_response(cache, SEASON, data, games, extra_meta={
        "replication": {"ordinal": REPLICATION_ORDINAL, "manifest": digest, "manifest_detail": manifest}})


# ---- checks for the scoring run -------------------------------------------------------------------------------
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


def uncommitted_inputs() -> list[str]:
    """Model code, config and every data input must be committed, so the pinned commit reproduces the run."""
    try:
        res = subprocess.run(["git", "status", "--porcelain", "--", "data", "cfb", "config.yaml"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        return [f"can't check git status: {exc}"]
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def roster_problems(notes: list[str], first_season: int, last: int) -> list[str]:
    """Every replayed season from the prior's first season must have its lagged talent input."""
    out = []
    for y in range(first_season, last + 1):
        for note in notes:
            if f"talent ({y - 1}) missing" in note or f"talent ({y - 1}) not used" in note:
                out.append(note)
    return out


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
        path = Path(cache.season_path("talent", s - 1))
        pins["talent"][str(s - 1)] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return pins


def read_state() -> dict:
    return json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {}


def write_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    tmp.replace(STATE_PATH)


# ---- the path ---------------------------------------------------------------------------------------------
def replication(dry_run: bool, roster_for: Callable, render: Callable = lambda: None, out: Callable = print) -> str:
    from .backtest import evaluation_rows
    from .efficiency import REPLICATION_ORDINAL, load_efficiency
    from .experiments import RUNS_DIR, append_log, git_commit, line_fingerprint, log_entry, next_run_id, read_log, \
        replace_log_entry, save_run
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
    show_listing(listing, out)
    out("Season complete: " + ("yes" if not missing else "NO (" + "; ".join(missing) + ")"))
    problems += missing
    manifest = schedule_manifest(cache)
    digest = manifest_digest(manifest)
    out(f"Manifest: {digest}")
    state = read_state()
    if state.get("status") == "complete":
        problems.append(f"the replication already ran (runs {state['reference']} and {state['arm']}): it doesn't run twice")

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
    have = Path(cache.season_path("advanced", SEASON)).exists()  # presence only: nothing of 2026 is read here
    if dry_run:
        state_word = "not ready" if problems else ("fetched" if have else "ready to fetch")
        out(f"Dry run: {state_word}. {SEASON} efficiency data: " + (
            "on file; its receipt and checks are verified at the start of the run." if have else
            f"not fetched (request {REPLICATION_ORDINAL}, once the owner confirms manifest {digest}: "
            f"python -m cfb fetch --season {SEASON} --advanced --replication --confirmed {digest})."))
        if problems:
            out("Not ready: " + "; ".join(problems))
        return state_word
    if problems:
        raise IncompleteInput("the replication can't start (no 2026 efficiency data read, nothing logged): " + "; ".join(problems))
    if not have:
        raise IncompleteInput(f"no {SEASON} efficiency data: python -m cfb fetch --season {SEASON} --advanced --replication --confirmed {digest}")

    # Before evaluating: every input committed, the 2026 file traced to request 12 for this manifest, pins recorded.
    dirty = uncommitted_inputs()
    if dirty:
        raise IncompleteInput(f"inputs aren't committed, so the pinned commit couldn't reproduce the run: {dirty[:5]}")
    meta = (cache.read(cache.season_path("advanced", SEASON)) or {}).get("meta") or {}
    receipt = meta.get("replication") or {}
    reservation = json.loads(reservation_path(cache).read_text(encoding="utf-8")) if reservation_path(cache).exists() else {}
    if receipt.get("ordinal") != REPLICATION_ORDINAL or receipt.get("manifest") != digest or reservation.get("manifest") != digest:
        raise IncompleteInput(f"the {SEASON} efficiency file isn't request {REPLICATION_ORDINAL}'s receipt for manifest {digest}")
    seasons = range(first, SEASON + 1)
    pins = {"config_commit": CONFIG_COMMIT, "commit": commit, "manifest": digest, "efficiency_2026_sha256": meta.get("sha256"),
            "settings": {"reference": settings_hash(cfg), "arm": settings_hash(arm_cfg)}, **input_pins(cache, seasons)}
    roster, roster_notes = roster_for(cache, seasons, cfg)
    first_prior = int((cfg.get("preseason") or {}).get("first_season", first))
    lacking = roster_problems(roster_notes, first_prior, SEASON)
    if lacking:
        raise IncompleteInput("a lagged talent input is missing: " + "; ".join(lacking))

    # Every check has passed: reserve the two run records (an interrupted run resumes into the same ids).
    if state.get("status") == "started":
        ref_id, arm_id = state["reference"], state["arm"]
    else:
        ref_id = next_run_id()
        (RUNS_DIR / ref_id).mkdir(parents=True, exist_ok=True)
        arm_id = next_run_id()
        (RUNS_DIR / arm_id).mkdir(parents=True, exist_ok=True)
        write_state({"status": "started", "reference": ref_id, "arm": arm_id, "manifest": digest, "started_at": iso(utcnow())})
    eff_all, _ = load_efficiency(cache, seasons, allow_sealed=True)  # 2025 as history only
    games = load_games(cache, seasons)
    lines = load_lines(cache, [SEASON], BOVADA_CLOSING, fallback=False)  # ATS on Bovada closing only, everywhere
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
    record = {"outcome": result, "n": c["n"], "mean": c["mean"], "low": c["low"], "high": c["high"], "pins": pins,
              "runs": {"reference": ref_id, "arm": arm_id}, "roster_notes": roster_notes}
    logged = {row.get("run_id") for row in read_log()}
    for run_id, role, run_cfg, rows, extra in (
            (ref_id, "REFERENCE, today's model", cfg, reference, {}),
            (arm_id, "ARM, SRS/Elo/efficiency thirds", arm_cfg, arm,
             {"efficiency": {"margin": "per_play", "seasons": {str(k): v for k, v in sorted(diag.items())}}})):
        summary = {"run_id": run_id, "timestamp": iso(utcnow()), "git_commit": commit,
                   "note": f"item 4 replication (retrospective): {role}, {SEASON}", "sweep": "", "tune_seasons": [SEASON],
                   "holdout_seasons": [], "holdout_evaluated": False, "cohort": "context", "extra_seasons": [],
                   "line_source": source_summary(rows), "total_line_source": "not graded: spread-only replication",
                   "roster_notes": roster_notes, "games": len(rows), "seconds": 0, "config": run_cfg,
                   "metrics": compute(rows, run_cfg, spreads_only=True), "item4_replication": {**record, "role": role}, **extra}
        save_run(summary, rows)
        (replace_log_entry if run_id in logged else append_log)(log_entry(summary))
        out(f"Run {run_id} saved: {summary['note']}")
    write_state({"status": "complete", "reference": ref_id, "arm": arm_id, "manifest": digest, "outcome": result,
                 "completed_at": iso(utcnow())})
    render()
    out(row_text(f"{SEASON}", describe(ref_by, arm_by, sorted(ref_by))))
    out(f"OUTCOME: {result.upper()} (activation stays a separate owner decision)")
    return result
