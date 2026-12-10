"""Roadmap item 4, phase 1: per-game efficiency from CFBD's advanced game stats.

Research data, pre-registered in the README (2026-12-10) before any of it was fetched:

* fetched only by an explicit command (``python -m cfb fetch --season Y --advanced``), one call per
  season with ``seasonType=both`` and ``excludeGarbageTime=true``, never by the scheduled update and
  never re-fetched once saved;
* each file keeps its request, receipt time, a content hash and the result of the check below;
* checked against the cached schedule before any use: two opposing rows for every completed
  FBS-vs-FBS game, sides taken from the schedule (neutral sites too), week and season type as
  scheduled, finite values with positive play counts, and one team's offense equal to the other's
  defense. An unexplained missing pair or conflicting rows make the season unusable. An FBS-vs-FCS
  game without a valid pair is skipped and counted. Nothing is filled in or estimated;
* a missing FBS-vs-FBS pair is "explained" only by ``check_gaps``: one call per affected week (with the
  user's OK, as pre-registered). If the week's own response lacks the game too, the gap is at CFBD's
  end: it's recorded with that evidence, and only that game's efficiency update is skipped. If the
  week's response HAS the game, the season response was incomplete, and the work stops.

Layout: ``data/raw/advanced/<year>.json`` = ``{"meta": {...}, "data": [rows exactly as returned]}``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Iterable

from .api import CALL_LOG, ApiError, CFBDClient
from .cache import RawCache
from .config import EFFICIENCY_MARGINS, SEALED_HOLDOUT, ConfigError
from .data import Game, load_games
from .timeutil import iso, utcnow

KIND = "advanced"
ENDPOINT = "/stats/game/advanced"
PARAMS = {"seasonType": "both", "excludeGarbageTime": "true"}
FIELDS = ("ppa", "plays", "totalPPA", "successRate")  # offense fields used; each must equal the opponent's defense
MARGINS = EFFICIENCY_MARGINS  # per_play is the pre-registered arm; the others are described only
TOLERANCE = 1e-6  # reciprocity: one team's offense and the other's defense come from the same plays
ATTEMPT_CAP = 8  # pre-registered: at most 8 requests in all for phase 1's fetches and gap checks, failed ones included
# Amendment, 2026-12-10 (README, item 4), approved by the owner before the calls it covers and before any
# graded efficiency result: requests beyond 8 are allowed SOLELY for the 2024 gap checks of regular-season
# weeks 4, 12 and 14, and 10 is the ceiling, failures and retries included.
AMENDED_CAP = 10
AMENDED_REQUESTS = frozenset({(2024, "regular", 4), (2024, "regular", 12), (2024, "regular", 14)})
# The 2026 replication (pre-registered 2026-12-10): one more request, 2026's whole season, the 12th, only
# once the season is shown complete (cfb.replication.completeness). = cfb.replication.SEASON
REPLICATION_SEASON = 2026
REPLICATION_ORDINAL = 12  # the replication request is exactly the 12th item 4 request, never another
LEDGER = CALL_LOG  # the request ledger the caps count (data/api_calls.csv); tests point it elsewhere


def attempts_logged(log_path: Path | None = None) -> int:
    """Item 4 requests already made, failed ones included: the client records a request before sending
    it, and every command's requests are logged in data/api_calls.csv (``LEDGER``)."""
    log_path = log_path or LEDGER
    if not log_path.exists():
        return 0
    with open(log_path, encoding="utf-8", newline="") as fh:
        return sum(part.startswith(ENDPOINT + "?") for row in csv.DictReader(fh) for part in (row.get("requests") or "").split(" | "))


def request_allowed(used: int, params: dict, holdout_look: bool = False, replication: bool = False) -> bool:
    """Within the pre-registered 8, any item 4 request; the 9th and 10th only for the amended checks.
    The holdout look adds the one pre-registered request: its season's whole-season fetch (the 11th).
    The 2026 replication adds one more: 2026's whole-season fetch, exactly the 12th. Any other 2026
    request is refused whatever the ledger says, so a missing or shortened ledger can't let one through."""
    if params.get("year") == REPLICATION_SEASON and not replication:
        return False
    if replication:
        return used + 1 == REPLICATION_ORDINAL and params.get("year") == REPLICATION_SEASON and params.get("seasonType") == "both" \
            and params.get("excludeGarbageTime") == "true" and "week" not in params
    if holdout_look:
        return used + 1 <= AMENDED_CAP + 1 and params.get("year") in SEALED_HOLDOUT and params.get("seasonType") == "both" \
            and "week" not in params
    if used + 1 <= ATTEMPT_CAP:
        return True
    return used + 1 <= AMENDED_CAP and (params.get("year"), params.get("seasonType"), params.get("week")) in AMENDED_REQUESTS


def _guarded_get(client: CFBDClient, holdout_look: bool = False, replication: bool = False, **params) -> list:
    """One item 4 request, refused if it would pass the cap counted across ALL commands (the client
    itself only caps one command)."""
    this_command = sum(1 for c in getattr(client, "calls", []) if (c[0] if isinstance(c, tuple) else c.endpoint) == ENDPOINT)
    used = attempts_logged() + this_command
    if not request_allowed(used, params, holdout_look, replication):
        raise ConfigError(f"item 4's cap: {used} requests already made (failed ones included); the pre-registered cap is "
                          f"{ATTEMPT_CAP}, amended to {AMENDED_CAP} solely for the 2024 gap checks of weeks 4, 12 and 14. "
                          "Another request needs the owner's OK first.")
    rows = client.get(ENDPOINT, **params)
    if not isinstance(rows, list):
        raise ApiError(f"GET {ENDPOINT} {params}: expected a list of rows, got {type(rows).__name__}")
    return rows


@dataclass(frozen=True)
class Side:
    """One offense in one game, garbage time excluded."""

    ppa: float  # predicted points added per eligible play
    plays: float  # eligible plays
    total_ppa: float
    success_rate: float


@dataclass(frozen=True)
class EffObs:
    home: Side  # sides follow the schedule's home team, neutral sites included
    away: Side


def content_hash(data: list) -> str:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _side(row: dict) -> Side | None:
    off = row.get("offense") or {}
    values = [off.get(f) for f in FIELDS]
    if not all(_finite(v) for v in values) or off["plays"] <= 0:
        return None
    return Side(float(off["ppa"]), float(off["plays"]), float(off["totalPPA"]), float(off["successRate"]))


def _pair_issues(game: Game, home: dict, away: dict) -> list[str]:
    issues = []
    if home.get("opponent") != game.away_name or away.get("opponent") != game.home_name:
        issues.append("opponent names")
    for row in (home, away):
        if row.get("season") != game.season:
            issues.append("season")
        if row.get("week") != game.week:
            issues.append("week")
        if row.get("seasonType") != game.season_type:
            issues.append("season type")
    if _side(home) is None or _side(away) is None:
        issues.append("a missing, non-finite or non-positive value")
    for offense_row, defense_row in ((home, away), (away, home)):
        for f in FIELDS:
            x = (offense_row.get("offense") or {}).get(f)
            y = (defense_row.get("defense") or {}).get(f)
            same = x == y if f == "plays" else _finite(x) and _finite(y) and abs(x - y) <= TOLERANCE * max(1.0, abs(x))
            if not (_finite(x) and _finite(y) and same):  # plays are counts: exactly equal
                issues.append(f"offense/defense mismatch in {f}")
    return sorted(set(issues))


def validate_season(rows: list[dict], games: list[Game], confirmed_gaps: Iterable[int] = (), sealed: bool = False) -> dict:
    """Check one season's rows against its schedule. ``games`` must be that season's games named as in
    that season's own records (``load_games(cache, [season])``). Returns a report; ``ok`` is False on
    any unexplained missing FBS-vs-FBS pair or any conflict, and ``pairs`` holds every valid pair.
    ``confirmed_gaps``: game ids that ``check_gaps`` showed are missing at CFBD's end."""
    confirmed = set(confirmed_gaps)
    by_id = {g.id: g for g in games}
    counts = Counter((r.get("gameId"), r.get("team")) for r in rows)
    duplicates = sorted(f"{gid} {team}" for (gid, team), n in counts.items() if n > 1)
    grouped: dict[int, list[dict]] = {}
    unexpected = []
    for r in rows:
        g = by_id.get(r.get("gameId"))
        if g is None or not g.played or r.get("team") not in (g.home_name, g.away_name):
            unexpected.append(f"{r.get('gameId')} {r.get('team')}")
            continue
        grouped.setdefault(g.id, []).append(r)

    pairs: dict[int, EffObs] = {}
    missing_fbs, missing_fcs, conflicts_fbs, conflicts_fcs, gaps = [], [], [], [], []
    missing_ids: list[int] = []
    by_week: dict[str, list[int]] = {}
    played = [g for g in games if g.played]
    for g in played:
        week = f"{'post' if g.season_type == 'postseason' else 'wk'}{g.week}"
        tally = by_week.setdefault(week, [0, 0])  # [FBS-vs-FBS games, with a valid pair]
        tally[0] += g.fbs_vs_fbs
        rs = grouped.get(g.id, [])
        home = [r for r in rs if r.get("team") == g.home_name]
        away = [r for r in rs if r.get("team") == g.away_name]
        if len(home) != 1 or len(away) != 1:
            text = f"{g.id} ({len(home)} home row(s), {len(away)} away row(s))"
            if not g.fbs_vs_fbs:
                missing_fcs.append(text)
            elif g.id in confirmed and not home and not away:
                gaps.append(text)  # confirmed at CFBD's end: skipped and counted
            else:
                missing_fbs.append(text)
                missing_ids.append(g.id)
            continue
        issues = _pair_issues(g, home[0], away[0])
        if issues:
            (conflicts_fbs if g.fbs_vs_fbs else conflicts_fcs).append(f"{g.id}: {', '.join(issues)}")
            continue
        pairs[g.id] = EffObs(_side(home[0]), _side(away[0]))
        tally[1] += g.fbs_vs_fbs

    fbs_games = [g for g in played if g.fbs_vs_fbs]
    fcs_games = [g for g in played if not g.fbs_vs_fbs]
    # Diagnostics, never a pass/fail: ppa x plays against totalPPA, and whether garbage time looks
    # excluded (lopsided games should have fewer eligible plays per offense).
    ppa_gaps = [abs(o.ppa * o.plays - o.total_ppa) for p in pairs.values() for o in (p.home, p.away)]
    # A sealed season's margins aren't summarized at all, not even for this diagnostic.
    close = [] if sealed else [o.plays for g in fbs_games if g.id in pairs and abs(g.margin) <= 14 for o in (pairs[g.id].home, pairs[g.id].away)]
    blowout = [] if sealed else [o.plays for g in fbs_games if g.id in pairs and abs(g.margin) >= 35 for o in (pairs[g.id].home, pairs[g.id].away)]
    ok = not (missing_fbs or conflicts_fbs or duplicates)
    return {
        "ok": ok,
        "rows": len(rows),
        "fbs_games": len(fbs_games),
        "fbs_pairs": sum(1 for g in fbs_games if g.id in pairs),
        "fcs_games": len(fcs_games),
        "fcs_pairs": sum(1 for g in fcs_games if g.id in pairs),
        "missing_fbs": missing_fbs,
        "missing_fbs_ids": missing_ids,
        "confirmed_gaps": gaps,
        "conflicts_fbs": conflicts_fbs,
        "missing_fcs": missing_fcs,
        "conflicts_fcs": conflicts_fcs,
        "duplicates": duplicates,
        "unexpected": unexpected,
        "by_week": by_week,
        "ppa_x_plays_vs_total_max_gap": round(max(ppa_gaps), 4) if ppa_gaps else None,
        "plays_per_offense_close": round(fmean(close), 2) if close else None,
        "plays_per_offense_blowout": round(fmean(blowout), 2) if blowout else None,
        "pairs": pairs,
    }


def report_meta(report: dict) -> dict:
    """The part of a check report that's stored in the file's meta (no pairs; long lists cut)."""
    out = {k: v for k, v in report.items() if k != "pairs"}
    for k in ("missing_fbs", "confirmed_gaps", "conflicts_fbs", "missing_fcs", "conflicts_fcs", "duplicates", "unexpected"):
        out[f"{k}_count"] = len(report[k])
        out[k] = report[k][:50]
    return out


def describe(season: int, report: dict) -> str:
    r = report
    text = (
        f"{season} advanced: {r['rows']} rows; FBS-vs-FBS {r['fbs_pairs']}/{r['fbs_games']} valid pairs, "
        f"FBS-vs-FCS {r['fcs_pairs']}/{r['fcs_games']}; missing FBS pairs {len(r['missing_fbs'])} (+{len(r['confirmed_gaps'])} "
        f"confirmed at CFBD's end), conflicts "
        f"{len(r['conflicts_fbs'])}, duplicates {len(r['duplicates'])}, unexpected rows {len(r['unexpected'])}; "
        f"plays per offense {r['plays_per_offense_close']} (games within 14) vs {r['plays_per_offense_blowout']} "
        f"(35+); max |ppa x plays - totalPPA| {r['ppa_x_plays_vs_total_max_gap']}"
    )
    return text + ("" if r["ok"] else "  -> CHECK FAILED")


def fetch_advanced(client: CFBDClient, cache: RawCache, season: int, dry_run: bool = False, holdout_look: bool = False,
                   replication: bool = False) -> str:
    """One call for a season with no file; a saved file is never re-fetched (retrying is a separate,
    deliberate step: delete the file). The response is checked against the schedule and saved with its
    request, receipt time, hash and check result. A failed check raises after saving, so the caller
    stops and nothing is spent on later seasons."""
    if season == REPLICATION_SEASON:  # only through the replication's own gated fetch (cfb.replication)
        raise ConfigError(f"{season}'s efficiency data is fetched only by the pre-registered replication request: "
                          f"python -m cfb fetch --season {season} --advanced --replication --confirmed <manifest hash>")
    sealed = season in SEALED_HOLDOUT
    if sealed and not holdout_look:
        raise ConfigError(f"{season} is the sealed holdout: its efficiency data is fetched only for the owner-authorized look "
                          f"(fetch --season {season} --advanced --holdout-look)")
    path = cache.season_path(KIND, season)
    cached = cache.read(path)
    if cached is not None:
        if not (cached["meta"].get("validation") or {}).get("ok"):  # stop a multi-season fetch here too
            raise ConfigError(f"{season} advanced: the saved file failed its check; resolve it (gap check) before fetching on")
        return f"{season} advanced: cached ({cached['meta'].get('records')} rows, check passed); no call"
    if replication:
        raise ConfigError("the replication request goes through cfb.replication.fetch_replication only")
    if dry_run:
        return f"{season} advanced: would fetch (1 call)"
    games = load_games(cache, [season]).get(season) or []
    if not games:
        raise ConfigError(f"no {season} schedule cached: fetch the season's games first")
    data = _guarded_get(client, holdout_look=sealed, year=season, **PARAMS)
    return save_season_response(cache, season, data, games, sealed=sealed)


def save_season_response(cache: RawCache, season: int, data: list, games: list[Game], sealed: bool = False,
                         extra_meta: dict | None = None) -> str:
    """Check a whole-season response against the schedule and save it with its request, receipt time,
    hash and check result (plus ``extra_meta``). A failed check raises after saving, for review."""
    path = cache.season_path(KIND, season)
    report = validate_season(data, games, sealed=sealed)
    meta = {
        "kind": KIND,
        "endpoint": ENDPOINT,
        "params": {"year": season, **PARAMS},
        "fetched_at": iso(utcnow()),
        "records": len(data),
        "sha256": content_hash(data),
        "validation": report_meta(report),
        **(extra_meta or {}),
    }
    cache.write(path, meta, data)
    note = describe(season, report)
    if not report["ok"]:
        raise ConfigError(note + f"\n  Saved to {path} for review. Nothing else is fetched; see the README (item 4) before retrying.")
    return note


def confirmed_gap_ids(meta: dict) -> set[int]:
    return {int(e["game_id"]) for e in meta.get("confirmed_gaps") or []}


def week_response_problems(rows: list[dict], season: int, season_type: str, week: int, known: dict[int, set]) -> list[str]:
    """Why a week's own response can't settle a gap. It must be that season, week and season type
    throughout, and hold both teams' rows for every game the season response had that week (``known``:
    game id -> team names). An empty or wrong response would otherwise look like a confirmed gap."""
    problems = []
    if not known:
        problems.append("the season response has no other game that week to vouch for the week's response")
    wrong = [r for r in rows if r.get("season") != season or r.get("week") != week or r.get("seasonType") != season_type]
    if wrong:
        problems.append(f"{len(wrong)} of {len(rows)} row(s) belong to another season, week or season type")
    teams: dict = {}
    for r in rows:
        teams.setdefault(r.get("gameId"), set()).add(r.get("team"))
    lacking = sorted(gid for gid, names in known.items() if not names <= teams.get(gid, set()))
    if lacking:
        problems.append(f"{len(lacking)} of {len(known)} known game(s) lack a team's row, e.g. {lacking[:5]}")
    return problems


def check_gaps(client: CFBDClient, cache: RawCache, season: int, dry_run: bool = False) -> str:
    """For a saved season whose check failed ONLY on missing FBS-vs-FBS pairs: refetch each affected
    week once (pre-registered: needs the user's OK). The week's response must first prove itself:
    the right season, week and season type throughout, with both rows of every game the season
    response had that week. Then a game absent from it too is a confirmed gap at CFBD's end, recorded
    with that evidence, and the season's rows stay exactly as fetched. A game the week's response does
    have means the season response was incomplete; a response that can't prove itself is
    inconclusive. Either way: stop, nothing recorded."""
    if season in SEALED_HOLDOUT or season == REPLICATION_SEASON:  # needs the owner's OK and a new amendment
        raise ConfigError(f"{season}: a gap check there isn't pre-registered")
    path = cache.season_path(KIND, season)
    cached = cache.read(path)
    if cached is None:
        raise ConfigError(f"no {season} advanced file: fetch it first")
    meta, data = cached["meta"], cached["data"]
    games = load_games(cache, [season]).get(season) or []
    report = validate_season(data, games, confirmed_gap_ids(meta))
    if report["ok"]:
        return f"{season} advanced: check passes; no gap to confirm, no call"
    if report["conflicts_fbs"] or report["duplicates"]:
        raise ConfigError(f"{season} advanced: conflicting or duplicate rows can't be explained by a gap check")
    by_id = {g.id: g for g in games}
    weeks: dict[tuple, list[int]] = {}
    for gid in report["missing_fbs_ids"]:
        weeks.setdefault((by_id[gid].season_type, by_id[gid].week), []).append(gid)
    if dry_run:
        return f"{season} advanced gap check: would refetch {len(weeks)} week(s) ({len(weeks)} call(s)) for games {report['missing_fbs_ids']}"
    evidence = list(meta.get("confirmed_gaps") or [])
    for (season_type, week), ids in sorted(weeks.items()):
        saved: dict[int, list[dict]] = {}
        for r in data:
            if r.get("seasonType") == season_type and r.get("week") == week:
                saved.setdefault(r.get("gameId"), []).append(r)
        known = {gid: {r.get("team") for r in rs} for gid, rs in saved.items()}
        rows = _guarded_get(client, year=season, week=week, **{**PARAMS, "seasonType": season_type})
        problems = week_response_problems(rows, season, season_type, week, known)
        if problems:
            raise ConfigError(f"{season} {season_type} week {week}: the week's response is inconclusive ({'; '.join(problems)}). "
                              "Stop: nothing is recorded or used.")
        present = sorted({gid for gid in ids if any(r.get("gameId") == gid for r in rows)})
        if present:
            raise ConfigError(f"{season} {season_type} week {week}: games {present} ARE in the week's own response, so the "
                              "season response was incomplete. Stop: nothing is recorded or used.")
        def key(r: dict) -> str:
            return json.dumps(r, sort_keys=True)

        fresh: dict = {}
        for r in rows:
            fresh.setdefault(r.get("gameId"), []).append(r)
        unchanged = sum(1 for gid, rs in saved.items() if sorted(map(key, rs)) == sorted(map(key, fresh.get(gid, []))))
        if unchanged != len(known):  # the week's own response must agree with the season response everywhere else
            raise ConfigError(f"{season} {season_type} week {week}: the week's response is inconclusive ({len(known) - unchanged} "
                              "known game(s) differ from the season response). Stop: nothing is recorded or used.")
        checked_at = iso(utcnow())
        evidence += [{"game_id": gid, "season_type": season_type, "week": week, "checked_at": checked_at,
                      "week_rows": len(rows), "week_sha256": content_hash(rows), "known_games": len(known),
                      "known_games_identical": unchanged} for gid in ids]
        # Saved week by week: a confirmed week's evidence is kept even if a later week stops the check.
        meta["confirmed_gaps"] = evidence
        meta["validation"] = report_meta(validate_season(data, games, confirmed_gap_ids(meta)))
        cache.write(path, meta, data)
    return describe(season, validate_season(data, games, confirmed_gap_ids(meta)))


def load_efficiency(cache: RawCache, seasons: Iterable[int], allow_sealed: bool = False) -> tuple[dict[int, EffObs], list[str]]:
    """Every valid pair for the given seasons, re-checked against the schedule now. A missing file, a
    file changed since it was fetched, or a failed check stops the caller."""
    obs: dict[int, EffObs] = {}
    notes = []
    scheduled: dict[int, int] = {}  # played game id -> season: pairs are keyed by id alone
    sealed_asked = sorted(set(seasons) & set(SEALED_HOLDOUT))
    if sealed_asked and not allow_sealed:
        raise ConfigError(f"{sealed_asked} is the sealed holdout: its efficiency data is read only by item 4's registered look")
    for season in sorted(seasons):
        games = load_games(cache, [season]).get(season) or []
        if not games:  # an empty schedule would pass the check vacuously
            raise ConfigError(f"no {season} schedule cached: the efficiency data can't be checked")
        clash = sorted(g.id for g in games if g.played and scheduled.get(g.id, season) != season)
        if clash:  # even a skipped game (a gap) could otherwise pick up another season's pair
            raise ConfigError(f"game ids {clash[:5]} are scheduled in more than one season")
        scheduled.update({g.id: season for g in games if g.played})
        path = cache.season_path(KIND, season)
        cached = cache.read(path)
        if cached is None:
            raise ConfigError(f"no {season} efficiency data: python -m cfb fetch --season {season} --advanced (one call)")
        if content_hash(cached["data"]) != cached["meta"].get("sha256"):
            raise ConfigError(f"{path} changed since it was fetched (content hash differs)")
        report = validate_season(cached["data"], games, confirmed_gap_ids(cached["meta"]), sealed=season in SEALED_HOLDOUT)
        if not report["ok"]:
            raise ConfigError(describe(season, report))
        repeated = sorted(set(obs) & set(report["pairs"]))
        if repeated:  # pairs are keyed by game id across seasons
            raise ConfigError(f"game ids {repeated[:5]} appear in more than one season's efficiency data")
        obs.update(report["pairs"])
        notes.append(describe(season, report))
    return obs, notes
