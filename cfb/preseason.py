"""Roster-based preseason priors (roadmap item 1).

Every season, each FBS team gets two roster signals, both as its STANDING among that season's FBS
teams (rank-based normal scores: 0 = average, +1 ~ 84th percentile, -1 ~ 16th). Using standings
rather than raw numbers keeps the meaning stable while the transfer market changes year to year.

  * talent:    team talent composite (/talent): every rostered player's recruiting rating,
               incoming transfers included. Service academies are excluded (treated as average):
               recruiting services barely rate academy recruits, so their talent reads ~0.
  * returning: share of last season's offensive usage that is back (/player/returning `usage`).

Between seasons a team normally moves ``season_regression`` of the way toward average. With roster
signals it moves toward a talent-based level instead, and by less when more of its production
returns:

    regression_t = clamp(season_regression - returning_weight * returning_z, 0, 1)
    target_t     = talent_weight * talent_z                 (points vs. an average FBS team)
    prior_t      = (1 - regression_t) * last_rating_t + regression_t * target_t

The same rule sets the SRS prior (points) and the Elo preseason rating (target converted with
``elo.elo_per_point``). With both weights at 0 it is exactly the v1 prior.

Input timing (Astra review, 2026-12-08). CFBD serves the latest version of each season's numbers,
which can be revised after that season kicks off. So:
  * ``talent_lag: 1`` uses the PREVIOUS season's composite. It describes last season's roster, so it
    cannot contain information about the season being predicted, whenever it was downloaded.
  * Same-season data (``talent_lag: 0`` and returning production) is used only from a file saved
    before that season's first kickoff (``require_pre_kickoff_snapshot``); otherwise it counts as
    unknown (average) and the coverage notes say so. The pre-kickoff snapshot `update` saves each
    August (data/raw/snapshots/) is read first.
  * A lagged input is read from the regular file only, never from a snapshot: an early, partial
    research snapshot of season Y must not become season Y+1's input. Y+1 fetches its own copy of
    Y's numbers, and from ``freeze_inputs_from_season`` on that copy must predate Y+1's opener.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Iterable, Mapping

from .cache import RawCache
from .data import FCS, canonical_names
from .timeutil import parse_time

RETURNING_METRICS = ("usage", "percentPPA")
TALENT_LAGS = (0, 1)


def normal_scores(values: Mapping[str, float]) -> dict[str, float]:
    """Each team's standing as a z-score: rank-based (ties share the average rank), so only the
    order matters, not the scale or outliers."""
    items = sorted(values.items(), key=lambda kv: kv[1])
    n = len(items)
    out: dict[str, float] = {}
    i = 0
    nd = NormalDist()
    while i < n:
        j = i
        while j + 1 < n and items[j + 1][1] == items[i][1]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # 1-based
        for k in range(i, j + 1):
            out[items[k][0]] = nd.inv_cdf((avg_rank - 0.5) / n)
        i = j + 1
    return out


def team_regression(base: float, returning_z: float, returning_weight: float) -> float:
    """Between-season regression for one team: less when more production returns."""
    return min(1.0, max(0.0, base - returning_weight * returning_z))


def blend_prior(last: float, regression: float, target: float) -> float:
    """Move ``regression`` of the way from last season's rating toward ``target``."""
    return (1.0 - regression) * last + regression * target


@dataclass(frozen=True)
class RosterSignals:
    talent: Mapping[str, float] = field(default_factory=dict)  # team -> standing z (missing = average)
    returning: Mapping[str, float] = field(default_factory=dict)

    def talent_z(self, team: str) -> float:
        return self.talent.get(team, 0.0)

    def returning_z(self, team: str) -> float:
        return self.returning.get(team, 0.0)


def _weights(cfg: dict) -> tuple[float, float]:
    p = cfg.get("preseason") or {}
    return float(p.get("talent_weight", 0) or 0), float(p.get("returning_weight", 0) or 0)


def weights_active(cfg: dict) -> bool:
    return any(_weights(cfg))


def same_season_capture_warning(cfg: dict) -> str | None:
    """Same-season roster inputs (returning production; talent with ``talent_lag: 0``) can only come
    from the pre-kickoff snapshot when the cutoff is on, so switching one on with capture off
    leaves it at average. Returns a warning for that case, else None."""
    p = cfg.get("preseason") or {}
    talent, returning = _weights(cfg)
    inputs = (["returning production"] if returning else []) + (["same-season talent"] if talent and int(p.get("talent_lag", 0)) == 0 else [])
    if inputs and p.get("require_pre_kickoff_snapshot", True) and not p.get("capture_snapshots", True):
        return (f"{' and '.join(inputs)} {'is' if len(inputs) == 1 else 'are'} on, but preseason.capture_snapshots is off: "
                "same-season inputs come only from the pre-kickoff snapshot, so without one they count as average")
    return None


@dataclass(frozen=True)
class RosterFetch:
    """One regular roster file to bring into the cache, and what it's for."""

    kind: str
    season: int
    lagged: bool  # next season's talent input: retried while thin, until the next season's opener
    deadline: bool  # the consuming season is under the freeze: never fetched or saved once it may have started
    min_coverage: float | None = None


def roster_fetch_plan(cfgs: Iterable[dict], last_season: int) -> list[RosterFetch]:
    """The regular talent / returning-production files any of these configs (e.g. every arm of a
    sweep) needs. Lagged talent is the previous season's regular file. Same-season inputs (returning
    production; talent with ``talent_lag: 0``) come only from the pre-kickoff snapshot while
    ``require_pre_kickoff_snapshot`` is on, so no regular file is fetched for them; with it off (an
    explicit historical or research replay) the regular file is fetched as before."""
    plan: dict[tuple[str, int], RosterFetch] = {}
    for cfg in cfgs:
        w_talent, w_return = _weights(cfg)
        if not (w_talent or w_return):
            continue
        p = cfg["preseason"]
        lag = int(p.get("talent_lag", 0))
        require = bool(p.get("require_pre_kickoff_snapshot", True))
        freeze = int(p.get("freeze_inputs_from_season", 10_000))
        coverage = float(p.get("snapshot_min_coverage", 0.9))
        for y in range(int(p["first_season"]), last_season + 1):
            if w_talent and lag >= 1:
                old = plan.get(("talent", y - lag))
                lagged_before = old is not None and old.lagged
                plan[("talent", y - lag)] = RosterFetch(
                    "talent", y - lag, True, y >= freeze or (lagged_before and old.deadline),
                    max(coverage, old.min_coverage) if lagged_before else coverage,
                )
            elif w_talent and not require:
                plan.setdefault(("talent", y), RosterFetch("talent", y, False, False))
            if w_return and not require:
                plan.setdefault(("returning", y), RosterFetch("returning", y, False, False))
    return sorted(plan.values(), key=lambda f: (f.kind, f.season))


def load_roster_signals(cache: RawCache, seasons: Iterable[int], cfg: dict) -> tuple[dict[int, RosterSignals], list[str]]:
    """Signals for every season in ``seasons`` from ``preseason.first_season`` on. Returns the signals
    and one coverage note per season (teams with each signal, which file, and anything not used)."""
    p = cfg["preseason"]
    lag = int(p.get("talent_lag", 0))
    require_snapshot = bool(p.get("require_pre_kickoff_snapshot", True))
    freeze_from = int(p.get("freeze_inputs_from_season", 10_000))  # from here on, every file must predate kickoff
    exclude = set(p.get("talent_exclude") or [])
    metric = p.get("returning_metric", "usage")
    seasons = sorted(seasons)
    wanted = [y for y in seasons if y >= int(p["first_season"])]
    raw = {y: cache.records("games", y) for y in sorted(set(seasons) | {y - lag for y in wanted})}
    names = canonical_names({y: recs for y, recs in raw.items() if y <= seasons[-1]})
    signals: dict[int, RosterSignals] = {}
    notes: list[str] = []
    for y in wanted:
        fbs = _season_fbs(raw[y], names)
        kickoff = min((parse_time(r["startDate"]) for r in raw[y] if r.get("startDate")), default=None)
        note = [f"{y}:"]

        def predates_kickoff(obj: dict, label: str) -> bool:
            """Was this file saved before season y's first kickoff? Fail closed."""
            saved = obj["meta"].get("fetched_at") or "?"
            fetched = parse_time(obj["meta"].get("fetched_at"))
            if kickoff is None:
                note.append(f"{label} not used: no {y} schedule to check its date against")
                return False
            if fetched is None or fetched >= kickoff:
                note.append(f"{label} not used: saved {saved[:10]}, not before the {y} first kickoff")
                return False
            return True

        def usable(kind: str, file_season: int, same_season: bool) -> tuple[list[dict], bool]:
            """The records to use, and whether they came from a pre-kickoff snapshot. Only same-season
            numbers may come from a snapshot; a lagged input always comes from the regular file."""
            if same_season:
                snap = cache.read(cache.snapshot_path(kind, file_season))
                if snap and snap["data"] and predates_kickoff(snap, f"{kind} ({file_season} snapshot)"):
                    return snap["data"], True
                if require_snapshot:  # with the cutoff on, same-season inputs come only from the snapshot
                    if not (snap and snap["data"]):
                        note.append(f"{kind} ({file_season}) not used: no pre-kickoff snapshot")
                    return [], False
            obj = cache.read(cache.season_path(kind, file_season))
            if not obj or not obj["data"]:
                note.append(f"{kind} ({file_season}) missing")
                return [], False
            if y >= freeze_from:
                return (obj["data"] if predates_kickoff(obj, f"{kind} ({file_season})") else []), False
            return obj["data"], False

        talent_season = y - lag
        talent_raw, talent_snap = usable("talent", talent_season, same_season=(lag == 0))
        returning_raw, returning_snap = usable("returning", y, same_season=True)
        talent_names = _local_names(raw.get(talent_season, []), names)
        returning_names = _local_names(raw[y], names)
        talent = {
            talent_names.get(r["team"], r["team"]): float(r["talent"]) for r in talent_raw if r.get("talent") is not None
        }
        talent = {t: v for t, v in talent.items() if t in fbs and t not in exclude}
        returning = {
            returning_names.get(r["team"], r["team"]): float(r[metric]) for r in returning_raw if r.get(metric) is not None
        }
        returning = {t: v for t, v in returning.items() if t in fbs}
        signals[y] = RosterSignals(normal_scores(talent), normal_scores(returning))
        t_src = ", pre-kickoff snapshot" if talent_snap else ""
        r_src = " (pre-kickoff snapshot)" if returning_snap else ""
        note.insert(1, f"talent ({talent_season} composite{t_src}) {len(talent)}/{len(fbs)}, returning{r_src} {len(returning)}/{len(fbs)}")
        notes.append(" ".join(note[:2]) + ("; " + "; ".join(note[2:]) if len(note) > 2 else ""))
    return signals, notes


def _local_names(records: list[dict], names: dict[int, str]) -> dict[str, str]:
    """A season's spelling of each team -> its canonical (latest) name."""
    local: dict[str, str] = {}
    for r in records:
        local[r["homeTeam"]] = names.get(r["homeId"], r["homeTeam"])
        local[r["awayTeam"]] = names.get(r["awayId"], r["awayTeam"])
    return local


def _season_fbs(records: list[dict], names: dict[int, str]) -> set[str]:
    out = set()
    for r in records:
        if r.get("homeClassification") == "fbs":
            out.add(names[r["homeId"]])
        if r.get("awayClassification") == "fbs":
            out.add(names[r["awayId"]])
    out.discard(FCS)
    return out
