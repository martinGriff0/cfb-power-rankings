"""Raw API response cache and fetch planning.

Layout (JSON, committed to the repo):

    data/raw/calendar/<year>.json
    data/raw/games/<year>/<seasonType>_w<NN>.json
    data/raw/lines/<year>/<seasonType>_w<NN>.json
    data/raw/talent/<year>.json        team talent composite (one record per team)
    data/raw/returning/<year>.json     returning production (one record per team)
    data/raw/snapshots/<kind>/<year>.json   pre-kickoff research snapshot of talent / returning

Every file is ``{"meta": {...}, "data": [...]}`` where ``data`` holds the API's records exactly
as returned. A whole-season response is split into one file per week so that later runs can
re-fetch only the weeks that are missing or not final yet. Talent and returning production are
preseason, once-per-season numbers: one call per season, never re-fetched once non-empty.

A snapshot is the season's OWN numbers as they stood before its first kickoff, kept for testing
same-season inputs. It lives apart from the regular file on purpose: the next season's lagged
input (``talent_lag: 1``) is the regular file, fetched and frozen before THAT season's opener, so
an early or partial snapshot can never become a later season's permanent input.

API-call policy (free tier = 1,000 calls/month):
  * a season with nothing cached is fetched with ONE call (``seasonType=both``);
  * afterwards a week is re-fetched only when it is missing (its calendar window has opened) or
    not final yet (see ``needs_refresh``), one call per week, or one whole-season call when that
    is cheaper (``data.bulk_threshold``);
  * finished seasons never need a calendar call; the in-progress season's calendar is cached
    and refreshed at most every ``data.calendar_max_age_days``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from .api import CFBDClient
from .timeutil import current_season, iso, parse_time, season_complete, utcnow

SEASON_TYPES = ("regular", "postseason")
ENDPOINTS = {"games": "/games", "lines": "/lines"}
SEASON_ENDPOINTS = {"talent": "/talent", "returning": "/player/returning"}  # one file per season
WeekKey = tuple  # (season_type, week)


def week_sort_key(key: WeekKey) -> tuple:
    return (SEASON_TYPES.index(key[0]) if key[0] in SEASON_TYPES else 9, key[1])


def week_label(key: WeekKey) -> str:
    return f"{'post' if key[0] == 'postseason' else 'wk'}{key[1]}"


def record_final(kind: str, rec: dict) -> bool:
    """A game record is final once completed; a line record once the game has a score."""
    if kind == "games":
        return bool(rec.get("completed"))
    return rec.get("homeScore") is not None and rec.get("awayScore") is not None


@dataclass
class CalendarWeek:
    key: WeekKey
    start: datetime | None
    end: datetime | None
    first_game: datetime | None

    @property
    def kickoff(self) -> datetime | None:
        return self.first_game or self.start


def needs_refresh(meta: dict, now: datetime, grace_days: float) -> bool:
    """Should a cached week be fetched again?

    No  - it was fetched ``grace_days`` after its week ended (anything unfinished by then was
          cancelled or moved, so asking again would waste a call);
    No  - every game was final and it was fetched after the week's window closed;
    No  - its earliest unfinished game hasn't kicked off yet (nothing new to learn);
    Yes - otherwise: a game has kicked off and isn't final, the file is empty, or it was fetched
          while the window was still open (late additions such as CFP rounds, score fixes).
    """
    week_end = parse_time(meta.get("week_end"))
    fetched = parse_time(meta.get("fetched_at"))
    if week_end and fetched and fetched >= week_end + timedelta(days=grace_days):
        return False
    all_final = meta.get("records", 0) > 0 and meta.get("all_final")
    if all_final and week_end and fetched and fetched >= week_end:
        return False
    first_pending = parse_time(meta.get("first_pending"))
    if first_pending is not None and first_pending > now:
        return False
    return True


@dataclass
class FetchPlan:
    mode: str  # "none" | "season" | "weeks"
    weeks: list = field(default_factory=list)
    reason: str = ""

    @property
    def calls(self) -> int:
        return {"none": 0, "season": 1}.get(self.mode, len(self.weeks))


def plan_fetch(
    cached: dict,
    calendar: list[CalendarWeek] | None,
    now: datetime,
    complete: bool,
    bulk_threshold: int,
    grace_days: float,
) -> FetchPlan:
    """Decide the cheapest way to bring one season/kind up to date. Pure function (tested)."""
    if not cached:  # nothing for this season yet: one call gets the whole schedule, even before kickoff
        return FetchPlan("season", [], "nothing cached for this season yet")
    keys = set(cached)
    if calendar:  # weeks whose window has opened but that we have no file for yet
        keys |= {w.key for w in calendar if w.kickoff is not None and w.kickoff <= now}
    stale = sorted(
        (k for k in keys if k not in cached or needs_refresh(cached[k], now, grace_days)),
        key=week_sort_key,
    )
    if not stale:
        return FetchPlan("none", [], "every cached week is final or has no game in progress")
    label = ", ".join(week_label(k) for k in stale)
    if len(stale) >= bulk_threshold:
        return FetchPlan("season", stale, f"{len(stale)} weeks missing/not final ({label}); one season call is cheaper")
    return FetchPlan("weeks", stale, f"missing/not final: {label}")


class RawCache:
    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)

    def week_path(self, kind: str, year: int, key: WeekKey) -> Path:
        return self.raw_dir / kind / str(year) / f"{key[0]}_w{int(key[1]):02d}.json"

    def calendar_path(self, year: int) -> Path:
        return self.raw_dir / "calendar" / f"{year}.json"

    def season_path(self, kind: str, year: int) -> Path:
        return self.raw_dir / kind / f"{year}.json"

    def snapshot_path(self, kind: str, year: int) -> Path:
        return self.raw_dir / "snapshots" / kind / f"{year}.json"

    def season_records(self, kind: str, year: int) -> list[dict]:
        obj = self.read(self.season_path(kind, year))
        return obj["data"] if obj else []

    @staticmethod
    def read(path: Path) -> dict | None:
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def write(path: Path, meta: dict, data: list) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"meta": meta, "data": data}, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        tmp.replace(path)

    def week_files(self, kind: str, year: int) -> dict:
        folder = self.raw_dir / kind / str(year)
        out = {}
        if folder.exists():
            for path in folder.glob("*_w*.json"):
                season_type, week = path.stem.rsplit("_w", 1)
                out[(season_type, int(week))] = path
        return out

    def cached_weeks(self, kind: str, year: int) -> dict:
        return {key: self.read(path)["meta"] for key, path in self.week_files(kind, year).items()}

    def records(self, kind: str, year: int) -> list[dict]:
        """Every cached record for a season, de-duplicated by id (newest fetch wins), so a game
        that was rescheduled into another week is only counted once."""
        best: dict = {}
        files = sorted(self.week_files(kind, year).items(), key=lambda kv: week_sort_key(kv[0]))
        for _, path in files:
            obj = self.read(path)
            fetched = obj["meta"].get("fetched_at", "")
            for rec in obj["data"]:
                prev = best.get(rec["id"])
                if prev is None or fetched >= prev[0]:
                    best[rec["id"]] = (fetched, rec)
        return [rec for _, rec in best.values()]

    def calendar(self, year: int) -> tuple[list[CalendarWeek], datetime | None] | None:
        obj = self.read(self.calendar_path(year))
        if obj is None:
            return None
        weeks = [
            CalendarWeek(
                (w["seasonType"], int(w["week"])),
                parse_time(w.get("startDate")),
                parse_time(w.get("endDate")),
                parse_time(w.get("firstGameStart")),
            )
            for w in obj["data"]
            if w.get("seasonType") in SEASON_TYPES
        ]
        return weeks, parse_time(obj["meta"].get("fetched_at"))


class Fetcher:
    """Brings the cache up to date for a season while spending as few API calls as possible."""

    def __init__(
        self,
        cache: RawCache,
        client: CFBDClient,
        data_cfg: dict,
        now: datetime | None = None,
        log: Callable[[str], None] = print,
        verbose: bool = True,
        clock: Callable[[], datetime] = utcnow,
    ):
        self.cache = cache
        self.client = client
        self.cfg = data_cfg
        self.now = now or utcnow()
        self.clock = clock  # "now" at the moment a response arrives (injectable for tests)
        self.log = log
        self.verbose = verbose  # False: only mention seasons that actually need fetching

    def calendar_for(self, year: int, dry_run: bool = False) -> list[CalendarWeek] | None:
        cached = self.cache.calendar(year)
        if season_complete(year, self.now):
            return cached[0] if cached else None  # a finished season doesn't need one
        max_age = timedelta(days=float(self.cfg.get("calendar_max_age_days", 7)))
        if cached and cached[1] and self.now - cached[1] < max_age:
            return cached[0]
        if dry_run:
            self.log(f"  {year} calendar: would fetch (1 call)")
            return cached[0] if cached else None
        data = self.client.get("/calendar", year=year)
        meta = {"endpoint": "/calendar", "params": {"year": year}, "fetched_at": iso(self.now), "records": len(data)}
        self.cache.write(self.cache.calendar_path(year), meta, data)
        return self.cache.calendar(year)[0]

    def ensure(self, kind: str, year: int, dry_run: bool = False) -> FetchPlan:
        calendar = self.calendar_for(year, dry_run)
        plan = plan_fetch(
            self.cache.cached_weeks(kind, year),
            calendar,
            self.now,
            season_complete(year, self.now),
            int(self.cfg.get("bulk_threshold", 3)),
            float(self.cfg.get("final_grace_days", 7)),
        )
        if self.verbose or plan.mode != "none":
            self.log(f"  {year} {kind}: {plan.mode} ({plan.calls} call{'s' if plan.calls != 1 else ''}) - {plan.reason}")
        if dry_run or plan.mode == "none":
            return plan
        week_ends = {w.key: w.end for w in calendar or []}
        if plan.mode == "season":
            params = self._params(kind, year=year, seasonType="both")
            self._store(kind, year, self.client.get(ENDPOINTS[kind], **params), params, "season", plan.weeks, week_ends)
        else:
            for key in plan.weeks:
                params = self._params(kind, year=year, week=key[1], seasonType=key[0])
                self._store(kind, year, self.client.get(ENDPOINTS[kind], **params), params, "week", [key], week_ends)
        return plan

    def first_kickoff(self, year: int):
        """The season's first scheduled start in the cache, or None without a cached schedule."""
        starts = [parse_time(r["startDate"]) for r in self.cache.records("games", year) if r.get("startDate")]
        return min(starts) if starts else None

    def season_started(self, year: int, at=None) -> bool:
        """Has the season's first game surely kicked off? With no schedule cached, only once it's a
        past season. Used where acting too early is the risk (fetching a season's own file)."""
        at = at or self.clock()
        kickoff = self.first_kickoff(year)
        return kickoff <= at if kickoff else year < current_season(at)

    def may_have_started(self, year: int, at=None) -> bool:
        """Could the season's first game have kicked off? With no schedule cached, from August 1 of
        its year. Used where acting too late is the risk (a lagged input's deadline)."""
        at = at or self.clock()
        kickoff = self.first_kickoff(year)
        return kickoff <= at if kickoff else year <= current_season(at)

    def season_fbs(self, year: int) -> set[str]:
        """The season's FBS teams, spelled as in its own game records."""
        records = self.cache.records("games", year)
        return {r[f"{side}Team"] for r in records for side in ("home", "away") if r.get(f"{side}Classification") == "fbs"}

    @staticmethod
    def coverage(records: list[dict], fbs: set[str], value_field: str) -> float:
        """Share of the FBS teams with a usable value (not just listed)."""
        return len({r.get("team") for r in records if r.get(value_field) is not None} & fbs) / len(fbs) if fbs else 0.0

    def ensure_season_file(
        self,
        kind: str,
        year: int,
        dry_run: bool = False,
        value_field: str | None = None,
        min_coverage: float | None = None,
        deadline: bool = False,
    ) -> bool:
        """Talent / returning production: fetch once per season (refetch only while empty, e.g.
        before the numbers are published), and never before that season's first kickoff: until then
        its numbers go only in the pre-kickoff snapshot.

        With ``value_field`` and ``min_coverage`` (lagged talent, the next season's input), a copy
        covering less than ``min_coverage`` of the season's FBS teams is retried, one call per run,
        until the NEXT season may have started, and replaced only by better coverage that arrives
        before then. With ``deadline`` (the next season is under the freeze), a missing or empty file
        isn't fetched once the next season may have started, and a response arriving after that isn't
        saved: a copy saved then couldn't be its input. Send and receipt use the same rule
        (``may_have_started``). Returns True if an API call was made."""
        path = self.cache.season_path(kind, year)
        cached = self.cache.read(path)
        quality = value_field is not None and min_coverage is not None
        fbs = self.season_fbs(year) if quality else set()
        share = None  # coverage of the copy being retried, if any
        if cached is not None and cached["meta"].get("records", 0) > 0:
            current = self.coverage(cached["data"], fbs, value_field) if quality and fbs else 1.0
            if current >= (min_coverage or 0.0):
                if self.verbose:
                    self.log(f"  {year} {kind}: cached ({cached['meta']['records']} teams)")
                return False
            if self.may_have_started(year + 1):
                self.log(f"  {year} {kind}: covers {current:.0%} of FBS teams; frozen (the {year + 1} season may have started)")
                return False
            share = current
            self.log(f"  {year} {kind}: covers {share:.0%} of FBS teams, under {min_coverage:.0%}; "
                     f"{'would retry' if dry_run else 'retrying'} before the {year + 1} opener (1 call)")
        else:
            if not self.season_started(year):
                self.log(f"  {year} {kind}: not fetched before the {year} opener (until then only the pre-kickoff snapshot is saved)")
                return False
            if deadline and self.may_have_started(year + 1):
                self.log(f"  {year} {kind}: missed: not saved before the {year + 1} season may have started, "
                         f"so a copy fetched now couldn't be its input; not fetched")
                return False
            self.log(f"  {year} {kind}: {'would fetch' if dry_run else 'fetching'} (1 call)")
        if dry_run:
            return False
        data = self.client.get(SEASON_ENDPOINTS[kind], year=year)
        received = self.clock()  # when the response arrived, not when the command started
        if (share is not None or deadline) and self.may_have_started(year + 1, at=received):
            kept = "kept the earlier copy" if share is not None else "nothing saved"
            self.log(f"  {year} {kind}: the response arrived after the {year + 1} season may have started; not saved ({kept})")
            return True
        if share is not None and self.coverage(data, fbs, value_field) <= share:
            self.log(f"  {year} {kind}: retry not better ({len(data)} records); kept the earlier copy")
            return True
        meta = {"endpoint": SEASON_ENDPOINTS[kind], "params": {"year": year}, "fetched_at": iso(received), "records": len(data)}
        if quality and fbs:
            meta["fbs_coverage"] = f"{round(self.coverage(data, fbs, value_field) * len(fbs))}/{len(fbs)} with a usable {value_field}"
        self.cache.write(path, meta, data)
        return True

    def capture_snapshot(
        self,
        kind: str,
        year: int,
        fbs_spellings: set[str],
        kickoff,
        min_coverage: float = 0.9,
        value_field: str = "talent",
    ) -> str | None:
        """Before a season's first kickoff, save that season's talent / returning-production numbers
        as a dated pre-kickoff snapshot (one call per run) under data/raw/snapshots/, never in the
        regular file. It retries on later runs while the saved copy is missing, empty, or has a
        usable ``value_field`` for less than ``min_coverage`` of the season's FBS teams; never after
        kickoff. A response that arrives after kickoff is not saved, so it can never replace an
        eligible pre-kickoff copy. Returns a note, or None."""
        if kickoff is None or not fbs_spellings or self.clock() >= kickoff:
            return None
        path = self.cache.snapshot_path(kind, year)
        old = self.cache.read(path)

        def coverage(records: list[dict]) -> float:  # teams with a usable value, not just listed
            return len({r.get("team") for r in records if r.get(value_field) is not None} & fbs_spellings) / len(fbs_spellings)

        if old and old["meta"].get("snapshot") == "pre-kickoff" and coverage(old["data"]) >= min_coverage:
            return None
        data = self.client.get(SEASON_ENDPOINTS[kind], year=year)
        received = self.clock()
        if received >= kickoff:
            kept = "kept the earlier pre-kickoff copy" if old and old["meta"].get("snapshot") == "pre-kickoff" else "no pre-kickoff copy exists"
            return f"{year} {kind}: response arrived after kickoff, so it was not saved ({kept})"
        if not data or coverage(data) == 0 or (old and old["data"] and coverage(data) <= coverage(old["data"])):
            return f"{year} {kind}: pre-kickoff snapshot not improved ({len(data)} records); will retry before kickoff"
        meta = {
            "endpoint": SEASON_ENDPOINTS[kind],
            "params": {"year": year},
            "fetched_at": iso(received),
            "records": len(data),
            "snapshot": "pre-kickoff",
            "first_kickoff": iso(kickoff),
            "fbs_coverage": f"{round(coverage(data) * len(fbs_spellings))}/{len(fbs_spellings)} with a usable {value_field}",
        }
        self.cache.write(path, meta, data)
        return f"{year} {kind}: saved pre-kickoff snapshot, FBS coverage {meta['fbs_coverage']}"

    @staticmethod
    def _params(kind: str, **params) -> dict:
        if kind == "games":
            params["classification"] = "fbs"  # games with at least one FBS team
        return params

    def _store(self, kind, year, data, params, via, expected, week_ends) -> None:
        groups: dict = {key: [] for key in expected}  # expected weeks get a file even if empty
        for rec in data:
            if rec.get("seasonType") in SEASON_TYPES:
                groups.setdefault((rec["seasonType"], int(rec["week"])), []).append(rec)
        for key, recs in groups.items():
            recs.sort(key=lambda r: (r.get("startDate") or "", r["id"]))
            end = week_ends.get(key)
            if end is None:
                starts = [parse_time(r["startDate"]) for r in recs if r.get("startDate")]
                end = max(starts) + timedelta(days=1) if starts else self.now
            pending = [r["startDate"] for r in recs if not record_final(kind, r) and r.get("startDate")]
            meta = {
                "endpoint": ENDPOINTS[kind],
                "params": params,
                "fetched_via": via,
                "fetched_at": iso(self.now),
                "week_end": iso(end),
                "records": len(recs),
                "all_final": all(record_final(kind, r) for r in recs),
                "first_pending": iso(min(parse_time(s) for s in pending)) if pending else None,
            }
            self.cache.write(self.cache.week_path(kind, year, key), meta, recs)
