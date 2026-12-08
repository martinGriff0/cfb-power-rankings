"""Turn cached raw API records into clean ``Game`` objects for the models."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from .cache import SEASON_TYPES, RawCache
from .timeutil import eastern_date, parse_time

FCS = "FCS"  # pseudo-team: every non-FBS opponent shares this one rating and is never ranked


@dataclass(frozen=True)
class Game:
    id: int
    season: int
    week: int
    season_type: str  # "regular" | "postseason"
    start: datetime
    neutral: bool
    conference_game: bool
    home: str  # model key: the FBS team's name, or FCS for any non-FBS team
    away: str
    home_name: str  # the real name, even for FCS opponents
    away_name: str
    home_conf: str | None
    away_conf: str | None
    home_points: int | None
    away_points: int | None
    completed: bool

    @property
    def played(self) -> bool:
        return self.completed and self.home_points is not None and self.away_points is not None

    @property
    def margin(self) -> int:
        """Home points minus away points."""
        return self.home_points - self.away_points

    @property
    def fbs_vs_fbs(self) -> bool:
        return self.home != FCS and self.away != FCS

    @property
    def slate(self) -> tuple:
        """Walk-forward unit. Regular season: one slate per week. Postseason: one slate per
        (Eastern) calendar day, so e.g. a CFP semifinal can use the quarterfinal results."""
        if self.season_type == "regular":
            return (self.season, 0, self.week, 0)
        return (self.season, 1, self.week, eastern_date(self.start).toordinal())


def canonical_names(raw_by_season: dict[int, list[dict]]) -> dict[int, str]:
    """team id -> the name used in the most recent season (handles renames across seasons)."""
    names: dict[int, str] = {}
    for season in sorted(raw_by_season):
        for rec in raw_by_season[season]:
            names[rec["homeId"]] = rec["homeTeam"]
            names[rec["awayId"]] = rec["awayTeam"]
    return names


def fbs_ids(records: Iterable[dict]) -> set[int]:
    ids: set[int] = set()
    for rec in records:
        if rec.get("homeClassification") == "fbs":
            ids.add(rec["homeId"])
        if rec.get("awayClassification") == "fbs":
            ids.add(rec["awayId"])
    return ids


def normalize(raw_by_season: dict[int, list[dict]]) -> dict[int, list[Game]]:
    names = canonical_names(raw_by_season)
    out: dict[int, list[Game]] = {}
    for season, records in raw_by_season.items():
        fbs = fbs_ids(records)
        games = []
        for rec in records:
            if rec.get("seasonType") not in SEASON_TYPES:
                continue
            h_fbs, a_fbs = rec["homeId"] in fbs, rec["awayId"] in fbs
            if not (h_fbs or a_fbs):
                continue
            home_name, away_name = names[rec["homeId"]], names[rec["awayId"]]
            games.append(
                Game(
                    id=int(rec["id"]),
                    season=int(rec["season"]),
                    week=int(rec["week"]),
                    season_type=rec["seasonType"],
                    start=parse_time(rec["startDate"]),
                    neutral=bool(rec.get("neutralSite")),
                    conference_game=bool(rec.get("conferenceGame")),
                    home=home_name if h_fbs else FCS,
                    away=away_name if a_fbs else FCS,
                    home_name=home_name,
                    away_name=away_name,
                    home_conf=rec.get("homeConference"),
                    away_conf=rec.get("awayConference"),
                    home_points=rec.get("homePoints"),
                    away_points=rec.get("awayPoints"),
                    completed=bool(rec.get("completed")),
                )
            )
        games.sort(key=lambda g: (g.slate, g.start, g.id))
        out[season] = games
    return out


def load_games(cache: RawCache, seasons: Iterable[int]) -> dict[int, list[Game]]:
    return normalize({season: cache.records("games", season) for season in seasons})


def fbs_teams(games: Iterable[Game]) -> set[str]:
    teams: set[str] = set()
    for g in games:
        teams.update(t for t in (g.home, g.away) if t != FCS)
    return teams


def team_conferences(games: Iterable[Game]) -> dict[str, str]:
    """Each FBS team's conference, as of its latest game."""
    conf: dict[str, str] = {}
    for g in sorted(games, key=lambda g: g.start):
        if g.home != FCS and g.home_conf:
            conf[g.home] = g.home_conf
        if g.away != FCS and g.away_conf:
            conf[g.away] = g.away_conf
    return conf


def season_summary(season: int, games: list[Game]) -> str:
    played = [g for g in games if g.played]
    by_type = Counter(g.season_type for g in played)
    fcs = sum(1 for g in played if not g.fbs_vs_fbs)
    weeks = sorted({g.week for g in games if g.season_type == "regular"})
    last = max((g.start for g in played), default=None)
    return (
        f"  {season}: {len(games)} games on file, {len(played)} played "
        f"({by_type.get('regular', 0)} regular, {by_type.get('postseason', 0)} postseason; "
        f"{fcs} vs non-FBS), {len(fbs_teams(games))} FBS teams, regular weeks "
        f"{weeks[0] if weeks else '-'}-{weeks[-1] if weeks else '-'}, last result "
        f"{last.date().isoformat() if last else '-'}"
    )
