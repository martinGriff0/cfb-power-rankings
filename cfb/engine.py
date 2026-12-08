"""Walk-forward rating engine shared by the weekly update and the backtest.

Seasons are processed oldest first. Inside a season, played games are grouped into slates
(one regular-season week, or one postseason day). Before each slate the engine hands out a
frozen ``Snapshot`` built ONLY from games in earlier slates; the slate's own results are applied
afterwards. That ordering is what keeps backtest predictions honest: nothing from a game's own
slate or later can reach its prediction (tests/test_no_leak.py checks this).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby
from statistics import fmean
from types import MappingProxyType
from typing import Callable, Mapping

from .data import FCS, Game, fbs_teams
from .models import Elo, SRSGame, solve_srs, solve_totals
from .preseason import RosterSignals, blend_prior, team_regression


@dataclass(frozen=True)
class Snapshot:
    """Frozen ratings at one moment: enough to predict any game or rank teams."""

    season: int
    srs: Mapping[str, float]
    srs_hfa: float
    elo: Mapping[str, float]
    elo_hfa: float
    elo_per_point: float
    elo_center: float  # mean Elo of FBS teams, so Elo can be expressed as points vs. average
    w_srs: float
    w_elo: float
    fbs: frozenset
    games_seen: int  # played games of this season included
    totals: Mapping[str, float]  # SRS total half: points a team adds to a game's total (FBS average 0)
    points: float  # SRS total half: points per team when two average FBS teams meet

    def srs_margin(self, home: str, away: str, neutral: bool) -> float:
        return self.srs.get(home, 0.0) - self.srs.get(away, 0.0) + (0.0 if neutral else self.srs_hfa)

    def srs_total(self, home: str, away: str) -> float:
        """Predicted total points (SRS total half). Home field shifts points between the teams, not
        the total, so there is no home-field term."""
        return 2.0 * self.points + self.totals.get(home, 0.0) + self.totals.get(away, 0.0)

    def offense(self, team: str) -> float:
        """Points more than an average FBS offense would score against the same defenses."""
        return (self.srs.get(team, 0.0) + self.totals.get(team, 0.0)) / 2.0

    def defense(self, team: str) -> float:
        """Points fewer than an average FBS defense would allow against the same offenses.
        offense + defense = the SRS rating."""
        return (self.srs.get(team, 0.0) - self.totals.get(team, 0.0)) / 2.0

    def elo_margin(self, home: str, away: str, neutral: bool) -> float:
        diff = self.elo[home] - self.elo[away] + (0.0 if neutral else self.elo_hfa)
        return diff / self.elo_per_point

    def predict(self, home: str, away: str, neutral: bool) -> float:
        """Predicted home margin (points): blend of the two models' predictions."""
        return self.w_srs * self.srs_margin(home, away, neutral) + self.w_elo * self.elo_margin(home, away, neutral)

    def elo_points(self, team: str) -> float:
        return (self.elo[team] - self.elo_center) / self.elo_per_point

    def rating(self, team: str) -> float:
        """Blended rating: points better than an average FBS team on a neutral field."""
        return self.w_srs * self.srs.get(team, 0.0) + self.w_elo * self.elo_points(team)


@dataclass
class Timeline:
    """Every snapshot of one season: before any game, then after each slate."""

    season: int
    preseason: Snapshot
    after: list = field(default_factory=list)  # [(slate, Snapshot)]


SlateCallback = Callable[[tuple, list, Snapshot], None]


class Engine:
    def __init__(self, cfg: dict, roster: dict[int, RosterSignals] | None = None):
        self.cfg = cfg
        self.roster = roster or {}  # season -> preseason roster signals (see preseason.py)
        e = cfg["elo"]
        blend = cfg["model"]["blend"]
        total = float(blend["srs"]) + float(blend["elo"])
        self.w_srs = float(blend["srs"]) / total
        self.w_elo = float(blend["elo"]) / total
        self.elo = Elo(
            k=e["k"], hfa=e["hfa"], mov_cap=e["mov_cap"], autocorrelation=e["autocorrelation"], mean=e["mean"]
        )
        self.season: int | None = None
        self.fbs: frozenset = frozenset()
        self.srs_prior: dict[str, float] = {}
        self.srs_final: dict[str, float] | None = None  # previous season's final SRS
        self.total_prior: dict[str, float] = {}
        self.total_final: dict[str, float] | None = None  # previous season's final total effects
        self.points_prior = float(cfg["srs"]["points_per_team"])  # then each season's final level
        self.played: list[SRSGame] = []

    # ---- season lifecycle -------------------------------------------------------------------
    def start_season(self, season: int, fbs: set[str]) -> None:
        e, s = self.cfg["elo"], self.cfg["srs"]
        p = self.cfg.get("preseason") or {}
        signals = self.roster.get(season)
        w_talent = float(p.get("talent_weight", 0) or 0)
        w_return = float(p.get("returning_weight", 0) or 0)
        use_roster = signals is not None and bool(w_talent or w_return)

        def regression(base: float, team: str) -> float:
            return team_regression(base, signals.returning_z(team), w_return)

        def target(team: str) -> float:  # points vs. an average FBS team
            return w_talent * signals.talent_z(team)

        mean, epp = float(e["mean"]), float(e["elo_per_point"])
        if not self.elo.ratings:  # very first season: no history
            self.elo.ratings = {t: mean + (target(t) * epp if use_roster else 0.0) for t in fbs}
        elif use_roster:
            old = self.elo.ratings
            new = {
                t: mean + blend_prior(old[t] - mean, regression(float(e["season_regression"]), t), target(t) * epp)
                if t in old
                else float(e["new_team_rating"])
                for t in fbs
            }
            if FCS in old:
                new[FCS] = old[FCS]
            self.elo.ratings = new
        else:  # v1 path, unchanged
            self.elo.new_season(fbs, e["season_regression"], e["new_team_rating"], carry=[FCS])
        self.elo.ratings.setdefault(FCS, float(e["fcs_rating"]))

        prev = self.srs_final
        if prev is None:
            prior = {t: target(t) if use_roster else 0.0 for t in fbs}
            prior[FCS] = float(s["fcs_prior"])
        elif use_roster:
            base = float(s["season_regression"])
            prior = {
                t: blend_prior(prev[t], regression(base, t), target(t)) if t in prev else float(s["new_team_prior"])
                for t in fbs
            }
            prior[FCS] = prev.get(FCS, float(s["fcs_prior"]))
        else:  # v1 path, unchanged
            keep = 1.0 - float(s["season_regression"])
            prior = {t: keep * prev[t] if t in prev else float(s["new_team_prior"]) for t in fbs}
            prior[FCS] = prev.get(FCS, float(s["fcs_prior"]))
        self.srs_prior = prior

        # Total half: regress last season's effects toward 0 (average); talent says nothing about
        # whether a team's games are high- or low-scoring. The FCS pool carries over, as in the margin half.
        prev_total = self.total_final or {}
        keep_total = 1.0 - float(s["total_season_regression"])
        self.total_prior = {t: keep_total * prev_total[t] if t in prev_total else 0.0 for t in fbs}
        self.total_prior[FCS] = prev_total.get(FCS, 0.0)
        self.played = []
        self.season = season
        self.fbs = frozenset(fbs)

    def snapshot(self) -> Snapshot:
        s, e = self.cfg["srs"], self.cfg["elo"]
        res = solve_srs(
            self.played,
            mov_cap=s["mov_cap"],
            hfa=float(s["hfa"]),
            fit_hfa=bool(s["fit_hfa"]),
            hfa_prior_weight=float(s["hfa_prior_games"]),
            prior=self.srs_prior,
            prior_weight=float(s["prior_games"]),
            anchor=self.fbs,
        )
        tot = solve_totals(
            self.played,
            points=self.points_prior,
            points_prior_weight=float(s["points_prior_games"]),
            prior=self.total_prior,
            prior_weight=float(s["total_prior_games"]),
            anchor=self.fbs,
        )
        return Snapshot(
            season=self.season,
            srs=MappingProxyType(dict(res.ratings)),
            srs_hfa=res.hfa,
            elo=MappingProxyType(dict(self.elo.ratings)),
            elo_hfa=self.elo.hfa,
            elo_per_point=float(e["elo_per_point"]),
            elo_center=fmean(self.elo.ratings[t] for t in self.fbs) if self.fbs else float(e["mean"]),
            w_srs=self.w_srs,
            w_elo=self.w_elo,
            fbs=self.fbs,
            games_seen=len(self.played),
            totals=MappingProxyType(dict(tot.effects)),
            points=tot.points,
        )

    def apply(self, games: list[Game]) -> None:
        for g in sorted(games, key=lambda g: (g.start, g.id)):
            self.elo.update(g.home, g.away, g.margin, g.neutral)
            self.played.append(SRSGame(g.home, g.away, g.margin, g.neutral, g.home_points + g.away_points))

    def end_season(self, final: Snapshot) -> None:
        self.srs_final = dict(final.srs)
        self.total_final = dict(final.totals)
        self.points_prior = final.points

    # ---- driver -----------------------------------------------------------------------------
    def run(
        self,
        games_by_season: dict[int, list[Game]],
        on_slate: SlateCallback | None = None,
        record_season: int | None = None,
    ) -> tuple[Snapshot, Timeline | None]:
        """Walk every season forward. ``on_slate(slate, games, snapshot_before)`` is called before
        each slate's results are applied. Returns the final snapshot and, if ``record_season`` is
        given, that season's full timeline."""
        timeline = None
        snap = None
        for season in sorted(games_by_season):
            games = games_by_season[season]
            if not games:  # a cache gap would otherwise reset every carried rating (Astra item 2 review)
                raise ValueError(f"no {season} games in the cache: fetch them first (python -m cfb fetch --season {season})")
            self.start_season(season, fbs_teams(games))
            snap = self.snapshot()
            if season == record_season:
                timeline = Timeline(season, snap)
            played = sorted((g for g in games if g.played), key=lambda g: (g.slate, g.start, g.id))
            for slate, group in groupby(played, key=lambda g: g.slate):
                slate_games = list(group)
                if on_slate is not None:
                    on_slate(slate, slate_games, snap)
                self.apply(slate_games)
                snap = self.snapshot()
                if timeline is not None and season == record_season:
                    timeline.after.append((slate, snap))
            self.end_season(snap)
        return snap, timeline
