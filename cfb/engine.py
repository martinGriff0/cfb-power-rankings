"""Walk-forward rating engine shared by the weekly update and the backtest.

Seasons are processed oldest first. Inside a season, played games are grouped into slates
(one regular-season week, or one postseason day). Before each slate the engine hands out a
frozen ``Snapshot`` built ONLY from games in earlier slates; the slate's own results are applied
afterwards. That ordering is what keeps backtest predictions honest: nothing from a game's own
slate or later can reach its prediction (tests/test_no_leak.py checks this).

Roadmap item 4 adds an optional third part, an efficiency rating (``model.blend.eff``, 0 = off).
It's a separate ledger run through the same margin SRS solver, fed each game's play-efficiency
margin instead of its score margin; see ``Engine._apply_efficiency``. At weight 0 none of it runs
and every number is exactly what it was before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import groupby
from statistics import fmean
from types import MappingProxyType
from typing import Callable, Mapping

from .data import FCS, Game, fbs_teams
from .models import Elo, SRSGame, cap_margin, solve_srs, solve_totals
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
    # Roadmap item 4's efficiency rating (points, FBS average 0) and its home field; empty and unused at weight 0.
    eff: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    eff_hfa: float = 0.0
    w_eff: float = 0.0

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

    def eff_margin(self, home: str, away: str, neutral: bool) -> float:
        return self.eff.get(home, 0.0) - self.eff.get(away, 0.0) + (0.0 if neutral else self.eff_hfa)

    def predict(self, home: str, away: str, neutral: bool) -> float:
        """Predicted home margin (points): blend of the models' predictions."""
        margin = self.w_srs * self.srs_margin(home, away, neutral) + self.w_elo * self.elo_margin(home, away, neutral)
        if self.w_eff:  # weight 0: exactly the two-part blend
            margin += self.w_eff * self.eff_margin(home, away, neutral)
        return margin

    def elo_points(self, team: str) -> float:
        return (self.elo[team] - self.elo_center) / self.elo_per_point

    def rating(self, team: str) -> float:
        """Blended rating: points better than an average FBS team on a neutral field."""
        value = self.w_srs * self.srs.get(team, 0.0) + self.w_elo * self.elo_points(team)
        if self.w_eff:
            value += self.w_eff * self.eff.get(team, 0.0)
        return value


@dataclass
class Timeline:
    """Every snapshot of one season: before any game, then after each slate."""

    season: int
    preseason: Snapshot
    after: list = field(default_factory=list)  # [(slate, Snapshot)]


SlateCallback = Callable[[tuple, list, Snapshot], None]


EFF_START_PLAYS = 65.0  # L for the very first replayed slate (pre-registered; warm-up only)


class Engine:
    def __init__(self, cfg: dict, roster: dict[int, RosterSignals] | None = None, efficiency: Mapping | None = None,
                 fit_totals: bool = True):
        self.cfg = cfg
        self.fit_totals = fit_totals  # False: spread-only replays never fit or predict a total (item 4)
        self.roster = roster or {}  # season -> preseason roster signals (see preseason.py)
        e = cfg["elo"]
        blend = cfg["model"]["blend"]
        raw_eff = float(blend.get("eff", 0) or 0)
        total = float(blend["srs"]) + float(blend["elo"]) + raw_eff
        self.w_srs = float(blend["srs"]) / total
        self.w_elo = float(blend["elo"]) / total
        self.w_eff = raw_eff / total
        # Roadmap item 4 (pre-registered 2026-12-10): the efficiency ledger. Off at weight 0.
        self.eff_on = self.w_eff > 0
        self.efficiency = dict(efficiency or {})  # game id -> EffObs (cfb.efficiency): checked pairs only
        if self.eff_on and not self.efficiency:
            raise ValueError("model.blend.eff > 0 needs efficiency data (cfb.efficiency.load_efficiency)")
        self.eff_kind = str((cfg.get("efficiency") or {}).get("margin", "per_play"))
        self.eff_prior: dict[str, float] = {}
        self.eff_final: dict[str, float] | None = None  # previous season's final efficiency rating
        self.eff_played: list[SRSGame] = []  # this season's games, margins already converted to points
        self.eff_history: list[tuple] = []  # (season, x, capped score margin, clipped?) from finished seasons
        self.eff_season_pairs: list[tuple] = []
        self.eff_c = 1.0  # this season's points conversion, fit on earlier seasons only
        self.eff_seasons_started = 0  # only the first replayed season may use c = 1
        self.eff_L = EFF_START_PLAYS  # eligible plays per offense, frozen before each slate
        self.eff_L_final: float | None = None
        self.eff_plays = 0.0
        self.eff_offenses = 0
        self.eff_diag: dict[int, dict] = {}  # season -> diagnostics (reported, never deciding)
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

        def margin_prior(prev: dict[str, float] | None) -> dict[str, float]:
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
            return prior

        self.srs_prior = margin_prior(self.srs_final)
        if self.eff_on:  # same prior rule and settings as the score SRS, on its own previous final
            self.eff_prior = margin_prior(self.eff_final)
            self._start_efficiency_season(season)

        # Total half: regress last season's effects toward 0 (average); talent says nothing about
        # whether a team's games are high- or low-scoring. The FCS pool carries over, as in the margin half.
        prev_total = self.total_final or {}
        keep_total = 1.0 - float(s["total_season_regression"])
        self.total_prior = {t: keep_total * prev_total[t] if t in prev_total else 0.0 for t in fbs}
        self.total_prior[FCS] = prev_total.get(FCS, 0.0)
        self.played = []
        self.season = season
        self.fbs = frozenset(fbs)

    def _start_efficiency_season(self, season: int) -> None:
        """Freeze this season's points conversion c from earlier seasons only, and its starting L."""
        history = self.eff_history
        sxx = sum(x * x for _, x, _, _ in history)
        sxy = sum(x * y for _, x, y, _ in history)
        if history:
            if not (math.isfinite(sxx) and math.isfinite(sxy) and sxx > 0):
                raise ValueError(f"{season}: the efficiency conversion has an unusable fit (sum x^2 = {sxx})")
            c = sxy / sxx
            if not (math.isfinite(c) and c > 0):  # a sign flip would mean the data or sides are wrong
                raise ValueError(f"{season}: efficiency conversion c = {c} is not a positive number")
        elif self.eff_seasons_started:  # pre-registered stop: no earlier pairs to fit c on
            raise ValueError(f"{season}: no earlier efficiency pairs to fit the conversion on (only the first replayed season uses c = 1)")
        else:
            c = 1.0  # first replayed season: warm-up only
        self.eff_seasons_started += 1
        self.eff_c = c
        self.eff_L = self.eff_L_final if self.eff_L_final is not None else EFF_START_PLAYS
        self.eff_plays, self.eff_offenses = 0.0, 0
        self.eff_played, self.eff_season_pairs = [], []
        shares: dict[int, float] = {}
        for yr, x, _, _ in history:
            shares[yr] = shares.get(yr, 0.0) + x * x
        self.eff_diag[season] = {
            "c": c,
            "c_games": len(history),
            "c_shares": {str(yr): v / sxx for yr, v in sorted(shares.items())} if history else {},
            "c_clip_rate": sum(1 for *_, clipped in history if clipped) / len(history) if history else None,
            "L_start": self.eff_L,
            "fbs_games": 0,
            "fbs_used": 0,
            "fcs_games": 0,
            "fcs_used": 0,
            "cap_hits": 0,
        }

    def _efficiency_x(self, obs, plays: float) -> float:
        """A game's raw efficiency margin (home minus away), before the points conversion."""
        if self.eff_kind == "per_play":  # the pre-registered arm
            return (obs.home.ppa - obs.away.ppa) * plays
        if self.eff_kind == "total":  # described only: the first draft's total PPA
            return obs.home.total_ppa - obs.away.total_ppa
        if self.eff_kind == "success_rate":  # described only: no expected-points model involved
            return (obs.home.success_rate - obs.away.success_rate) * plays
        raise ValueError(f"unknown efficiency.margin {self.eff_kind!r}")

    def _apply_efficiency(self, games: list[Game]) -> None:
        """Feed a slate's checked efficiency pairs into the ledger, with L frozen from before the slate,
        then update L. A game without a checked pair just doesn't inform this rating."""
        cap = self.cfg["srs"]["mov_cap"]
        diag = self.eff_diag[self.season]
        plays_before = self.eff_L
        for g in games:
            fbs_game = g.fbs_vs_fbs
            diag["fbs_games" if fbs_game else "fcs_games"] += 1
            obs = self.efficiency.get(g.id)
            if obs is None:
                continue
            diag["fbs_used" if fbs_game else "fcs_used"] += 1
            x = self._efficiency_x(obs, plays_before)
            margin = self.eff_c * x
            self.eff_played.append(SRSGame(g.home, g.away, margin, g.neutral))
            if fbs_game:
                capped = cap_margin(g.margin, cap)
                self.eff_season_pairs.append((g.season, x, capped, capped != g.margin))
                diag["cap_hits"] += abs(margin) > cap if cap else 0
                self.eff_plays += obs.home.plays + obs.away.plays
                self.eff_offenses += 2
        if self.eff_offenses:
            self.eff_L = self.eff_plays / self.eff_offenses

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
        totals, points = {}, self.points_prior
        if self.fit_totals:  # the totals fit never feeds the margins, so skipping it changes no prediction
            tot = solve_totals(
                self.played,
                points=self.points_prior,
                points_prior_weight=float(s["points_prior_games"]),
                prior=self.total_prior,
                prior_weight=float(s["total_prior_games"]),
                anchor=self.fbs,
            )
            totals, points = tot.effects, tot.points
        eff, eff_hfa = {}, 0.0
        if self.eff_on:
            fit = solve_srs(
                self.eff_played,
                mov_cap=s["mov_cap"],
                hfa=float(s["hfa"]),
                fit_hfa=bool(s["fit_hfa"]),
                hfa_prior_weight=float(s["hfa_prior_games"]),
                prior=self.eff_prior,
                prior_weight=float(s["prior_games"]),
                anchor=self.fbs,
            )
            eff, eff_hfa = dict(fit.ratings), fit.hfa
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
            totals=MappingProxyType(dict(totals)),
            points=points,
            eff=MappingProxyType(eff),
            eff_hfa=eff_hfa,
            w_eff=self.w_eff,
        )

    def apply(self, games: list[Game]) -> None:
        for g in sorted(games, key=lambda g: (g.start, g.id)):
            self.elo.update(g.home, g.away, g.margin, g.neutral)
            total = g.home_points + g.away_points if self.fit_totals else None  # spread-only: no total, not even held
            self.played.append(SRSGame(g.home, g.away, g.margin, g.neutral, total))
        if self.eff_on:
            self._apply_efficiency(sorted(games, key=lambda g: (g.start, g.id)))

    def end_season(self, final: Snapshot) -> None:
        self.srs_final = dict(final.srs)
        self.total_final = dict(final.totals)
        self.points_prior = final.points
        if self.eff_on:
            self.eff_final = dict(final.eff)
            self.eff_history.extend(self.eff_season_pairs)
            self.eff_season_pairs = []
            self.eff_L_final = self.eff_L
            diag = self.eff_diag[final.season]
            diag["L_end"] = self.eff_L
            diag["hfa_end"] = final.eff_hfa
            diag["cap_rate"] = diag.pop("cap_hits") / diag["fbs_used"] if diag["fbs_used"] else None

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
