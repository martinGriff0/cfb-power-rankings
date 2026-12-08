"""SRS / Massey ratings: a least-squares fit of (capped) margins with a home-field term.

For every game:   capped_margin = r_home - r_away + HFA * (not neutral) + noise

Solved with numpy's least squares. Options:
  * ``mov_cap``: margins are clipped to +/- cap so running up the score doesn't pay.
  * ``fit_hfa``: estimate HFA from the data (weakly pulled toward ``hfa`` by
    ``hfa_prior_weight`` pseudo-games) instead of using ``hfa`` as a fixed number.
  * ``prior`` + ``prior_weight``: every team gets ``prior_weight`` pseudo-games pulling it toward
    a prior rating (last season's, regressed). This keeps week-1 ratings sane; as real games pile
    up they dominate. With ``prior_weight = 0`` it is the textbook solution, with the ratings of
    the ``anchor`` teams (FBS) constrained to sum to zero.

Ratings are always shifted so the anchor teams average 0: a rating is "points better than an
average FBS team on a neutral field".

Offense and defense (roadmap item 2) come from a second, separate fit of game totals
(``solve_totals``). Fitting each team's points is the same as fitting margin and total with equal
weight, and the two halves share no unknowns. So the margin half stays exactly this fit (capped
margins), and offense = (rating + total effect) / 2, defense = (rating - total effect) / 2. That
makes offense + defense = rating, and every margin, spread and ranking unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class SRSGame:
    home: str
    away: str
    margin: float  # home points - away points
    neutral: bool
    total: float | None = None  # home points + away points (the total fit only; the margin fit ignores it)


@dataclass
class SRSResult:
    ratings: dict[str, float]
    hfa: float

    def predict(self, home: str, away: str, neutral: bool) -> float:
        return self.ratings.get(home, 0.0) - self.ratings.get(away, 0.0) + (0.0 if neutral else self.hfa)


def cap_margin(margin: float, cap: float | None) -> float:
    if not cap:
        return float(margin)
    return float(max(-cap, min(cap, margin)))


def solve_srs(
    games: Iterable[SRSGame],
    *,
    mov_cap: float | None = None,
    hfa: float = 0.0,
    fit_hfa: bool = False,
    hfa_prior_weight: float = 0.0,
    prior: Mapping[str, float] | None = None,
    prior_weight: float = 0.0,
    anchor: Iterable[str] | None = None,
) -> SRSResult:
    games = list(games)
    prior = dict(prior or {})
    use_prior = prior_weight > 0
    teams = sorted({g.home for g in games} | {g.away for g in games} | (set(prior) if use_prior else set()))
    if not teams:
        return SRSResult({}, float(hfa))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    ncols = n + (1 if fit_hfa else 0)

    rows: list[np.ndarray] = []
    targets: list[float] = []
    for g in games:
        row = np.zeros(ncols)
        row[idx[g.home]] += 1.0
        row[idx[g.away]] -= 1.0
        target = cap_margin(g.margin, mov_cap)
        if not g.neutral:
            if fit_hfa:
                row[n] = 1.0
            else:
                target -= hfa
        rows.append(row)
        targets.append(target)

    anchor_set = set(anchor) if anchor is not None else set(teams)
    anchor_teams = [t for t in teams if t in anchor_set] or teams

    if use_prior:
        w = np.sqrt(prior_weight)
        for t in teams:
            row = np.zeros(ncols)
            row[idx[t]] = w
            rows.append(row)
            targets.append(w * prior.get(t, 0.0))
    else:
        # Ratings are only defined up to a constant; pin the anchor teams' sum to zero. This row
        # lies along the solution's free direction, so it never distorts the game fit.
        row = np.zeros(ncols)
        for t in anchor_teams:
            row[idx[t]] = 1.0
        rows.append(row)
        targets.append(0.0)

    if fit_hfa and hfa_prior_weight > 0:
        row = np.zeros(ncols)
        row[n] = np.sqrt(hfa_prior_weight)
        rows.append(row)
        targets.append(np.sqrt(hfa_prior_weight) * hfa)

    solution, *_ = np.linalg.lstsq(np.vstack(rows), np.asarray(targets), rcond=None)
    ratings = solution[:n] - np.mean([solution[idx[t]] for t in anchor_teams])
    fitted_hfa = float(solution[n]) if fit_hfa else float(hfa)
    return SRSResult({t: float(ratings[idx[t]]) for t in teams}, fitted_hfa)


@dataclass
class TotalsResult:
    effects: dict[str, float]  # points a team adds to a game's total vs. an average FBS team
    points: float  # points per team in a game between two average FBS teams

    def predict(self, home: str, away: str) -> float:
        return 2.0 * self.points + self.effects.get(home, 0.0) + self.effects.get(away, 0.0)


def solve_totals(
    games: Iterable[SRSGame],
    *,
    points: float,
    points_prior_weight: float = 0.0,
    prior: Mapping[str, float] | None = None,
    prior_weight: float = 0.0,
    anchor: Iterable[str] | None = None,
) -> TotalsResult:
    """The total half of the points model (roadmap item 2). For every game:

        total = 2 * points + effect_home + effect_away + noise

    a least-squares fit of the ACTUAL totals (no cap: the margin cap lives in the margin half). No
    home-field term: home field moves points from one side to the other, not the total.
      * ``points``: the published scoring level, i.e. points per team when two average anchor (FBS)
        teams meet. ``points_prior_weight`` pseudo-games pull THAT level toward the given value
        (with no games at all it is that value). The pseudo-game acts on points + the anchor teams'
        mean effect, so team effects can't soak up a level change behind the prior's back
        (Astra item 2 review: three 60-point games gave 29.6 instead of 28.3);
      * ``prior`` + ``prior_weight``: each team's effect is pulled toward its prior by
        ``prior_weight`` pseudo-games, exactly like the margin fit's prior. The priors are first
        centered on the anchor teams, so a change in which teams are FBS doesn't move the level.
        With ``prior_weight = 0`` the anchor teams' effects are constrained to sum to zero instead.
    Effects are then shifted so the anchor teams average exactly 0 and ``points`` absorbs the shift,
    so no predicted total changes."""
    games = [g for g in games if g.total is not None]
    prior = dict(prior or {})
    use_prior = prior_weight > 0
    teams = sorted({g.home for g in games} | {g.away for g in games} | (set(prior) if use_prior else set()))
    if not teams:
        return TotalsResult({}, float(points))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    rows: list[np.ndarray] = []
    targets: list[float] = []
    for g in games:
        row = np.zeros(n + 1)
        row[idx[g.home]] += 1.0
        row[idx[g.away]] += 1.0
        row[n] = 2.0
        rows.append(row)
        targets.append(float(g.total))

    anchor_set = set(anchor) if anchor is not None else set(teams)
    anchor_teams = [t for t in teams if t in anchor_set] or teams

    if use_prior:  # center the priors on the anchor teams; the FCS pool (outside the anchor) keeps its own
        center = float(np.mean([prior.get(t, 0.0) for t in anchor_teams]))
        prior = {t: prior.get(t, 0.0) - (center if t in anchor_set else 0.0) for t in teams}
        w = np.sqrt(prior_weight)
        for t in teams:
            row = np.zeros(n + 1)
            row[idx[t]] = w
            rows.append(row)
            targets.append(w * prior.get(t, 0.0))
    else:
        row = np.zeros(n + 1)
        for t in anchor_teams:
            row[idx[t]] = 1.0
        rows.append(row)
        targets.append(0.0)

    weight = points_prior_weight if games else max(points_prior_weight, 1.0)  # no games: the prior decides
    if weight > 0:  # a pseudo-game between two average anchor teams: total = 2 * (points + mean anchor effect)
        row = np.zeros(n + 1)
        row[n] = 2.0 * np.sqrt(weight)
        for t in anchor_teams:
            row[idx[t]] += 2.0 * np.sqrt(weight) / len(anchor_teams)
        rows.append(row)
        targets.append(2.0 * np.sqrt(weight) * points)

    solution, *_ = np.linalg.lstsq(np.vstack(rows), np.asarray(targets), rcond=None)
    shift = float(np.mean([solution[idx[t]] for t in anchor_teams]))
    return TotalsResult({t: float(solution[idx[t]]) - shift for t in teams}, float(solution[n]) + shift)
