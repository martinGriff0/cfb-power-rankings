"""Elo with a margin-of-victory multiplier, home-field advantage and between-season regression.

Update after each game (538-style):

    expected  = 1 / (1 + 10 ** (-(R_home + HFA - R_away) / 400))
    mult      = ln(min(|margin|, cap) + 1) * 2.2 / (winner_elo_diff * 0.001 + 2.2)
    delta     = K * mult * (actual - expected)          # actual: 1 home win, 0 loss

The second factor in ``mult`` ("autocorrelation" correction) shrinks the reward for favorites
who win big, which otherwise inflates the ratings of teams that are already rated highly.
"""

from __future__ import annotations

import math
from typing import Iterable


def expected_score(diff: float) -> float:
    """Win probability for a side that is ``diff`` Elo points better (HFA included)."""
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def mov_multiplier(margin: float, winner_elo_diff: float, cap: float | None = None, autocorrelation: bool = True) -> float:
    m = abs(margin)
    if cap:
        m = min(m, cap)
    mult = math.log(m + 1.0)
    if autocorrelation:
        mult *= 2.2 / (winner_elo_diff * 0.001 + 2.2)
    return mult


class Elo:
    def __init__(
        self,
        k: float = 25.0,
        hfa: float = 55.0,
        mov_cap: float | None = None,
        autocorrelation: bool = True,
        mean: float = 1500.0,
    ):
        self.k = float(k)
        self.hfa = float(hfa)
        self.mov_cap = mov_cap
        self.autocorrelation = autocorrelation
        self.mean = float(mean)
        self.ratings: dict[str, float] = {}

    def diff(self, home: str, away: str, neutral: bool) -> float:
        return self.ratings[home] - self.ratings[away] + (0.0 if neutral else self.hfa)

    def win_prob(self, home: str, away: str, neutral: bool) -> float:
        return expected_score(self.diff(home, away, neutral))

    def update(self, home: str, away: str, margin: float, neutral: bool) -> float:
        """Apply one result (margin = home - away points). Returns the home team's rating change."""
        d = self.diff(home, away, neutral)
        expected = expected_score(d)
        if margin > 0:
            actual, winner_diff = 1.0, d
        elif margin < 0:
            actual, winner_diff = 0.0, -d
        else:
            actual, winner_diff = 0.5, 0.0
        mult = mov_multiplier(margin, winner_diff, self.mov_cap, self.autocorrelation) if margin else 1.0
        delta = self.k * mult * (actual - expected)
        self.ratings[home] += delta
        self.ratings[away] -= delta
        return delta

    def new_season(
        self,
        teams: Iterable[str],
        regression: float,
        new_team_rating: float,
        carry: Iterable[str] = (),
    ) -> None:
        """Start a season: every returning team moves ``regression`` of the way back to the mean;
        teams new to the pool start at ``new_team_rating``; ``carry`` teams keep their rating
        unchanged (used for the shared FCS pseudo-team). Teams not listed are dropped."""
        old = self.ratings
        new: dict[str, float] = {}
        for t in teams:
            if t in old:
                new[t] = self.mean + (1.0 - regression) * (old[t] - self.mean)
            else:
                new[t] = float(new_team_rating)
        for t in carry:
            if t in old:
                new[t] = old[t]
        self.ratings = new
