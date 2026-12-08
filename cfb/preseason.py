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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Iterable, Mapping

from .cache import RawCache
from .data import FCS, canonical_names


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


def weights_active(cfg: dict) -> bool:
    p = cfg.get("preseason") or {}
    return bool(float(p.get("talent_weight", 0) or 0) or float(p.get("returning_weight", 0) or 0))


def load_roster_signals(cache: RawCache, seasons: Iterable[int], cfg: dict) -> tuple[dict[int, RosterSignals], list[str]]:
    """Signals for every season in ``seasons`` that has cached roster data. Returns the signals and
    a coverage note per season (how many FBS teams had each signal)."""
    p = cfg["preseason"]
    seasons = sorted(seasons)
    raw = {y: cache.records("games", y) for y in seasons}
    names = canonical_names(raw)  # same canonical names load_games uses for these seasons
    exclude = set(p.get("talent_exclude") or [])
    metric = p.get("returning_metric", "usage")
    signals: dict[int, RosterSignals] = {}
    notes: list[str] = []
    for y in seasons:
        if y < int(p["first_season"]):
            continue
        talent_raw, returning_raw = cache.season_records("talent", y), cache.season_records("returning", y)
        if not talent_raw and not returning_raw:
            continue
        local = {}
        for r in raw[y]:  # this season's spelling of each team -> canonical name
            local[r["homeTeam"]] = names[r["homeId"]]
            local[r["awayTeam"]] = names[r["awayId"]]
        fbs = {t for t in _season_fbs(raw[y], names)}
        talent = {
            local.get(r["team"], r["team"]): float(r["talent"]) for r in talent_raw if r.get("talent") is not None
        }
        returning = {
            local.get(r["team"], r["team"]): float(r[metric]) for r in returning_raw if r.get(metric) is not None
        }
        talent = {t: v for t, v in talent.items() if t in fbs and t not in exclude}
        returning = {t: v for t, v in returning.items() if t in fbs}
        signals[y] = RosterSignals(normal_scores(talent), normal_scores(returning))
        notes.append(f"{y}: talent {len(talent)}/{len(fbs)}, returning {len(returning)}/{len(fbs)}")
    return signals, notes


def _season_fbs(records: list[dict], names: dict[int, str]) -> set[str]:
    out = set()
    for r in records:
        if r.get("homeClassification") == "fbs":
            out.add(names[r["homeId"]])
        if r.get("awayClassification") == "fbs":
            out.add(names[r["awayId"]])
    out.discard(FCS)
    return out
