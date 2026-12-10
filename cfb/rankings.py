"""Weekly power rankings: rank, record, rating, change from last week, strength of schedule, and
the SRS part split into offense and defense.

Week numbering follows CFBD's regular-season weeks; the postseason (bowls + CFP) is treated as
one extra week after the last regular-season week and labeled "Postseason". Week 0 means
"preseason": ratings carried over from last season before any game is played.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

from .data import FCS, Game, team_conferences
from .engine import Snapshot, Timeline

VOLATILE = ("generated_at",)


def last_regular_week(games: list[Game]) -> int:
    return max((g.week for g in games if g.season_type == "regular"), default=0)


def display_week(game_or_slate, last_regular: int) -> int:
    slate = game_or_slate.slate if isinstance(game_or_slate, Game) else game_or_slate
    return slate[2] if slate[1] == 0 else last_regular + 1


def week_label(week: int, last_regular: int) -> str:
    if week == 0:
        return "Preseason"
    return "Postseason" if week > last_regular else f"Week {week}"


def snapshot_through(timeline: Timeline, week: int, last_regular: int) -> Snapshot:
    """Ratings after every game whose display week is <= ``week``."""
    snap = timeline.preseason
    for slate, after in timeline.after:
        if display_week(slate, last_regular) > week:
            break
        snap = after
    return snap


def _exact(x: float) -> float:
    """Values are kept effectively exact (6 decimals) so pages sort on the real numbers, not the
    rounded ones they show; ties are then virtually impossible. Six decimals rather than every
    digit so last-bit floating-point differences between machines don't rewrite the files."""
    return round(x, 6)


def _rank(values: dict[str, float], rating: dict[str, float]) -> dict[str, int]:
    """1 = highest value. Equal values go to the higher-rated team, then by name (the same tie
    rule the rankings page uses when sorting any column)."""
    order = sorted(values, key=lambda t: (-values[t], -rating[t], t))
    return {t: i for i, t in enumerate(order, 1)}


def build_rankings(
    season: int, week: int, timeline: Timeline, games: list[Game], generated_at: str, model_info: dict | None = None
) -> dict:
    last_regular = last_regular_week(games)
    now = snapshot_through(timeline, week, last_regular)
    prev = snapshot_through(timeline, week - 1, last_regular) if week > 0 else None
    played = [g for g in games if g.played and display_week(g, last_regular) <= week]

    teams = sorted(now.fbs)
    rating = {t: now.rating(t) for t in teams}
    rank = _rank(rating, rating)
    prev_rating = {t: prev.rating(t) for t in teams} if prev else {}
    prev_rank = _rank(prev_rating, prev_rating) if prev else {}

    wins = {t: 0 for t in teams}
    losses = {t: 0 for t in teams}
    opponents: dict[str, list[str]] = {t: [] for t in teams}
    for g in played:
        for team, opp, won in ((g.home, g.away, g.margin > 0), (g.away, g.home, g.margin < 0)):
            if team == FCS:
                continue
            (wins if won else losses)[team] += 1
            opponents[team].append(opp)
    sos = {t: fmean(now.rating(o) for o in opponents[t]) for t in teams if opponents[t]}
    sos_rank = _rank(sos, rating)
    offense = {t: now.offense(t) for t in teams}  # offense + defense = the SRS part (roadmap item 2)
    defense = {t: now.defense(t) for t in teams}
    offense_rank, defense_rank = _rank(offense, rating), _rank(defense, rating)
    conference = team_conferences(games)

    rows = []
    for t in sorted(teams, key=lambda t: rank[t]):
        rows.append(
            {
                "rank": rank[t],
                "team": t,
                "conference": conference.get(t, ""),
                "wins": wins[t],
                "losses": losses[t],
                "record": f"{wins[t]}-{losses[t]}",
                "rating": _exact(rating[t]),
                "srs": _exact(now.srs.get(t, 0.0)),
                "elo": _exact(now.elo[t]),
                "elo_points": _exact(now.elo_points(t)),
                "prev_rank": prev_rank.get(t),
                "rank_change": (prev_rank[t] - rank[t]) if t in prev_rank else None,
                "rating_change": _exact(rating[t] - prev_rating[t]) if t in prev_rating else None,
                "sos": _exact(sos[t]) if t in sos else None,
                "sos_rank": sos_rank.get(t),
                "offense": _exact(offense[t]),
                "offense_rank": offense_rank[t],
                "defense": _exact(defense[t]),
                "defense_rank": defense_rank[t],
            }
        )
    last_game = max((g.start for g in played), default=None)
    return {
        "season": season,
        "week": week,
        "week_label": week_label(week, last_regular),
        "generated_at": generated_at,
        "games_through": last_game.date().isoformat() if last_game else None,
        "games_played": len(played),
        "fbs_teams": len(rows),
        "model": {
            "blend": {"srs": round(now.w_srs, 3), "elo": round(now.w_elo, 3)},
            "home_field": round(now.w_srs * now.srs_hfa + now.w_elo * now.elo_hfa / now.elo_per_point
                                + (now.w_eff * now.eff_hfa if now.w_eff else 0.0), 2),
            "srs_hfa": round(now.srs_hfa, 2),
            "fcs_rating": round(now.rating(FCS), 2),
            "points_per_team": round(now.points, 2),  # average FBS offense vs. average FBS defense
            **(model_info or {}),
        },
        "teams": rows,
    }


def write_json_if_changed(path: Path, data: dict) -> bool:
    """Write unless only volatile fields (timestamps) would change, so scheduled runs that find
    nothing new don't create commits. Returns True if the file was written."""
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
        strip = lambda d: {k: v for k, v in d.items() if k not in VOLATILE}  # noqa: E731
        if strip(old) == strip(data):
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return True
