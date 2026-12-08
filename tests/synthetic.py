"""A small synthetic league (8 FBS teams + FCS opponents, two seasons, bowls) for engine tests."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from cfb.data import FCS, Game

TEAMS = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel"]


def make_league(seed: int = 7, seasons=(2021, 2022)) -> dict[int, list[Game]]:
    rng = random.Random(seed)
    strength = {t: rng.gauss(0, 10) for t in TEAMS}
    games: list[Game] = []
    gid = 1

    def add(season, week, season_type, start, home, away, neutral):
        nonlocal gid
        h = strength.get(home, -25.0)
        a = strength.get(away, -25.0)
        margin = h - a + (0 if neutral else 2.5) + rng.gauss(0, 12)
        hp, ap = max(0, round(27 + margin / 2)), max(0, round(27 - margin / 2))
        if hp == ap:
            hp += 3
        games.append(
            Game(
                id=gid,
                season=season,
                week=week,
                season_type=season_type,
                start=start,
                neutral=neutral,
                conference_game=home != FCS and away != FCS,
                home=home,
                away=away,
                home_name=home if home != FCS else "Some FCS U",
                away_name=away if away != FCS else "Some FCS U",
                home_conf="Test" if home != FCS else None,
                away_conf="Test" if away != FCS else None,
                home_points=hp,
                away_points=ap,
                completed=True,
            )
        )
        gid += 1

    for season in seasons:
        kickoff = datetime(season, 9, 2, 17, tzinfo=timezone.utc)
        for week in range(1, 9):
            order = TEAMS[:]
            rng.shuffle(order)
            pairs = [(order[i], order[i + 1]) for i in range(0, len(order), 2)]
            if week == 1:  # two FBS-vs-FCS games, with a bye for the others
                pairs = pairs[:2] + [(order[4], FCS), (order[6], FCS)]
            for i, (home, away) in enumerate(pairs):
                start = kickoff + timedelta(weeks=week - 1, hours=3 * i)
                add(season, week, "regular", start, home, away, neutral=rng.random() < 0.1)
        # postseason on three different days -> three slates
        bowl_day = datetime(season, 12, 20, 19, tzinfo=timezone.utc)
        order = TEAMS[:]
        rng.shuffle(order)
        for i in range(3):
            add(season, 1, "postseason", bowl_day + timedelta(days=3 * i), order[2 * i], order[2 * i + 1], True)
    return {s: [g for g in games if g.season == s] for s in seasons}


def make_blowout_league() -> dict[int, list[Game]]:
    """``make_league()`` plus two blowouts far past the 28-point margin cap: a 70-0 home win in
    2021 week 3 and a 3-66 road win in 2022 week 2 (the first FBS-vs-FBS game of each week)."""
    league = make_league()
    for season, week, score in ((2021, 3, (70, 0)), (2022, 2, (3, 66))):
        target = next(g for g in league[season] if g.week == week and g.season_type == "regular" and g.fbs_vs_fbs)
        league[season] = [replace(g, home_points=score[0], away_points=score[1]) if g is target else g for g in league[season]]
    return league


def scramble_from(league: dict[int, list[Game]], cutoff_slate: tuple, seed: int = 99) -> dict[int, list[Game]]:
    """Copy of ``league`` where every game at or after ``cutoff_slate`` gets a random new score."""
    rng = random.Random(seed)
    out = {}
    for season, games in league.items():
        out[season] = [
            replace(g, home_points=rng.randint(0, 60), away_points=rng.randint(0, 60)) if g.slate >= cutoff_slate else g
            for g in games
        ]
    return out
