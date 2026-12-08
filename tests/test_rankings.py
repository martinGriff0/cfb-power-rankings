"""Rankings output on the synthetic league: ranks, records, change, SOS, postseason label."""

from statistics import fmean

import pytest

from cfb.config import load_config
from cfb.data import FCS
from cfb.engine import Engine
from cfb.rankings import build_rankings, display_week, last_regular_week, snapshot_through

from .synthetic import make_league


@pytest.fixture(scope="module")
def season():
    league = make_league()
    _, timeline = Engine(load_config()).run(league, record_season=2022)
    return league[2022], timeline


def test_ranks_follow_ratings(season):
    games, timeline = season
    teams = build_rankings(2022, 5, timeline, games, "t")["teams"]
    assert [t["rank"] for t in teams] == list(range(1, len(teams) + 1))
    ratings = [t["rating"] for t in teams]
    assert ratings == sorted(ratings, reverse=True)
    assert all(t["team"] != FCS for t in teams)  # the FCS pool is never ranked


def test_records_count_every_decision_through_the_week(season):
    games, timeline = season
    last = last_regular_week(games)
    teams = build_rankings(2022, 5, timeline, games, "t")["teams"]
    played = [g for g in games if g.played and display_week(g, last) <= 5]
    assert sum(t["wins"] + t["losses"] for t in teams) == sum((g.home != FCS) + (g.away != FCS) for g in played)


def test_rank_change_is_against_the_previous_week(season):
    games, timeline = season
    now = {t["team"]: t for t in build_rankings(2022, 5, timeline, games, "t")["teams"]}
    prev = {t["team"]: t["rank"] for t in build_rankings(2022, 4, timeline, games, "t")["teams"]}
    for team, row in now.items():
        assert row["prev_rank"] == prev[team]
        assert row["rank_change"] == prev[team] - row["rank"]


def test_sos_is_mean_current_rating_of_opponents(season):
    games, timeline = season
    last = last_regular_week(games)
    snap = snapshot_through(timeline, 5, last)
    row = build_rankings(2022, 5, timeline, games, "t")["teams"][0]
    opponents = [
        g.away if g.home == row["team"] else g.home
        for g in games
        if g.played and display_week(g, last) <= 5 and row["team"] in (g.home, g.away)
    ]
    assert row["sos"] == pytest.approx(fmean(snap.rating(o) for o in opponents), abs=0.01)


def test_postseason_is_the_week_after_the_regular_season(season):
    games, timeline = season
    last = last_regular_week(games)
    post = build_rankings(2022, last + 1, timeline, games, "t")
    assert post["week_label"] == "Postseason"
    assert post["games_played"] == sum(1 for g in games if g.played)
    pre = build_rankings(2022, 0, timeline, games, "t")
    assert pre["week_label"] == "Preseason" and pre["games_played"] == 0
    assert all(t["rank_change"] is None for t in pre["teams"])
