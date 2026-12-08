"""Elo update on hand-computed examples."""

import math

import pytest

from cfb.models import Elo, expected_score, mov_multiplier


def elo(**kw):
    e = Elo(**{"k": 20.0, "hfa": 55.0, "mov_cap": 28, "autocorrelation": True, "mean": 1500.0, **kw})
    e.ratings = {"A": 1500.0, "B": 1500.0}
    return e


def test_expected_score():
    assert expected_score(0) == pytest.approx(0.5)
    assert expected_score(400) == pytest.approx(10 / 11)
    assert expected_score(-400) == pytest.approx(1 / 11)


def test_home_field_advantage_raises_home_win_probability():
    e = elo()
    assert e.win_prob("A", "B", neutral=True) == pytest.approx(0.5)
    assert e.win_prob("A", "B", neutral=False) == pytest.approx(expected_score(55))


def test_known_update_even_teams_neutral_site():
    # Equal teams, neutral, home wins by 7: mult = ln(8), delta = 20 * ln(8) * (1 - 0.5).
    e = elo()
    delta = e.update("A", "B", margin=7, neutral=True)
    assert delta == pytest.approx(10 * math.log(8))
    assert e.ratings["A"] == pytest.approx(1500 + 10 * math.log(8))
    assert e.ratings["B"] == pytest.approx(1500 - 10 * math.log(8))


def test_known_update_road_win_with_home_field():
    # B wins by 3 at A: home expected = E(55); B's winner diff = -55.
    e = elo()
    exp_home = expected_score(55)
    mult = math.log(4) * 2.2 / (-55 * 0.001 + 2.2)
    delta = e.update("A", "B", margin=-3, neutral=False)
    assert delta == pytest.approx(20 * mult * (0 - exp_home))
    assert e.ratings["B"] == pytest.approx(1500 - delta)


def test_updates_are_zero_sum():
    e = elo()
    e.ratings = {"A": 1612.0, "B": 1433.0}
    before = sum(e.ratings.values())
    e.update("A", "B", margin=-17, neutral=False)
    assert sum(e.ratings.values()) == pytest.approx(before)


def test_margin_cap():
    capped, uncapped = elo(), elo(mov_cap=None)
    capped.update("A", "B", 50, True)
    reference = elo()
    reference.update("A", "B", 28, True)
    uncapped.update("A", "B", 50, True)
    assert capped.ratings["A"] == pytest.approx(reference.ratings["A"])
    assert uncapped.ratings["A"] > capped.ratings["A"]


def test_autocorrelation_damps_favorites_and_boosts_underdogs():
    assert mov_multiplier(20, winner_elo_diff=200) == pytest.approx(math.log(21) * 2.2 / 2.4)
    assert mov_multiplier(20, winner_elo_diff=-200) == pytest.approx(math.log(21) * 2.2 / 2.0)
    assert mov_multiplier(20, 200, autocorrelation=False) == pytest.approx(math.log(21))


def test_upset_moves_ratings_more_than_expected_win():
    favorite_wins = elo()
    favorite_wins.ratings = {"A": 1700.0, "B": 1400.0}
    d1 = favorite_wins.update("A", "B", 10, True)
    upset = elo()
    upset.ratings = {"A": 1700.0, "B": 1400.0}
    d2 = upset.update("A", "B", -10, True)
    assert abs(d2) > 3 * abs(d1)


def test_new_season_regression_new_teams_and_carry():
    e = Elo(mean=1500.0)
    e.ratings = {"A": 1700.0, "B": 1300.0, "Gone": 1600.0, "FCS": 1100.0}
    e.new_season(["A", "B", "New"], regression=0.25, new_team_rating=1350.0, carry=["FCS"])
    assert e.ratings == pytest.approx({"A": 1650.0, "B": 1350.0, "New": 1350.0, "FCS": 1100.0})
