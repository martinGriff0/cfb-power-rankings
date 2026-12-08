"""SRS solver on tiny hand-made schedules whose answers can be worked out on paper."""

import pytest

from cfb.models import SRSGame, cap_margin, solve_srs


def g(home, away, margin, neutral=True):
    return SRSGame(home, away, margin, neutral)


def test_one_game_splits_the_margin():
    r = solve_srs([g("A", "B", 10)]).ratings
    assert r["A"] == pytest.approx(5.0)
    assert r["B"] == pytest.approx(-5.0)


def test_consistent_round_robin_is_fit_exactly():
    # A beats B by 10, B beats C by 10, A beats C by 20: every margin is explained exactly.
    r = solve_srs([g("A", "B", 10), g("B", "C", 10), g("A", "C", 20)]).ratings
    assert r == pytest.approx({"A": 10.0, "B": 0.0, "C": -10.0})


def test_rock_paper_scissors_cancels_out():
    r = solve_srs([g("A", "B", 10), g("B", "C", 10), g("C", "A", 10)]).ratings
    assert r == pytest.approx({"A": 0.0, "B": 0.0, "C": 0.0}, abs=1e-9)


def test_least_squares_averages_inconsistent_results():
    # A beats B by 10 and by 20 on neutral fields: best fit is a 15-point gap.
    r = solve_srs([g("A", "B", 10), g("A", "B", 20)]).ratings
    assert r["A"] - r["B"] == pytest.approx(15.0)


def test_fitted_home_field_advantage():
    # A wins by 10 at home, B wins by 4 at home, A wins by 3 on a neutral field.
    # Normal equations give HFA = (10 + 4) / 2 = 7 and A - B = 3.
    res = solve_srs([g("A", "B", 10, neutral=False), g("B", "A", 4, neutral=False), g("A", "B", 3)], fit_hfa=True)
    assert res.hfa == pytest.approx(7.0)
    assert res.ratings == pytest.approx({"A": 1.5, "B": -1.5})


def test_fixed_home_field_advantage_is_subtracted():
    # A wins by 10 at home with HFA fixed at 4: 6 points of that is "A is better".
    res = solve_srs([g("A", "B", 10, neutral=False)], hfa=4.0)
    assert res.hfa == 4.0
    assert res.ratings == pytest.approx({"A": 3.0, "B": -3.0})
    assert res.predict("A", "B", neutral=False) == pytest.approx(10.0)
    assert res.predict("A", "B", neutral=True) == pytest.approx(6.0)


def test_margin_cap_limits_blowouts():
    assert cap_margin(50, 28) == 28 and cap_margin(-50, 28) == -28 and cap_margin(7, 28) == 7
    assert cap_margin(50, None) == 50
    r = solve_srs([g("A", "B", 50)], mov_cap=28).ratings
    assert r == pytest.approx({"A": 14.0, "B": -14.0})


def test_prior_shrinks_toward_prior_ratings():
    # One 10-point game plus 1 pseudo-game per team at prior 0:
    # minimize (10 - (a - b))^2 + a^2 + b^2  ->  a = -b = 10/3.
    r = solve_srs([g("A", "B", 10)], prior={"A": 0.0, "B": 0.0}, prior_weight=1.0).ratings
    assert r == pytest.approx({"A": 10 / 3, "B": -10 / 3})


def test_team_without_games_keeps_its_prior():
    r = solve_srs(
        [g("A", "B", 10)], prior={"A": 0.0, "B": 0.0, "C": 5.0}, prior_weight=1.0, anchor={"A", "B"}
    ).ratings
    assert r == pytest.approx({"A": 10 / 3, "B": -10 / 3, "C": 5.0})


def test_anchor_centers_fbs_teams_and_rates_the_fcs_pool():
    # FBS teams A and B average zero; the FCS pseudo-team is rated against them.
    games = [g("A", "FCS", 30), g("B", "FCS", 20)]
    r = solve_srs(games, anchor={"A", "B"}).ratings
    assert r == pytest.approx({"A": 5.0, "B": -5.0, "FCS": -25.0})


def test_ratings_average_zero_over_anchor_teams():
    games = [g("A", "B", 3, False), g("C", "A", 17, False), g("B", "C", 6), g("D", "A", -4, False), g("C", "D", 21)]
    r = solve_srs(games, mov_cap=28, fit_hfa=True).ratings
    assert sum(r.values()) == pytest.approx(0.0, abs=1e-9)
