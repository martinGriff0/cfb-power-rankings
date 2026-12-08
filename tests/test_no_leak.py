"""Walk-forward predictions may only use games played BEFORE the game being predicted."""

import pytest

from cfb.config import load_config
from cfb.engine import Engine

from .synthetic import make_league, scramble_from


def predictions(league, cfg):
    preds = {}

    def record(slate, games, snapshot):
        for g in games:
            preds[g.id] = (g.slate, snapshot.predict(g.home, g.away, g.neutral))

    Engine(cfg).run(league, on_slate=record)
    return preds


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize(
    "cutoff",
    [
        (2021, 0, 1, 0),  # very first slate
        (2022, 0, 4, 0),  # mid second season
        (2022, 1, 1, None),  # first postseason day of season two (filled in below)
    ],
)
def test_changing_results_from_a_slate_on_never_changes_earlier_or_same_slate_predictions(cfg, cutoff):
    league = make_league()
    if cutoff[3] is None:
        cutoff = min(g.slate for g in league[2022] if g.season_type == "postseason")
    base = predictions(league, cfg)
    scrambled = predictions(scramble_from(league, cutoff), cfg)

    checked = 0
    for gid, (slate, pred) in base.items():
        if slate <= cutoff:  # includes the cutoff slate itself: its own results are scrambled too
            assert scrambled[gid][1] == pred, f"game {gid} in slate {slate} saw a later result"
            checked += 1
    assert checked > 0
    later = [gid for gid, (slate, _) in base.items() if slate > cutoff]
    if later:  # sanity: the scramble really does change predictions after the cutoff
        assert any(scrambled[gid][1] != base[gid][1] for gid in later)


def test_backtest_rows_ignore_results_from_the_same_and_later_slates(cfg):
    """Same check through the real backtest code path that writes the per-game files."""
    from cfb.backtest import evaluation_rows

    league = make_league()
    cutoff = (2022, 0, 4, 0)
    slate_of = {g.id: g.slate for games in league.values() for g in games}
    base = {r["game_id"]: r for r in evaluation_rows(cfg, league, {}, [2022])}
    scrambled = {r["game_id"]: r for r in evaluation_rows(cfg, scramble_from(league, cutoff), {}, [2022])}
    early = [gid for gid in base if slate_of[gid] <= cutoff]
    assert early
    for gid in early:
        for col in ("model_margin", "srs_margin", "elo_margin", "model_total"):
            assert scrambled[gid][col] == base[gid][col]


@pytest.mark.parametrize("cutoff", [(2021, 0, 1, 0), (2022, 0, 4, 0)])
def test_predicted_totals_only_use_earlier_slates(cfg, cutoff):
    def totals(league):
        out = {}

        def record(slate, games, snapshot):
            for g in games:
                out[g.id] = (g.slate, snapshot.srs_total(g.home, g.away))

        Engine(cfg).run(league, on_slate=record)
        return out

    league = make_league()
    base, scrambled = totals(league), totals(scramble_from(league, cutoff))
    early = [gid for gid, (slate, _) in base.items() if slate <= cutoff]
    assert early and all(scrambled[gid][1] == base[gid][1] for gid in early)
    later = [gid for gid, (slate, _) in base.items() if slate > cutoff]
    assert any(scrambled[gid][1] != base[gid][1] for gid in later)  # sanity: the scramble does reach later totals


def test_dropping_all_future_games_gives_the_same_predictions(cfg):
    league = make_league()
    base = predictions(league, cfg)
    cutoff = (2022, 0, 5, 0)
    truncated = {s: [g for g in games if g.slate <= cutoff] for s, games in league.items()}
    trunc = predictions(truncated, cfg)
    for gid, (slate, pred) in trunc.items():
        assert pred == pytest.approx(base[gid][1], abs=1e-9)
    assert len(trunc) < len(base)
