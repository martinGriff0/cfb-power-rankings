"""The cached data itself: properties the walk-forward guarantee relies on."""

from itertools import groupby

import pytest

from cfb.config import ROOT, load_config
from cfb.cache import RawCache
from cfb.data import load_games

SEASONS = range(2016, 2025)  # every cached season before the sealed 2025 holdout


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "games" / "2024").exists(), reason="needs the committed data cache")
def test_earlier_slates_kicked_off_earlier_in_every_cached_season():
    """Predictions use games from earlier slates (weeks; postseason days). In every cached season
    that also means games that kicked off earlier: no game in a slate starts after any game in the
    next slate, so a slate's predictions never use a game played after them."""
    cfg = load_config()
    games = load_games(RawCache(ROOT / cfg["data"]["raw_dir"]), SEASONS)
    checked = 0
    for season in SEASONS:
        played = sorted((g for g in games[season] if g.played), key=lambda g: (g.slate, g.start, g.id))
        slates = [list(group) for _, group in groupby(played, key=lambda g: g.slate)]
        assert len(slates) > 20, season
        for earlier, later in zip(slates, slates[1:]):
            assert max(g.start for g in earlier) <= min(g.start for g in later), (season, earlier[0].slate, later[0].slate)
            checked += 1
    assert checked > 200
