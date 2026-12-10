"""Fetch planning must never waste API calls (free tier: 1,000/month)."""

from datetime import datetime, timedelta, timezone

from cfb.cache import CalendarWeek, Fetcher, RawCache, needs_refresh, plan_fetch
from cfb.timeutil import iso

NOW = datetime(2026, 10, 4, 13, 0, tzinfo=timezone.utc)  # a Sunday morning in week 6
DAY = timedelta(days=1)


def meta(fetched, week_end, all_final, records=50, first_pending=None):
    return {
        "fetched_at": iso(fetched),
        "week_end": iso(week_end),
        "all_final": all_final,
        "records": records,
        "first_pending": iso(first_pending) if first_pending else None,
    }


def week_window(n):
    """Week n's window: Monday n weeks after Aug 24, 2026, lasting 7 days."""
    start = datetime(2026, 8, 24, 7, tzinfo=timezone.utc) + timedelta(weeks=n)
    return start, start + 7 * DAY


def calendar(last_week=12):
    weeks = []
    for n in range(1, last_week + 1):
        start, end = week_window(n)
        weeks.append(CalendarWeek(("regular", n), start, end, start))
    return weeks


def finished_weeks(upto):
    out = {}
    for n in range(1, upto + 1):
        _, end = week_window(n)
        out[("regular", n)] = meta(end + DAY, end, True)
    return out


def test_nothing_cached_for_a_finished_season_is_one_call():
    plan = plan_fetch({}, None, NOW, complete=True, bulk_threshold=3, grace_days=7)
    assert plan.mode == "season" and plan.calls == 1


def test_a_new_season_gets_its_schedule_before_kickoff():
    preseason = datetime(2026, 8, 2, 13, tzinfo=timezone.utc)  # a Sunday in August: no week has opened
    plan = plan_fetch({}, calendar(), preseason, complete=False, bulk_threshold=3, grace_days=7)
    assert plan.mode == "season" and plan.calls == 1


def test_up_to_date_cache_needs_no_calls():
    cached = finished_weeks(5)
    start6, end6 = week_window(6)
    cached[("regular", 6)] = meta(start6, end6, False, first_pending=start6 + 4 * DAY)  # Fri game
    plan = plan_fetch(cached, calendar(), start6 + DAY, complete=False, bulk_threshold=3, grace_days=7)
    assert plan.mode == "none" and plan.calls == 0


def test_only_the_week_with_a_finished_but_unfetched_game_is_refetched():
    cached = finished_weeks(5)
    start6, end6 = week_window(6)
    cached[("regular", 6)] = meta(start6, end6, False, first_pending=start6 + 5 * DAY)
    plan = plan_fetch(cached, calendar(), start6 + 6 * DAY, complete=False, bulk_threshold=3, grace_days=7)
    assert plan.mode == "weeks" and plan.weeks == [("regular", 6)] and plan.calls == 1


def test_week_fetched_while_its_window_was_open_is_refetched_once():
    start, end = week_window(5)
    during = meta(end - DAY, end, True)  # Sunday fetch: all final, window still open
    assert needs_refresh(during, end + DAY, grace_days=7)
    after = meta(end + timedelta(hours=2), end, True)  # Monday fetch after the window closed
    assert not needs_refresh(after, end + DAY, grace_days=7)


def test_cancelled_game_stops_refetching_after_grace_period():
    start, end = week_window(3)
    stuck = meta(end + 2 * DAY, end, False, first_pending=start + 5 * DAY)
    assert needs_refresh(stuck, end + 3 * DAY, grace_days=7)
    settled = meta(end + 8 * DAY, end, False, first_pending=start + 5 * DAY)
    assert not needs_refresh(settled, end + 9 * DAY, grace_days=7)


def test_missing_week_whose_window_opened_is_fetched():
    cached = finished_weeks(5)
    start6, _ = week_window(6)
    plan = plan_fetch(cached, calendar(), start6 + DAY, complete=False, bulk_threshold=3, grace_days=7)
    assert plan.weeks == [("regular", 6)]


def test_many_stale_weeks_use_one_season_call():
    cached = finished_weeks(2)
    start6, _ = week_window(6)
    plan = plan_fetch(cached, calendar(), start6 + DAY, complete=False, bulk_threshold=3, grace_days=7)
    assert plan.mode == "season" and plan.calls == 1


class FakeClient:
    def __init__(self, records):
        self.records = records
        self.calls = []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        out = [r for r in self.records if r["season"] == params["year"]]
        if "week" in params:
            out = [r for r in out if r["week"] == params["week"] and r["seasonType"] == params["seasonType"]]
        return out


def fake_game(gid, week, season_type="regular", completed=True):
    return {
        "id": gid,
        "season": 2023,
        "week": week,
        "seasonType": season_type,
        "startDate": f"2023-09-{week:02d}T20:00:00.000Z",
        "completed": completed,
    }


def test_fetcher_splits_one_season_call_into_week_files_and_then_stops(tmp_path):
    records = [fake_game(1, 1), fake_game(2, 1), fake_game(3, 2), fake_game(4, 1, "postseason")]
    client = FakeClient(records)
    cache = RawCache(tmp_path)
    now = datetime(2024, 6, 1, tzinfo=timezone.utc)
    cfg = {"bulk_threshold": 3, "final_grace_days": 7}
    fetcher = Fetcher(cache, client, cfg, now=now, log=lambda _: None)

    fetcher.ensure("games", 2023)
    assert len(client.calls) == 1
    assert client.calls[0][1]["seasonType"] == "both"
    assert set(cache.week_files("games", 2023)) == {("regular", 1), ("regular", 2), ("postseason", 1)}
    assert sorted(r["id"] for r in cache.records("games", 2023)) == [1, 2, 3, 4]

    fetcher.ensure("games", 2023)  # everything is final: no more calls
    assert len(client.calls) == 1


# ---- the weekly update's lines step (a Codex session's change, reviewed) --------------------------
def test_a_lines_failure_is_only_a_warning():
    from cfb.__main__ import refresh_lines
    from cfb.api import ApiError

    class Failing:
        def ensure(self, kind, season):
            assert (kind, season) == ("lines", 2026)
            raise ApiError("GET /lines failed: timed out")

    class Working:
        def ensure(self, kind, season):
            return None

    assert "could not refresh 2026 betting lines: GET /lines failed" in refresh_lines(Failing(), 2026)
    assert refresh_lines(Working(), 2026) is None


def test_a_garbled_response_is_an_api_error(monkeypatch):
    import pytest

    from cfb.api import ApiError, CFBDClient

    class Garbled:
        status_code = 200
        headers = {"X-CallLimit-Remaining": "959"}
        text = "<html>upstream error</html>"

        def json(self):
            raise ValueError("Expecting value: line 1 column 1 (char 0)")

    class Session:
        def get(self, *args, **kwargs):
            return Garbled()

    client = CFBDClient("not-a-real-key")  # no network: the session is replaced
    monkeypatch.setattr(client, "_connect", lambda: Session())
    with pytest.raises(ApiError, match="isn't JSON"):
        client.get("/lines", year=2026)
    assert len(client.calls) == 1 and client.remaining == "959"  # still counted and logged
