"""Small date/time helpers (all times are UTC-aware)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

# Bowl season (December-January) is always on US Eastern *standard* time, so a fixed offset is
# exact for grouping postseason games by calendar day without needing a time-zone database.
EASTERN_STANDARD = timezone(timedelta(hours=-5))


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def eastern_date(dt: datetime) -> date:
    return dt.astimezone(EASTERN_STANDARD).date()


def current_season(now: datetime) -> int:
    """August-December belong to that year's season; January-July to the previous one."""
    return now.year if now.month >= 8 else now.year - 1


def season_complete(year: int, now: datetime) -> bool:
    """The title game is played in mid/late January, so by February 1 a season is over."""
    return now >= datetime(year + 1, 2, 1, tzinfo=timezone.utc)
