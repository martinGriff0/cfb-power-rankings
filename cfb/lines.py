"""Pick one betting line per game from the cached /lines data.

CFBD gives several providers per game. To compare like with like we use ONE provider whenever
possible (``lines.providers`` is a priority list; the first provider with a line wins) and the
closing spread (``spread``: the last line before kickoff), falling back to that provider's
opening spread only if the closing one is missing. Every row records which provider and which
kind of line was used, and each run reports the totals.

Sign convention (verified on real data): ``spread`` is from the home team's point of view and
negative means the home team is favored, so the line's predicted home margin is ``-spread``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .cache import RawCache


@dataclass(frozen=True)
class Line:
    margin: float  # line's predicted home margin (= -spread)
    provider: str
    kind: str  # "closing" | "opening"


def pick_line(provider_lines: list[dict], providers: list[str], prefer: str = "closing", fallback: bool = True) -> Line | None:
    """The first listed provider's preferred spread; with ``fallback`` its other spread if that one is
    missing. Without ``fallback`` (the 2017-19 benchmark) a missing spread means no line."""
    fields = [("spread", "closing"), ("spreadOpen", "opening")]
    if prefer == "opening":
        fields.reverse()
    if not fallback:
        fields = fields[:1]
    for provider in providers:
        for ln in provider_lines:
            if ln.get("provider") != provider:
                continue
            for field, kind in fields:
                if ln.get(field) is not None:
                    return Line(margin=0.0 - float(ln[field]), provider=provider, kind=kind)
    return None


def load_lines(cache: RawCache, seasons: Iterable[int], cfg_lines: dict, fallback: bool = True,
               final_only: bool = False) -> dict[int, Line]:
    """``final_only`` (item 4's replication): a quote counts only if its cached record carries both final
    scores, i.e. it was cached after the game finished, so a stale pregame quote can't pass as closing."""
    out: dict[int, Line] = {}
    for season in seasons:
        for rec in cache.records("lines", season):
            if final_only and (rec.get("homeScore") is None or rec.get("awayScore") is None):
                continue
            line = pick_line(rec.get("lines") or [], list(cfg_lines["providers"]), cfg_lines.get("prefer", "closing"), fallback)
            if line is not None:
                out[int(rec["id"])] = line
    return out


def source_summary(rows: list[dict], provider: str = "line_provider", kind: str = "line_kind") -> str:
    """e.g. 'Bovada closing 1588, DraftKings closing 2, no line 0' for the evaluated games. With
    ``provider="total_line_provider", kind="total_line_kind"`` the same for the totals lines."""
    counts = Counter(f"{r[provider]} {r[kind]}" if r.get(provider) else "no line" for r in rows)
    return ", ".join(f"{k} {v}" for k, v in counts.most_common())


# ---- totals (roadmap item 3) --------------------------------------------------------------------
@dataclass(frozen=True)
class TotalLine:
    total: float  # the over/under: the line's predicted total points
    provider: str
    kind: str  # "closing" | "opening"


def pick_total(provider_lines: list[dict], providers: list[str], prefer: str = "closing", fallback: bool = True) -> TotalLine | None:
    """The over/under, chosen exactly like the spread: the first listed provider's closing total
    (``overUnder``), or its opening one (``overUnderOpen``) when ``fallback`` allows."""
    fields = [("overUnder", "closing"), ("overUnderOpen", "opening")]
    if prefer == "opening":
        fields.reverse()
    if not fallback:
        fields = fields[:1]
    for provider in providers:
        for ln in provider_lines:
            if ln.get("provider") != provider:
                continue
            for field, kind in fields:
                if ln.get(field) is not None:
                    return TotalLine(total=float(ln[field]), provider=provider, kind=kind)
    return None


def load_totals(cache: RawCache, seasons: Iterable[int], cfg_lines: dict, fallback: bool = True) -> dict[int, TotalLine]:
    out: dict[int, TotalLine] = {}
    for season in seasons:
        for rec in cache.records("lines", season):
            line = pick_total(rec.get("lines") or [], list(cfg_lines["providers"]), cfg_lines.get("prefer", "closing"), fallback)
            if line is not None:
                out[int(rec["id"])] = line
    return out
