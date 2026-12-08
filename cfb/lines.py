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


def load_lines(cache: RawCache, seasons: Iterable[int], cfg_lines: dict, fallback: bool = True) -> dict[int, Line]:
    out: dict[int, Line] = {}
    for season in seasons:
        for rec in cache.records("lines", season):
            line = pick_line(rec.get("lines") or [], list(cfg_lines["providers"]), cfg_lines.get("prefer", "closing"), fallback)
            if line is not None:
                out[int(rec["id"])] = line
    return out


def source_summary(rows: list[dict]) -> str:
    """e.g. 'Bovada closing 1588, DraftKings closing 2, no line 0' for the evaluated games."""
    counts = Counter(
        f"{r['line_provider']} {r['line_kind']}" if r.get("line_provider") else "no line" for r in rows
    )
    return ", ".join(f"{k} {v}" for k, v in counts.most_common())
