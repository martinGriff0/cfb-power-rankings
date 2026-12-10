"""Walk-forward backtest: predict every game from earlier games only, then grade it against the
actual result and against the betting line. Each row also carries the pregame predicted total (SRS
total half, roadmap item 2), graded against the betting total the same way (roadmap item 3)."""

from __future__ import annotations

from typing import Iterable

from .config import SEALED_HOLDOUT
from .data import Game
from .engine import Engine, Snapshot
from .lines import Line, TotalLine

COLUMNS = [
    "game_id", "season", "week", "season_type", "date", "split",
    "home", "away", "neutral", "conference_game", "home_conf", "away_conf",
    "model_margin", "srs_margin", "elo_margin",
    "line_margin", "line_provider", "line_kind",
    "actual_margin", "model_error", "line_error",
    "model_pick", "model_su", "line_su",
    "edge", "ats_pick", "ats_result",
    "model_total", "actual_total",
    "line_total", "total_line_provider", "total_line_kind",
    "total_error", "line_total_error", "total_edge", "ou_pick", "ou_result",
]  # fmt: skip


def ats_grade(pick_home: bool, actual: float, line: float) -> str:
    """W/L/P for a pick against the spread. The home side covers when actual > line margin."""
    if actual == line:
        return "P"
    home_covers = actual > line
    return "W" if home_covers == pick_home else "L"


def make_row(
    game: Game,
    model: float,
    srs: float,
    elo: float,
    line: Line | None,
    split: str,
    total: float | None = None,
    total_line: TotalLine | None = None,
    spreads_only: bool = False,
) -> dict:
    """One graded game. ``spreads_only`` (item 4's holdout look) leaves every total column empty. Margins are home minus away; errors are prediction minus actual.

    Predictions are rounded FIRST and every graded column is derived from the rounded values,
    so anyone re-grading from games.csv (a spreadsheet, the report page) gets identical results.
    """
    model, srs, elo = round(model, 2), round(srs, 2), round(elo, 2)
    actual = game.margin
    row = {
        "game_id": game.id,
        "season": game.season,
        "week": game.week,
        "season_type": game.season_type,
        "date": game.start.date().isoformat(),
        "split": split,
        "home": game.home_name,
        "away": game.away_name,
        "neutral": int(game.neutral),
        "conference_game": int(game.conference_game),
        "home_conf": game.home_conf or "",
        "away_conf": game.away_conf or "",
        "model_margin": model,
        "srs_margin": srs,
        "elo_margin": elo,
        "line_margin": None,
        "line_provider": "",
        "line_kind": "",
        "actual_margin": actual,
        "model_error": round(model - actual, 2),
        "line_error": None,
        "model_pick": game.home_name if model >= 0 else game.away_name,
        "model_su": int((model >= 0) == (actual > 0)),
        "line_su": None,
        "edge": None,
        "ats_pick": "",
        "ats_result": "",
        "model_total": None if total is None or spreads_only else round(total, 2),
        "actual_total": None if spreads_only else game.home_points + game.away_points,
        "line_total": None,
        "total_line_provider": "",
        "total_line_kind": "",
        "total_error": None,
        "line_total_error": None,
        "total_edge": None,
        "ou_pick": "",
        "ou_result": "",
    }
    grade_total(row, None if spreads_only else total_line)
    if line is not None:
        edge = round(model - line.margin, 2)
        row.update(
            line_margin=line.margin,
            line_provider=line.provider,
            line_kind=line.kind,
            line_error=round(line.margin - actual, 2),
            line_su=None if line.margin == 0 else int((line.margin > 0) == (actual > 0)),
            edge=edge,
        )
        if edge != 0:
            pick_home = edge > 0
            row["ats_pick"] = game.home_name if pick_home else game.away_name
            row["ats_result"] = ats_grade(pick_home, actual, line.margin)
    return row


def grade_total(row: dict, total_line: TotalLine | None) -> None:
    """Over/under, exactly like the spread: the (already rounded) predicted total against the line's
    total. The model takes the over when it predicts more points than the line; a push when the game
    lands on the line; no pick when the model equals the line."""
    model, actual = row["model_total"], row["actual_total"]
    if model is not None:
        row["total_error"] = round(model - actual, 2)
    if total_line is None:
        return
    row.update(
        line_total=total_line.total,
        total_line_provider=total_line.provider,
        total_line_kind=total_line.kind,
        line_total_error=round(total_line.total - actual, 2),
    )
    if model is None:
        return
    edge = round(model - total_line.total, 2)
    row["total_edge"] = edge
    if edge != 0:
        over = edge > 0
        row["ou_pick"] = "over" if over else "under"
        row["ou_result"] = "P" if actual == total_line.total else ("W" if (actual > total_line.total) == over else "L")


def evaluation_rows(
    cfg: dict,
    games_by_season: dict[int, list[Game]],
    lines: dict[int, Line],
    eval_seasons: Iterable[int],
    holdout_seasons: Iterable[int] = (),
    roster: dict | None = None,
    totals: dict[int, TotalLine] | None = None,
    efficiency: dict | None = None,
    diagnostics: dict | None = None,
    spreads_only: bool = False,
) -> list[dict]:
    """Run the engine through the last evaluated season, grading each evaluated game with the
    snapshot taken BEFORE its slate (so it never sees its own or any later result). ``efficiency``
    is roadmap item 4's checked data (used only when ``model.blend.eff`` > 0); its per-season
    diagnostics go into ``diagnostics`` if given."""
    eval_seasons = set(eval_seasons)
    holdout = set(holdout_seasons)
    if holdout - eval_seasons:  # a holdout season is graded only if it's also replayed (item 4's build review)
        raise ValueError(f"holdout season(s) {sorted(holdout - eval_seasons)} must also be among the evaluated seasons")
    unsealed = sorted((eval_seasons & set(SEALED_HOLDOUT)) - holdout)
    if unsealed:  # defense in depth: the CLI only grades the holdout with --holdout, but a direct caller could try
        raise ValueError(f"season(s) {unsealed} are the sealed holdout: grade them only by passing them as holdout seasons")
    include_fcs = bool(cfg["backtest"]["include_fcs_games"])
    rows: list[dict] = []

    def on_slate(slate: tuple, games: list[Game], snap: Snapshot) -> None:
        if slate[0] not in eval_seasons:
            return
        for g in games:
            if not include_fcs and not g.fbs_vs_fbs:
                continue
            rows.append(
                make_row(
                    g,
                    snap.predict(g.home, g.away, g.neutral),
                    snap.srs_margin(g.home, g.away, g.neutral),
                    snap.elo_margin(g.home, g.away, g.neutral),
                    lines.get(g.id),
                    "holdout" if g.season in holdout else "tune",
                    None if spreads_only else snap.srs_total(g.home, g.away),
                    None if spreads_only else (totals or {}).get(g.id),
                    spreads_only=spreads_only,
                )
            )

    last = max(eval_seasons)
    engine = Engine(cfg, roster, efficiency, fit_totals=not spreads_only)
    engine.run({s: gs for s, gs in games_by_season.items() if s <= last}, on_slate=on_slate)
    if diagnostics is not None:
        diagnostics.update(engine.eff_diag)
    return rows
