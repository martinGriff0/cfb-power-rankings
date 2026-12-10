"""Roadmap item 4, phase 1: the pre-registered verdict (README, 2026-12-10), read from logged runs.

    python -m cfb item4 --tune REF ARM --context REF ARM [--described RUN ...]

REF is today's model and ARM the pre-registered arm (today's settings with ``model.blend.eff`` 0.5, so
SRS, Elo and efficiency each weigh 1/3), for the tuning set (2023-24) and the context run (2021-22).
This grades nothing itself. It reads each run's games.csv, where predictions are stored at 2
decimals, and applies the four fixed pass conditions to exactly those, in exact arithmetic.

Before any per-game file is opened, every run's summary must show: one clean commit shared by all
runs, the cohort's seasons, no holdout or extra seasons, and settings equal to today's config
(``backtest.tune_seasons`` aside), plus only ``model.blend.eff`` 0.5 for the arm, or only blend and
efficiency keys for a described run. Then each run's rows must be exactly the cohort's completed
FBS-vs-FBS games from the cached schedule (sides, week, season type and final margin), each stored
prediction a finite two-decimal number, and each stored error equal to prediction minus final margin.
The verdict then uses errors derived from the predictions, never the stored error column. Paired runs
must have used the same lines. A primary run that fails any of this stops with no verdict; a
described run that fails is reported as not comparable and decides nothing either way.
"""

from __future__ import annotations

import hashlib
import json
import math
from statistics import fmean
from typing import Callable

from .cache import RawCache
from .config import ROOT, flatten, load_config
from .data import load_games
from .experiments import line_fingerprint, load_rows, load_summary
from .metrics import ats_counts

GAIN_CENTS = -10  # condition 1: the pooled 2023-24 change must be -0.10 or better (inclusive) ...
TUNE = (2023, 2024)  # ... with its interval's upper end below 0 (strict); condition 2: each of these below 0
CONTEXT = (2021, 2022)
HARM_CENTS = 15  # condition 3: each context season's interval upper end below +0.15 (strict)
Z_HUNDREDTHS = 196  # the interval's 1.96, kept exact
NUMERICAL_ZERO_INV = 10**9  # = 1 / experiments.NUMERICAL_ZERO: the same usability rule, in integers
ARM_EFF = 0.5  # the arm: today's settings with model.blend.eff 0.5 (srs 0.5, elo 0.5: thirds)
VARIED = ("model.blend.", "efficiency.")  # the only settings a described run may change
SPLITS: dict[str, Callable[[dict], bool]] = {
    "weeks 1-6": lambda r: r["season_type"] == "regular" and r["week"] <= 6,
    "week 7 on": lambda r: r["season_type"] == "regular" and r["week"] >= 7,
    "postseason": lambda r: r["season_type"] == "postseason",
}


class IncompleteInput(ValueError):
    """The runs can't be judged under the pre-registration: no verdict."""


# ---- exact paired change -------------------------------------------------------------------------
def cents(x: float) -> int:
    """A stored two-decimal value as whole hundredths (exact for values written with 2 decimals)."""
    return int(round(x * 100))


def two_decimal(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x) and abs(x * 100 - round(x * 100)) <= 1e-6


def err_cents(row: dict) -> int:
    """The registered error, from the stored prediction and the (schedule-checked) final margin."""
    return cents(row["model_margin"]) - 100 * int(row["actual_margin"])


def exact_change(base: dict[int, dict], arm: dict[int, dict], ids: list[int]) -> dict:
    """experiments.paired_change in whole hundredths, so the registered limits compare exactly.
    d = |arm error| - |reference error| per game; the team-clustered variance is kept as the integer
    N = n^2 x (its numerator in hundredths squared). Display values are floats from the same integers."""
    n = len(ids)
    d = {g: abs(err_cents(arm[g])) - abs(err_cents(base[g])) for g in ids}
    total = sum(d.values())
    scaled = {g: n * d[g] - total for g in ids}  # n x residual, an integer
    team: dict[str, int] = {}
    pair: dict[frozenset, int] = {}
    for g in ids:
        home, away = base[g]["home"], base[g]["away"]
        team[home] = team.get(home, 0) + scaled[g]
        team[away] = team.get(away, 0) + scaled[g]
        key = frozenset((home, away))
        pair[key] = pair.get(key, 0) + scaled[g]
    big_n = sum(v * v for v in team.values()) - sum(v * v for v in pair.values())
    sum_sq = sum(v * v for v in d.values())
    usable = n > 1 and big_n * NUMERICAL_ZERO_INV > n * n * sum_sq
    mean = total / n / 100 if n else None
    se = math.sqrt(big_n) / (n * n) / 100 if usable else None
    return {"n": n, "total": total, "big_n": big_n, "usable": usable, "mean": mean, "se_team": se,
            "low": mean - 1.96 * se if usable else None, "high": mean + 1.96 * se if usable else None}


def upper_below(c: dict, limit_cents: int) -> bool:
    """Exactly: is the interval's upper end, mean + 1.96 x SE, strictly below ``limit_cents``/100?
    In hundredths: total/n + 1.96 sqrt(N)/n^2 < L, i.e. 196 sqrt(N) < 100 n (L n - total)."""
    if not c["usable"]:
        return False
    n = c["n"]
    rhs = 100 * n * (limit_cents * n - c["total"])
    return rhs > 0 and Z_HUNDREDTHS * Z_HUNDREDTHS * c["big_n"] < rhs * rhs


def verdict(pool: dict, seasons: dict[int, dict]) -> tuple[str, list[str]]:
    """The four pre-registered conditions on exact changes (``exact_change`` dicts). ``pool``: 2023-24;
    ``seasons``: each of 2021-2024. Returns ("pass" | "fail" | "inconclusive", one line per condition)."""

    def show(x: float | None) -> str:
        return "unusable" if x is None else f"{x:+.3f}"

    c1 = upper_below(pool, 0) and pool["total"] <= GAIN_CENTS * pool["n"]
    c2 = all(seasons[s]["total"] < 0 for s in TUNE)
    c3 = all(upper_below(seasons[s], HARM_CENTS) for s in CONTEXT)
    unusable = [name for name, c in [("pooled 2023-24", pool)] + [(str(s), seasons[s]) for s in CONTEXT] if not c["usable"]]
    lines = [
        f"1. pooled 2023-24: change {show(pool['mean'])} (need -0.10 or better), upper end {show(pool['high'])} "
        f"(need below 0): {'met' if c1 else 'NOT met'}",
        "2. each of 2023 and 2024 below 0: " + ", ".join(f"{s} {show(seasons[s]['mean'])}" for s in TUNE) + f": {'met' if c2 else 'NOT met'}",
        "3. each of 2021 and 2022 with its upper end below +0.15: "
        + ", ".join(f"{s} {show(seasons[s]['high'])}" for s in CONTEXT) + f": {'met' if c3 else 'NOT met'}",
        "4. every interval used is usable: " + ("met" if not unusable else f"NOT met ({', '.join(unusable)})"),
    ]
    if unusable:
        return "inconclusive", lines
    return ("pass" if c1 and c2 and c3 else "fail"), lines


# ---- which runs may be judged ---------------------------------------------------------------------
def clean_commit(commit: str) -> bool:
    return bool(commit) and commit != "unknown" and not commit.endswith("-dirty")


def summary_problems(tune: tuple[str, str], context: tuple[str, str], described: list[str], live: dict) -> list[str]:
    """Checks on the summaries alone, so no per-game file is opened for a run that can't be judged."""
    problems = []
    summaries = {rid: load_summary(rid) for rid in (*tune, *context, *described)}
    commits = {s["git_commit"] for s in summaries.values()}
    if len(commits) != 1 or not clean_commit(next(iter(commits))):
        problems.append(f"all runs must come from one clean commit, got {sorted(commits)}")
    for rid, s in summaries.items():
        if s["holdout_seasons"] or s.get("extra_seasons"):
            problems.append(f"{rid} includes holdout or extra seasons")
    for (ref, arm), seasons in ((tune, TUNE), (context, CONTEXT)):
        expected = {**live, "backtest.tune_seasons": json.dumps(list(seasons))}
        for rid, want in ((ref, expected), (arm, {**expected, "model.blend.eff": ARM_EFF})):
            s = summaries[rid]
            if sorted(int(x) for x in s["tune_seasons"]) != list(seasons):
                problems.append(f"{rid} graded {s['tune_seasons']}, not {list(seasons)}")
            got = flatten(s["config"])
            off = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
            if off:
                role = "today's model" if rid == ref else "the pre-registered arm"
                problems.append(f"{rid} isn't {role} for {seasons[0]}-{seasons[1]}: {off}")
    for rid in described:
        s = summaries[rid]
        seasons = tuple(sorted(int(x) for x in s["tune_seasons"]))
        if seasons not in (TUNE, CONTEXT):
            problems.append(f"described {rid} graded {list(seasons)}")
            continue
        expected = {**live, "backtest.tune_seasons": json.dumps(list(seasons))}
        got = flatten(s["config"])
        off = sorted(k for k in set(got) | set(expected) if got.get(k) != expected.get(k) and not k.startswith(VARIED))
        if off:
            problems.append(f"described {rid} changes more than blend or efficiency settings: {off}")
    return problems


def expected_games(cfg: dict, seasons: tuple) -> dict[int, object]:
    """The cohort's gradable games from the cached schedule, named as a backtest names them."""
    cache = RawCache(ROOT / cfg["data"]["raw_dir"])
    games = load_games(cache, range(int(cfg["seasons"]["first"]), max(seasons) + 1))
    return {g.id: g for s in seasons for g in games.get(s, []) if g.played and g.fbs_vs_fbs}


def row_problems(rid: str, rows: list[dict], expected: dict) -> list[str]:
    ids = [r["game_id"] for r in rows]
    problems = []
    if len(ids) != len(set(ids)):
        problems.append(f"{rid} repeats game ids")
    missing, extra = sorted(set(expected) - set(ids)), sorted(set(ids) - set(expected))
    if missing or extra:
        problems.append(f"{rid} doesn't hold exactly the cohort's games: {len(missing)} missing (e.g. {missing[:3]}), "
                        f"{len(extra)} extra (e.g. {extra[:3]})")
    for r in rows:
        g = expected.get(r["game_id"])
        if g is None:
            continue
        if (r["season"], r["week"], r["season_type"], r["home"], r["away"], r["actual_margin"]) != (
                g.season, g.week, g.season_type, g.home_name, g.away_name, g.margin):
            problems.append(f"{rid} game {r['game_id']} doesn't match the schedule (sides, week, type or final margin)")
            break
        if not two_decimal(r["model_margin"]):
            problems.append(f"{rid} game {r['game_id']} has no finite two-decimal prediction")
            break
        if not two_decimal(r["model_error"]) or cents(r["model_error"]) != err_cents(r):
            problems.append(f"{rid} game {r['game_id']}: the stored error disagrees with prediction minus final margin")
            break
    return problems


# ---- the report ------------------------------------------------------------------------------------
def calibration_slope(rows: list[dict]) -> float | None:
    """Slope of the actual margin on the predicted margin, with an intercept (1.0 = calibrated)."""
    pred = [r["model_margin"] for r in rows]
    actual = [r["actual_margin"] for r in rows]
    if len(pred) < 2:
        return None
    mp, ma = fmean(pred), fmean(actual)
    sxx = sum((p - mp) ** 2 for p in pred)
    return sum((p - mp) * (y - ma) for p, y in zip(pred, actual)) / sxx if sxx else None


def describe(base: dict[int, dict], arm: dict[int, dict], ids: list[int]) -> dict:
    """Described numbers beside the exact change: both MAEs, calibration, ATS on Bovada closing."""
    lined = [g for g in ids if base[g].get("line_provider") == "Bovada" and base[g].get("line_kind") == "closing"]
    return {
        **exact_change(base, arm, ids),
        "base_mae": fmean(abs(err_cents(base[g])) for g in ids) / 100 if ids else None,
        "arm_mae": fmean(abs(err_cents(arm[g])) for g in ids) / 100 if ids else None,
        "base_cal": calibration_slope([base[g] for g in ids]),
        "arm_cal": calibration_slope([arm[g] for g in ids]),
        "bovada_closing": len(lined),
        "base_ats": ats_counts(base[g] for g in lined),
        "arm_ats": ats_counts(arm[g] for g in lined),
    }


def _num(x: float | None, fmt: str) -> str:
    return "unavailable" if x is None else format(x, fmt)


def row_text(label: str, c: dict) -> str:
    if not c["n"]:
        return f"  {label:<20} no games"
    interval = "unusable" if c["high"] is None else f"{c['low']:+.3f} to {c['high']:+.3f}"
    w, l, p = c["base_ats"]
    w2, l2, p2 = c["arm_ats"]
    return (f"  {label:<20} n {c['n']:>5}  MAE {_num(c['base_mae'], '.3f')} -> {_num(c['arm_mae'], '.3f')}  "
            f"change {_num(c['mean'], '+.3f')}  95% {interval:<18}  calibration {_num(c['base_cal'], '.3f')} -> "
            f"{_num(c['arm_cal'], '.3f')}  ATS {w}-{l}-{p} -> {w2}-{l2}-{p2} ({c['bovada_closing']} Bovada closing)")


def diagnostics_text(rid: str) -> list[str]:
    eff = load_summary(rid).get("efficiency") or {}
    out = []
    for season, d in (eff.get("seasons") or {}).items():
        shares = ", ".join(f"{y} {v:.0%}" for y, v in (d.get("c_shares") or {}).items()) or "none"
        out.append(f"    {season}: c {d['c']:.3f} from {d['c_games']} games (shares: {shares}; targets clipped "
                   f"{_num(d.get('c_clip_rate'), '.1%')}); L {d['L_start']:.1f} -> {_num(d.get('L_end'), '.1f')}; "
                   f"home field {_num(d.get('hfa_end'), '+.2f')}; past the cap {_num(d.get('cap_rate'), '.1%')}; "
                   f"pairs {d['fbs_used']}/{d['fbs_games']} FBS-vs-FBS, {d['fcs_used']}/{d['fcs_games']} with FCS")
    return out


def report(tune: tuple[str, str], context: tuple[str, str], described: list[str] = (), out: Callable = print) -> str:
    """Check the runs, print every season, the pool, the described numbers and the verdict; return it."""
    cfg = load_config()
    problems = summary_problems(tune, context, list(described), flatten(cfg))
    if problems:  # before any per-game file is read
        raise IncompleteInput("INCOMPLETE INPUT, no verdict: " + "; ".join(problems))
    rows: dict[str, dict[int, dict]] = {}
    for pair, seasons in ((tune, TUNE), (context, CONTEXT)):
        expected = expected_games(cfg, seasons)
        for rid in pair:
            loaded = load_rows(rid)
            found = row_problems(rid, loaded, expected)
            if found:
                raise IncompleteInput("INCOMPLETE INPUT, no verdict: " + "; ".join(found))
            rows[rid] = {r["game_id"]: r for r in loaded}
        if line_fingerprint(list(rows[pair[0]].values())) != line_fingerprint(list(rows[pair[1]].values())):
            raise IncompleteInput(f"INCOMPLETE INPUT, no verdict: {pair[0]} and {pair[1]} used different lines")
    tb, ta, cb, ca = rows[tune[0]], rows[tune[1]], rows[context[0]], rows[context[1]]
    per_season = {s: describe(cb, ca, [g for g, r in cb.items() if r["season"] == s]) for s in CONTEXT}
    per_season.update({s: describe(tb, ta, [g for g, r in tb.items() if r["season"] == s]) for s in TUNE})
    pool = describe(tb, ta, [g for g, r in tb.items() if r["season"] in TUNE])

    commit = load_summary(tune[0])["git_commit"]
    config_hash = hashlib.sha256(json.dumps(flatten(cfg), sort_keys=True, default=str).encode()).hexdigest()[:16]
    out(f"Item 4, phase 1 (retrospective): arm {tune[1]} vs today's model {tune[0]} (2023-24), arm {context[1]} vs "
        f"{context[0]} (2021-22). Change = arm minus today's model, mean absolute error from the stored 2-decimal "
        "predictions; team-clustered 95% intervals.")
    out(f"All runs from commit {commit}; judged against config.yaml as loaded now (settings hash {config_hash}).")
    for s in (*CONTEXT, *TUNE):
        out(row_text(str(s), per_season[s]))
    out(row_text("pooled 2023-24", pool))
    out("Efficiency part of the arm, by replayed season (c: points per unit of margin; L: plays per offense):")
    for rid in (tune[1], context[1]):
        out(f"  {rid}:")
        for line in diagnostics_text(rid):
            out(line)
    out("Described only (never deciding): by part of the season, each cohort pooled")
    for name, test in SPLITS.items():
        for label, (b, a) in (("2023-24", (tb, ta)), ("2021-22", (cb, ca))):
            out(row_text(f"{name} {label}", describe(b, a, [g for g, r in b.items() if test(r)])))
    for rid in described:
        s = load_summary(rid)
        seasons = tuple(sorted(int(x) for x in s["tune_seasons"]))
        ref, b = (tune[0], tb) if seasons == TUNE else (context[0], cb)
        loaded = load_rows(rid)
        found = row_problems(rid, loaded, expected_games(cfg, seasons))
        a = {r["game_id"]: r for r in loaded}
        if found or line_fingerprint(loaded) != line_fingerprint(list(b.values())):
            out(f"Described {rid}: not comparable ({'; '.join(found) or 'different lines'})")
            continue
        flat = flatten(s["config"])
        out(f"Described {rid} vs {ref} ({', '.join(f'{k}={v}' for k, v in sorted(flat.items()) if k.startswith(VARIED))}):")
        for season in seasons:
            out(row_text(str(season), describe(b, a, [g for g, r in b.items() if r["season"] == season])))
    result, lines = verdict(pool, per_season)
    out("Pre-registered conditions (exact arithmetic on stored hundredths):")
    for line in lines:
        out("  " + line)
    out(f"VERDICT: {result.upper()}" + ("" if result == "pass" else " (the weight stays 0)"))
    return result
