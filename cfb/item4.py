"""Roadmap item 4, phase 1: the pre-registered verdict (README, 2026-12-10), read from logged runs.

    python -m cfb item4 --tune BASE ARM --context BASE ARM [--described RUN ...]

BASE is today's model (``model.blend.eff`` 0) and ARM the pre-registered arm (srs 0.5, elo 0.5, eff 0.5,
``efficiency.margin`` per_play), for the tuning set (2023-24) and the context run (2021-22). This grades
nothing itself: it reads each run's games.csv, where predictions are stored at 2 decimals, and applies
the four fixed pass conditions below to exactly those. A pair must be like for like: same code, same
graded games and final margins, and the same settings apart from the blend and efficiency keys.
Described runs (other weights and margins) get the same per-season numbers and never a verdict.
"""

from __future__ import annotations

from statistics import fmean
from typing import Callable

from .config import flatten
from .experiments import games_fingerprint, line_fingerprint, load_rows, load_summary, paired_change
from .metrics import ats_counts

GAIN = -0.10  # condition 1: the pooled 2023-24 change must be this or better ...
TUNE = (2023, 2024)  # ... with its interval's upper end below 0; condition 2: each of these below 0
CONTEXT = (2021, 2022)
HARM = 0.15  # condition 3: each context season's interval upper end below this
ARM_SETTINGS = {"model.blend.srs": 0.5, "model.blend.elo": 0.5, "model.blend.eff": 0.5, "efficiency.margin": "per_play"}
VARIED = ("model.blend.", "efficiency.")  # the only settings a compared pair may differ in
SPLITS: dict[str, Callable[[dict], bool]] = {
    "weeks 1-6": lambda r: r["season_type"] == "regular" and r["week"] <= 6,
    "week 7 on": lambda r: r["season_type"] == "regular" and r["week"] >= 7,
    "postseason": lambda r: r["season_type"] == "postseason",
}


def pair_problems(base_id: str, arm_id: str, seasons: tuple, primary: bool) -> list[str]:
    """Why two runs can't be compared under the pre-registration (empty if they can)."""
    a, b = load_summary(base_id), load_summary(arm_id)
    problems = []
    if a["git_commit"] != b["git_commit"]:
        problems.append(f"different code ({a['git_commit']} vs {b['git_commit']})")
    for s in (a, b):
        if sorted(int(x) for x in s["tune_seasons"]) != list(seasons):
            problems.append(f"{s['run_id']} graded {s['tune_seasons']}, not {list(seasons)}")
        if s["holdout_seasons"] or s.get("extra_seasons"):
            problems.append(f"{s['run_id']} includes holdout or extra seasons")
    fa, fb = flatten(a["config"]), flatten(b["config"])
    outside = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k) and not k.startswith(VARIED))
    if outside:
        problems.append(f"settings differ beyond the blend and efficiency keys: {outside}")
    if float(fa.get("model.blend.eff", 0) or 0) != 0:
        problems.append(f"the reference {base_id} must have model.blend.eff 0")
    if primary:
        wrong = {k: fb.get(k) for k, v in ARM_SETTINGS.items() if fb.get(k) != v}
        if wrong:
            problems.append(f"{arm_id} isn't the pre-registered arm: {wrong}")
    rows_a, rows_b = load_rows(base_id), load_rows(arm_id)
    if games_fingerprint(rows_a) != games_fingerprint(rows_b):
        problems.append("the two runs graded different games or recorded different final margins")
    elif line_fingerprint(rows_a) != line_fingerprint(rows_b):  # ATS is described only, but still like for like
        problems.append("the two runs used different lines")
    return problems


def by_id(run_id: str) -> dict[int, dict]:
    return {r["game_id"]: r for r in load_rows(run_id)}


def calibration_slope(rows: list[dict]) -> float | None:
    """Slope of the actual margin on the predicted margin, with an intercept (1.0 = calibrated)."""
    pred = [r["model_margin"] for r in rows]
    actual = [r["actual_margin"] for r in rows]
    if len(pred) < 2:
        return None
    mp, ma = fmean(pred), fmean(actual)
    sxx = sum((p - mp) ** 2 for p in pred)
    return sum((p - mp) * (y - ma) for p, y in zip(pred, actual)) / sxx if sxx else None


def compare(base: dict[int, dict], arm: dict[int, dict], ids: list[int]) -> dict:
    """The paired change (arm minus reference) over ``ids``, with both MAEs and described numbers."""
    p = paired_change(base, arm, ids) if ids else {"n": 0, "mean": None, "se": None, "se_team": None, "low": None, "high": None}
    rows_b, rows_a = [base[g] for g in ids], [arm[g] for g in ids]
    lined = [g for g in ids if base[g].get("line_provider") == "Bovada" and base[g].get("line_kind") == "closing"]
    return {
        **p,
        "base_mae": fmean(abs(r["model_error"]) for r in rows_b) if ids else None,
        "arm_mae": fmean(abs(r["model_error"]) for r in rows_a) if ids else None,
        "base_cal": calibration_slope(rows_b),
        "arm_cal": calibration_slope(rows_a),
        "bovada_closing": len(lined),
        "base_ats": ats_counts(base[g] for g in lined),
        "arm_ats": ats_counts(arm[g] for g in lined),
    }


def _signed(x: float | None) -> str:
    return "unusable" if x is None else f"{x:+.3f}"


def verdict(pool: dict, seasons: dict[int, dict]) -> tuple[str, list[str]]:
    """The four pre-registered conditions. ``pool``: the 2023-24 paired change; ``seasons``: each of
    2021-2024. Returns ("pass" | "fail" | "inconclusive", one line per condition)."""
    lines = []
    c1 = pool["high"] is not None and pool["high"] < 0 and pool["mean"] <= GAIN
    lines.append(f"1. pooled 2023-24: change {_signed(pool['mean'])} (need {GAIN:+.2f} or better), upper end "
                 f"{_signed(pool['high'])} (need below 0): {'met' if c1 else 'NOT met'}")
    c2 = all(seasons[s]["mean"] < 0 for s in TUNE)
    lines.append("2. each of 2023 and 2024 below 0: " + ", ".join(f"{s} {_signed(seasons[s]['mean'])}" for s in TUNE)
                 + f": {'met' if c2 else 'NOT met'}")
    c3 = all(seasons[s]["high"] is not None and seasons[s]["high"] < HARM for s in CONTEXT)
    lines.append(f"3. each of 2021 and 2022 with its upper end below {HARM:+.2f}: "
                 + ", ".join(f"{s} {_signed(seasons[s]['high'])}" for s in CONTEXT)
                 + f": {'met' if c3 else 'NOT met'}")
    unusable = [name for name, p in [("pooled 2023-24", pool)] + [(str(s), seasons[s]) for s in CONTEXT] if p["high"] is None]
    lines.append("4. every interval used is usable: " + ("met" if not unusable else f"NOT met ({', '.join(unusable)})"))
    if unusable:
        return "inconclusive", lines
    return ("pass" if c1 and c2 and c3 else "fail"), lines


def report(tune: tuple[str, str], context: tuple[str, str], described: list[str] = (), out: Callable = print) -> str:
    """Print the per-season table, the pooled numbers and the verdict; return the verdict."""
    for (base_id, arm_id), seasons in ((tune, TUNE), (context, CONTEXT)):
        problems = pair_problems(base_id, arm_id, seasons, primary=True)
        if problems:
            raise ValueError(f"{base_id} vs {arm_id} can't be compared: " + "; ".join(problems))
    tb, ta, cb, ca = by_id(tune[0]), by_id(tune[1]), by_id(context[0]), by_id(context[1])
    per_season = {}
    for s in CONTEXT:
        per_season[s] = compare(cb, ca, [g for g, r in cb.items() if r["season"] == s])
    for s in TUNE:
        per_season[s] = compare(tb, ta, [g for g, r in tb.items() if r["season"] == s])
    pool = compare(tb, ta, [g for g, r in tb.items() if r["season"] in TUNE])

    def row(label: str, c: dict) -> str:
        interval = "unusable" if c["high"] is None else f"{c['low']:+.3f} to {c['high']:+.3f}"
        w, l, p = c["base_ats"]
        w2, l2, p2 = c["arm_ats"]
        return (f"  {label:<20} n {c['n']:>5}  MAE {c['base_mae']:.3f} -> {c['arm_mae']:.3f}  change {c['mean']:+.3f}  95% {interval:<18}"
                f"  calibration {c['base_cal']:.3f} -> {c['arm_cal']:.3f}  ATS {w}-{l}-{p} -> {w2}-{l2}-{p2} ({c['bovada_closing']} Bovada closing)")

    out(f"Item 4, phase 1: {tune[1]} vs {tune[0]} (2023-24) and {context[1]} vs {context[0]} (2021-22). "
        "Change = arm minus today's model, mean absolute error; team-clustered 95% intervals.")
    for s in (*CONTEXT, *TUNE):
        out(row(str(s), per_season[s]))
    out(row("pooled 2023-24", pool))
    out("Described only (never deciding): by part of the season, each cohort pooled")
    for name, test in SPLITS.items():
        for label, (b, a) in (("2023-24", (tb, ta)), ("2021-22", (cb, ca))):
            out(row(f"{name} {label}", compare(b, a, [g for g, r in b.items() if test(r)])))
    for run_id in described:
        s = load_summary(run_id)
        seasons = tuple(sorted(int(x) for x in s["tune_seasons"]))
        base_id, b = (tune[0], tb) if seasons == TUNE else (context[0], cb)
        problems = pair_problems(base_id, run_id, seasons, primary=False)
        if problems:
            out(f"Described {run_id}: not comparable ({'; '.join(problems)})")
            continue
        a = by_id(run_id)
        flat = flatten(s["config"])
        out(f"Described {run_id} ({', '.join(f'{k}={v}' for k, v in sorted(flat.items()) if k.startswith(VARIED))}):")
        for season in seasons:
            out(row(str(season), compare(b, a, [g for g, r in b.items() if r["season"] == season])))
    result, lines = verdict(pool, per_season)
    out("Pre-registered conditions:")
    for line in lines:
        out("  " + line)
    out(f"VERDICT: {result.upper()}" + ("" if result == "pass" else " (the weight stays 0)"))
    return result
