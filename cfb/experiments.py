"""Experiment tracking: every backtest run gets an id, a row in experiments/log.csv, and a folder
experiments/runs/<id>/ with its per-game results (games.csv) and full summary (summary.json)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import math
import subprocess
from pathlib import Path
from typing import Any, Callable

from .backtest import COLUMNS
from .config import ROOT, flatten, parse_value
from .lines import source_summary
from .metrics import SPLIT_TITLES, SPLITS, flatten_metrics, group_label, num, pct, seasons_label

EXP_DIR = ROOT / "experiments"
LOG_PATH = EXP_DIR / "log.csv"
RUNS_DIR = EXP_DIR / "runs"

INT_FIELDS = {"game_id", "season", "week", "neutral", "conference_game", "actual_margin", "model_su", "line_su", "actual_total"}
FLOAT_FIELDS = {"model_margin", "srs_margin", "elo_margin", "line_margin", "model_error", "line_error", "edge", "model_total",
                "line_total", "total_error", "line_total_error", "total_edge"}


# ---- run ids, git --------------------------------------------------------------------------
def existing_run_ids() -> list[str]:
    ids = {p.name for p in RUNS_DIR.glob("r[0-9]*") if p.is_dir()}
    ids |= {row["run_id"] for row in read_log()}
    return sorted(ids, key=lambda r: int(r[1:]))


def next_run_id() -> str:
    ids = existing_run_ids()
    return f"r{(int(ids[-1][1:]) + 1) if ids else 1:03d}"


def git_commit() -> str:
    """Short hash of HEAD, plus '-dirty' if model code or config has uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "cfb", "config.yaml"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---- per-game files ------------------------------------------------------------------------
def write_rows(path: Path, rows: list[dict]) -> None:
    """Written to a temporary file and moved into place, so an interruption never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else row[k] for k in COLUMNS})
    os.replace(tmp, path)


def read_rows(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row: dict[str, Any] = {}
            for k, v in raw.items():
                if v == "" and (k in INT_FIELDS or k in FLOAT_FIELDS):
                    row[k] = None
                elif k in INT_FIELDS:
                    row[k] = int(v)
                elif k in FLOAT_FIELDS:
                    row[k] = float(v)
                else:
                    row[k] = v
            rows.append(row)
    return rows


def save_run(summary: dict, rows: list[dict]) -> Path:
    folder = RUNS_DIR / summary["run_id"]
    write_rows(folder / "games.csv", rows)
    tmp = folder / "summary.json.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, folder / "summary.json")
    return folder


def load_summary(run_id: str) -> dict:
    path = RUNS_DIR / run_id / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"no run {run_id!r} (looked for {path.relative_to(ROOT)})")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_rows(run_id: str) -> list[dict]:
    return read_rows(RUNS_DIR / run_id / "games.csv")


# ---- the log ---------------------------------------------------------------------------------
META = ["run_id", "timestamp", "git_commit", "note", "sweep", "tune_seasons", "holdout_seasons",
        "holdout_evaluated", "extra_seasons", "line_source", "total_line_source", "games", "seconds"]  # fmt: skip


def log_entry(summary: dict) -> dict:
    entry = {k: summary.get(k) for k in META}
    entry["tune_seasons"] = seasons_label(summary["tune_seasons"])
    entry["holdout_seasons"] = seasons_label(summary["holdout_seasons"]) if summary["holdout_seasons"] else ""
    entry["extra_seasons"] = seasons_label(summary.get("extra_seasons") or [])
    entry.update({f"cfg.{k}": v for k, v in flatten(summary["config"]).items()})
    entry.update(flatten_metrics(summary["metrics"]))
    return entry


def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    with open(LOG_PATH, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def append_log(entry: dict) -> None:
    """Rewrites the CSV with the union of all columns, so adding a config key later never
    breaks older rows."""
    _write_log(read_log() + [{k: "" if v is None else v for k, v in entry.items()}])


def replace_log_entry(entry: dict) -> None:
    """Replace the one logged row with this run id (item 4's holdout look is logged when it starts,
    then completed), so a look is always one row."""
    rows = read_log()
    found = [i for i, row in enumerate(rows) if row.get("run_id") == entry["run_id"]]
    if len(found) != 1:
        raise ValueError(f"expected one logged row for {entry['run_id']}, found {len(found)}")
    rows[found[0]] = {k: "" if v is None else v for k, v in entry.items()}
    _write_log(rows)


def _write_log(rows: list[dict]) -> None:
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                columns.append(k)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LOG_PATH.with_suffix(LOG_PATH.suffix + ".tmp")  # an interrupted rewrite never erases logged rows
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, LOG_PATH)


def implied_settings(flat: dict, extra_seasons) -> dict:
    """Settings a run's config doesn't record (they didn't exist yet), with the value the run
    effectively used, wherever that value changed its results:
      * preseason weights: the prior was off before they existed (r001-r031);
      * talent_lag 0 and require_pre_kickoff_snapshot false: until r049 the prior used SAME-season
        numbers from whatever file was cached, with no kickoff cutoff (r033-r048);
      * lines.extra_providers: extra data was graded against ``lines.providers`` (r053-r054);
      * model.blend.eff: no efficiency part before roadmap item 4 (r001-r060).
    A lag or cutoff counts only when the prior was on; a provider list only when the run graded extra
    data. Settings that changed nothing (snapshot capture, the 2027 freeze) are left out."""
    implied: dict = {"preseason.talent_weight": 0.0, "preseason.returning_weight": 0.0, "model.blend.eff": 0.0}
    talent = float(flat.get("preseason.talent_weight") or 0)
    returning = float(flat.get("preseason.returning_weight") or 0)
    if talent:
        implied["preseason.talent_lag"] = 0
    if (talent and flat.get("preseason.talent_lag", 0) == 0) or returning:
        implied["preseason.require_pre_kickoff_snapshot"] = False
    if extra_seasons and "lines.providers" in flat:
        implied["lines.extra_providers"] = flat["lines.providers"]
    return {k: v for k, v in implied.items() if k not in flat}


def _number(x):
    return 0.0 if x == 0 else x  # one spelling for zero: -0.0 and 0.0 are the same line


def _digest(key) -> str:
    return hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12]


def games_fingerprint(rows: list[dict]) -> str:
    """Which games a run graded, with the final margins it recorded. Equal fingerprints mean the same
    games and the same outcomes, the condition for comparing performance numbers between runs."""
    return _digest(sorted((r["game_id"], r["actual_margin"]) for r in rows))


def line_fingerprint(rows: list[dict]) -> str:
    """Which lines a run graded against: the line (margin, provider, kind) on each game, with the
    game's recorded final margin. Equal fingerprints mean the same lines on the same games with the
    same outcomes, the condition for calling a baseline unchanged and for comparing ATS numbers."""
    return _digest(sorted((r["game_id"], _number(r["line_margin"]), r["line_provider"], r["line_kind"], r["actual_margin"]) for r in rows))


def cohort(summary: dict, configured_tune: list[int]) -> str:
    """'tuning set' when a run graded the configured tuning seasons, else 'context'. Runs from item 3
    on record it; older runs are judged against the current config."""
    return summary.get("cohort") or ("tuning set" if sorted(summary["tune_seasons"]) == sorted(configured_tune) else "context")


def cohort_label(summary: dict, configured_tune: list[int]) -> str:
    seasons = seasons_label(summary["tune_seasons"])
    if cohort(summary, configured_tune) == "tuning set":
        return f"configured tuning set ({seasons})"
    return f"context: {seasons}, not the configured tuning set ({seasons_label(configured_tune)})"


def holdout_looks() -> int:
    return sum(1 for row in read_log() if str(row.get("holdout_evaluated")).lower() == "true")


# ---- sweeps ----------------------------------------------------------------------------------
MAX_SWEEP_VALUES = 200


def parse_sweep(spec: str) -> tuple[str, list]:
    """'elo.k=15,20,25' or 'elo.k=15:30:5' (inclusive range). Ranges need finite bounds, a positive
    step and at most MAX_SWEEP_VALUES values, so a typo can't loop forever."""
    if "=" not in spec:
        raise ValueError(f"--sweep expects key=v1,v2,... or key=start:stop:step, got {spec!r}")
    key, values = spec.split("=", 1)
    if ":" in values:
        start, stop, step = (float(x) for x in values.split(":"))
        if not all(math.isfinite(v) for v in (start, stop, step)):
            raise ValueError("sweep range bounds and step must be finite numbers")
        if step <= 0:
            raise ValueError("sweep step must be positive")
        count = math.floor((stop - start) / step + 1e-9) + 1
        if count < 1:
            raise ValueError(f"sweep range {values!r} is empty")
        if count > MAX_SWEEP_VALUES:
            raise ValueError(f"sweep range {values!r} gives {count} values; the most is {MAX_SWEEP_VALUES}")
        out = [round(start + i * step, 10) for i in range(count)]
        if all(float(v).is_integer() for v in out) and all(float(s).is_integer() for s in (start, step)):
            out = [int(v) for v in out]
        return key.strip(), out
    items = [v for v in values.split(",") if v.strip()]
    if len(items) > MAX_SWEEP_VALUES:
        raise ValueError(f"--sweep lists {len(items)} values; the most is {MAX_SWEEP_VALUES}")
    return key.strip(), [parse_value(v) for v in items]


# ---- compare ---------------------------------------------------------------------------------
# A clustered variance below this share of the summed squared changes is zero up to floating-point
# rounding (e.g. a reversed rematch whose residuals cancel exactly leaves ~1e-34, not 0). Real
# comparisons sit around 0.1-1 of it, so the cut-off can't hide a real estimate. The report page
# (cfb/templates/backtest.html, pairedChange) uses the same value.
NUMERICAL_ZERO = 1e-9


def paired_change(ra: dict, rb: dict, ids: list) -> dict:
    """Mean change in absolute error (run B minus run A) over shared games, with two standard errors:
      * ``se``: as if every game were independent;
      * ``se_team``: team-clustered. Games that share a team may be correlated, so each game counts
        toward both of its teams; the games between the same two teams are subtracted once so they
        aren't counted twice. The 95% interval (``low``, ``high``) uses this one. When the clustered
        variance estimate is zero, negative, or within rounding error of zero (``NUMERICAL_ZERO``) it
        is unusable: ``se_team``, ``low`` and ``high`` are None and any verdict must be
        "inconclusive" (never the independent SE in disguise).
    """
    n = len(ids)
    d = {g: abs(rb[g]["model_error"]) - abs(ra[g]["model_error"]) for g in ids}
    mean = sum(d.values()) / n
    resid = {g: d[g] - mean for g in ids}
    se = (sum(v * v for v in resid.values()) / (n - 1) / n) ** 0.5 if n > 1 else 0.0
    team: dict[str, float] = {}
    pair: dict[frozenset, float] = {}
    for g in ids:
        home, away = ra[g]["home"], ra[g]["away"]
        team[home] = team.get(home, 0.0) + resid[g]
        team[away] = team.get(away, 0.0) + resid[g]
        key = frozenset((home, away))
        pair[key] = pair.get(key, 0.0) + resid[g]
    numerator = sum(s * s for s in team.values()) - sum(s * s for s in pair.values())
    if numerator <= NUMERICAL_ZERO * sum(v * v for v in d.values()):
        return {"n": n, "mean": mean, "se": se, "se_team": None, "low": None, "high": None}
    se_team = numerator**0.5 / n
    return {"n": n, "mean": mean, "se": se, "se_team": se_team, "low": mean - 1.96 * se_team, "high": mean + 1.96 * se_team}


COMPARE_METRICS = [
    ("model_mae", "model MAE", "num", -1),  # -1: lower is better
    ("su_pct", "SU%", "pct", 1),
    ("ats_pct", "ATS%", "pct", 1),
]


def compare_runs(a: str, b: str, cfg: dict, top: int = 15, out: Callable[[str], None] = print) -> None:
    sa, sb = load_summary(a), load_summary(b)
    out(f"Compare {a} -> {b}   (margins are home minus away)")
    for s in (sa, sb):
        out(f"  {s['run_id']}: {s['note'] or '(no note)'!r}  commit {s['git_commit']}  {s['timestamp']}")

    ca, cb = flatten(sa["config"]), flatten(sb["config"])
    ia, ib = implied_settings(ca, sa.get("extra_seasons")), implied_settings(cb, sb.get("extra_seasons"))
    ea, eb = {**ia, **ca}, {**ib, **cb}  # what each run effectively used

    def shown(eff: dict, implied: dict, key: str) -> str:
        if key not in eff:
            return "(absent)"
        return f"{eff[key]} (implied)" if key in implied else str(eff[key])

    diffs = [(k, shown(ea, ia, k), shown(eb, ib, k)) for k in sorted(set(ea) | set(eb)) if ea.get(k) != eb.get(k)]
    out("\nConfig differences:" if diffs else "\nConfig differences: none")
    for k, va, vb in diffs:
        out(f"  {k:32} {va:>10}  ->  {vb}")
    if ia or ib:
        out("  (implied = not recorded by that run because the setting didn't exist yet; the value it effectively used)")

    ra = {r["game_id"]: r for r in load_rows(a)}
    rb = {r["game_id"]: r for r in load_rows(b)}

    def split_rows(rows: dict, split: str) -> list[dict]:
        return [r for r in rows.values() if r["split"] == split]

    edges = [int(e) for e in cfg["report"]["edge_thresholds"]]
    metric_defs = COMPARE_METRICS + [(f"ats{e}_pct", f"ATS {e}+", "pct", 1) for e in edges]
    configured = cfg["backtest"]["tune_seasons"]
    for split in SPLITS:
        if split not in sa["metrics"] or split not in sb["metrics"]:
            continue
        if split == "holdout":
            out("\n(Both runs evaluated the holdout. Comparing holdout numbers is itself a look at it.)")
        ma, mb = sa["metrics"][split], sb["metrics"][split]
        if split == "extra":
            out("\n(Extra data, pre-2021: a robustness check only. It never decides anything.)")
        xa, xb = split_rows(ra, split), split_rows(rb, split)
        if games_fingerprint(xa) != games_fingerprint(xb):  # like with like only: same games, same final margins
            out(f"\n{SPLIT_TITLES[split]}: the two runs graded different games (or recorded different final margins), "
                "so no changes are shown. Each run's own numbers:")
            for run, s, m in ((a, sa, ma["all"]), (b, sb, mb["all"])):
                label = cohort_label(s, configured) if split == "tune" else seasons_label(s.get(split + "_seasons") or [])
                out(f"  {run:6} {label}: {m['n']} games, MAE {num(m['model_mae'])}, SU {pct(m['su_pct'])}, "
                    f"ATS {m['ats']} ({pct(m['ats_pct'])}); line MAE {num(m['line_mae'])} on {m['n_lined']} games")
            continue
        same_lines = line_fingerprint(xa) == line_fingerprint(xb)
        out(f"\nMetric changes, {SPLIT_TITLES[split]} {seasons_label(sa.get(split + '_seasons') or [])}  ({a} -> {b}; '+' = better)")
        if not same_lines:
            out("(The runs graded against different lines: ATS columns show each run's own figure, with no change.)")
        head = f"{'':18}{'games':>6}" + "".join(f" {label:>21}" for _, label, _, _ in metric_defs)
        out(head)
        for group in ma:
            if group not in mb or not ma[group]["n"]:
                continue
            cells = []
            for key, _, kind, sign in metric_defs:
                va, vb = ma[group].get(key), mb[group].get(key)
                fmt = pct if kind == "pct" else num
                if va is None or vb is None:
                    cells.append(f"{'-':>21}")
                    continue
                if key.startswith("ats") and not same_lines:
                    cells.append(f"{fmt(va):>7} | {fmt(vb):>7}    ")
                    continue
                delta = (vb - va) * (100 if kind == "pct" else 1)
                better = "+" if delta * sign > 1e-12 else ("-" if delta * sign < -1e-12 else " ")
                cells.append(f"{fmt(va):>7}->{fmt(vb):>7} {better}{abs(delta):.2f}" if kind == "num" else f"{fmt(va):>7}->{fmt(vb):>7} {better}{abs(delta):.1f}")
            out(f"{group_label(group, cfg):18}{ma[group]['n']:>6}" + "".join(f" {c:>21}" for c in cells))
        if same_lines:  # "unchanged" only for the same lines on the same games with the same outcomes
            line = ma["all"]
            out(f"{'line (baseline)':18}{line['n_lined']:>6}  MAE {num(line['line_mae'])}, SU {pct(line['line_su_pct'])} (same lines on the same games, unchanged)")
        else:
            out("line (baseline): the two runs graded against different lines, so each has its own baseline:")
            for run, m, rows in ((a, ma, xa), (b, mb, xb)):
                line = m["all"]
                out(f"{'  ' + run:18}{line['n_lined']:>6}  MAE {num(line['line_mae'])}, SU {pct(line['line_su_pct'])}  ({source_summary(rows)})")

    common = [gid for gid in ra if gid in rb]
    if not common:
        out("\nThe two runs share no games.")
        return
    differing = [g for g in common if ra[g]["actual_margin"] != rb[g]["actual_margin"]]
    if differing:
        out(f"\n({len(differing)} shared games are left out of everything below: the runs recorded different final margins for them.)")
    common = [g for g in common if g not in set(differing)]

    def same_line(gid):
        x, y = ra[gid], rb[gid]
        return (_number(x["line_margin"]), x["line_provider"], x["line_kind"]) == (_number(y["line_margin"]), y["line_provider"], y["line_kind"])

    for split in SPLITS:  # is the MAE change bigger than game-to-game noise?
        ids = [g for g in common if ra[g]["split"] == split]
        if len(ids) < 2:
            continue
        p = paired_change(ra, rb, ids)
        if p["se_team"] is None:
            out(
                f"\nPaired MAE change, {split} games ({p['n']}): {p['mean']:+.3f}; team-clustered SE not available "
                f"(its variance estimate is zero or too close to zero to trust: a conservative cutoff below "
                f"{NUMERICAL_ZERO:g} of the summed squared changes); "
                f"{p['se']:.3f} if games were independent -> inconclusive"
            )
            continue
        verdict = (
            "likely a real improvement" if p["high"] < 0 else "likely a real regression" if p["low"] > 0 else "within noise"
        )
        out(
            f"\nPaired MAE change, {split} games ({p['n']}): {p['mean']:+.3f}, 95% interval [{p['low']:+.3f}, {p['high']:+.3f}]"
            f" (team-clustered SE {p['se_team']:.3f}; {p['se']:.3f} if games were independent) -> {verdict}"
        )

    def moved(gid):
        return abs(rb[gid]["model_margin"] - ra[gid]["model_margin"])

    def show(title, ids):
        ids = sorted(ids, key=moved, reverse=True)
        out(f"\n{title}: {len(ids)} game{'s' if len(ids) != 1 else ''}" + (f" (top {top} by how far the prediction moved)" if len(ids) > top else ""))
        for gid in ids[:top]:
            x, y = ra[gid], rb[gid]
            wk = "post" if x["season_type"] == "postseason" else f"wk{x['week']:>2}"
            line = "-" if x["line_margin"] is None else f"{x['line_margin']:+.1f}"
            out(
                f"  {x['season']} {wk}  {x['away'] + ' @ ' + x['home']:42.42} {a} {x['model_margin']:+6.1f} -> {b} {y['model_margin']:+6.1f}"
                f"  (moved {moved(gid):4.1f})  actual {x['actual_margin']:+4d}  line {line}"
            )

    for split in SPLITS:  # never mix extra data (or the holdout) into the tuning flip totals
        ids = [g for g in common if ra[g]["split"] == split]
        if not ids:
            continue
        f = pick_flips(ra, rb, ids)
        ats_ids = {g for g in ids if same_line(g)}  # ATS flips only where both runs used the same line
        f["ats_rw"] = [g for g in f["ats_rw"] if g in ats_ids]
        f["ats_wr"] = [g for g in f["ats_wr"] if g in ats_ids]
        out(f"\n=== Flipped picks: {SPLIT_TITLES[split]} ({len(ids)} shared games, {len(ats_ids)} with the same line) ===")
        show("Straight-up: right -> wrong", f["su_rw"])
        show("Straight-up: wrong -> right", f["su_wr"])
        show("Against the spread: right -> wrong", f["ats_rw"])
        show("Against the spread: wrong -> right", f["ats_wr"])
        out(f"\nNet change ({split}): straight-up {len(f['su_wr']) - len(f['su_rw']):+d}, "
            f"against the spread {len(f['ats_wr']) - len(f['ats_rw']):+d} (over {len(ids)} shared games)")


def pick_flips(ra: dict, rb: dict, ids: list) -> dict[str, list]:
    """Games whose straight-up or against-the-spread result changed between runs A and B."""
    return {
        "su_rw": [g for g in ids if ra[g]["model_su"] == 1 and rb[g]["model_su"] == 0],
        "su_wr": [g for g in ids if ra[g]["model_su"] == 0 and rb[g]["model_su"] == 1],
        "ats_rw": [g for g in ids if ra[g]["ats_result"] == "W" and rb[g]["ats_result"] == "L"],
        "ats_wr": [g for g in ids if ra[g]["ats_result"] == "L" and rb[g]["ats_result"] == "W"],
    }
