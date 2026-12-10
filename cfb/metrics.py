"""Metrics for a set of graded games, the breakdowns, and the plain-text tables."""

from __future__ import annotations

from statistics import fmean
from typing import Iterable

SPLITS = ("tune", "holdout", "extra")
# "extra" = pre-2021 seasons (backtest.extra_seasons, --extra): a robustness check that never feeds a decision.
SPLIT_TITLES = {"tune": "TUNE", "holdout": "HOLDOUT", "extra": "EXTRA DATA (pre-2021; robustness only, never used for decisions)"}


def _mean(values: Iterable) -> float | None:
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def ats_counts(rows: Iterable[dict], key: str = "ats_result") -> tuple[int, int, int]:
    results = [r.get(key) for r in rows]
    return results.count("W"), results.count("L"), results.count("P")


def summarize(rows: list[dict], edges: Iterable[int], totals: bool = True) -> dict:
    lined = [r for r in rows if r["line_margin"] is not None]
    graded = [r for r in lined if r["ats_result"]]
    w, l, p = ats_counts(graded)
    out = {
        "n": len(rows),
        "model_mae": _mean(abs(r["model_error"]) for r in rows),
        "su_pct": _mean(r["model_su"] for r in rows),
        "bias": _mean(r["model_error"] for r in rows),  # > 0: model over-rates the home side
        "n_lined": len(lined),
        "model_mae_lined": _mean(abs(r["model_error"]) for r in lined),
        "line_mae": _mean(abs(r["line_error"]) for r in lined),
        "model_su_lined": _mean(r["model_su"] for r in lined),
        "line_su_pct": _mean(r["line_su"] for r in lined),
        "ats": f"{w}-{l}-{p}",
        "ats_pct": w / (w + l) if w + l else None,
    }
    a, b = out["model_mae_lined"], out["line_mae"]
    out["mae_vs_line"] = a - b if a is not None and b is not None else None  # < 0: model beat the line
    for e in edges:
        w, l, p = ats_counts(r for r in graded if abs(r["edge"]) >= e)
        out[f"ats{e}"] = f"{w}-{l}-{p}"
        out[f"ats{e}_pct"] = w / (w + l) if w + l else None
    if totals:
        out.update(summarize_totals(rows, edges))
    return out


def summarize_totals(rows: list[dict], edges: Iterable[int]) -> dict:
    """Totals (roadmap item 3), graded like spreads: the model's MAE on the games that have a betting
    total, against that total's own MAE on the same games, and the over/under record overall and
    when the model disagrees with the total by at least each edge. Empty for runs without totals."""
    with_total = [r for r in rows if r.get("model_total") is not None]
    if not with_total:
        return {}
    lined = [r for r in with_total if r.get("line_total") is not None]
    graded = [r for r in lined if r.get("ou_result")]
    w, l, p = ats_counts(graded, "ou_result")
    out = {
        "total_n": len(with_total),
        "total_mae": _mean(abs(r["total_error"]) for r in with_total),
        "total_bias": _mean(r["total_error"] for r in with_total),  # > 0: the model predicts too many points
        "n_total_lined": len(lined),
        "total_mae_lined": _mean(abs(r["total_error"]) for r in lined),
        "total_bias_lined": _mean(r["total_error"] for r in lined),
        "line_total_mae": _mean(abs(r["line_total_error"]) for r in lined),
        "line_total_bias": _mean(r["line_total_error"] for r in lined),
        "ou": f"{w}-{l}-{p}",
        "ou_pct": w / (w + l) if w + l else None,
    }
    a, b = out["total_mae_lined"], out["line_total_mae"]
    out["total_mae_vs_line"] = a - b if a is not None and b is not None else None  # < 0: model beat the total
    for e in edges:
        w, l, p = ats_counts((r for r in graded if abs(r["total_edge"]) >= e), "ou_result")
        out[f"ou{e}"] = f"{w}-{l}-{p}"
        out[f"ou{e}_pct"] = w / (w + l) if w + l else None
    return out


def line_bucket_keys(buckets: list[int]) -> list[tuple[str, float, float]]:
    """[3, 7, 14] -> [('line_0_3', -1, 3), ('line_3_7', 3, 7), ('line_7_14', 7, 14), ('line_14p', 14, inf)]"""
    bounds = sorted(int(b) for b in buckets)
    out, lo = [], -1.0
    for hi in bounds:
        out.append((f"line_{max(lo, 0):g}_{hi}", lo, float(hi)))
        lo = float(hi)
    out.append((f"line_{bounds[-1]}p", lo, float("inf")))
    return out


def groups(rows: list[dict], cfg: dict) -> dict[str, list[dict]]:
    rep = cfg["report"]
    early = int(rep["early_max_week"])
    out = {"all": rows}
    for season in sorted({r["season"] for r in rows}):
        out[f"s{season}"] = [r for r in rows if r["season"] == season]
    out["early"] = [r for r in rows if r["season_type"] == "regular" and r["week"] <= early]
    out["late"] = [r for r in rows if r["season_type"] == "regular" and r["week"] > early]
    out["post"] = [r for r in rows if r["season_type"] == "postseason"]
    out["conf"] = [r for r in rows if r["conference_game"]]
    out["nonconf"] = [r for r in rows if not r["conference_game"]]
    for key, lo, hi in line_bucket_keys(rep["line_buckets"]):
        out[key] = [r for r in rows if r["line_margin"] is not None and lo < abs(r["line_margin"]) <= hi]
    return out


def group_label(key: str, cfg: dict) -> str:
    early = int(cfg["report"]["early_max_week"])
    fixed = {
        "all": "All games",
        "early": f"Weeks 1-{early}",
        "late": f"Weeks {early + 1}+",
        "post": "Postseason",
        "conf": "Conference",
        "nonconf": "Non-conference",
    }
    if key in fixed:
        return fixed[key]
    if key.startswith("s") and key[1:].isdigit():
        return f"Season {key[1:]}"
    if key.startswith("line_"):
        parts = key[5:].split("_")
        if parts[-1].endswith("p"):
            return f"Line > {parts[-1][:-1]}"
        lo, hi = parts
        return f"Line <= {hi}" if lo == "0" else f"Line {float(lo) + 0.5:g}-{hi}"
    return key


def compute(rows: list[dict], cfg: dict, spreads_only: bool = False) -> dict:
    edges = [int(e) for e in cfg["report"]["edge_thresholds"]]
    out = {}
    for split in SPLITS:
        sub = [r for r in rows if r["split"] == split]
        if sub:  # pre-2021 extra data and item 4's spread-only holdout look: no totals grades
            out[split] = {key: summarize(rs, edges, totals=split != "extra" and not spreads_only) for key, rs in groups(sub, cfg).items()}
    return out


def flatten_metrics(metrics: dict) -> dict:
    return {
        f"{split}.{group}.{name}": value
        for split, by_group in metrics.items()
        for group, values in by_group.items()
        for name, value in values.items()
    }


# ---- text formatting -----------------------------------------------------------------------
def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def num(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None:
        return "-"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def seasons_label(seasons: Iterable[int]) -> str:
    s = sorted(int(x) for x in seasons)
    if not s:
        return ""
    return f"{s[0]}" if len(s) == 1 else f"{s[0]}-{s[-1]}"


def overview_table(metrics: dict, cfg: dict, seasons: dict[str, list[int]]) -> str:
    """Model vs. the line's own baseline row, per split."""
    edges = [int(e) for e in cfg["report"]["edge_thresholds"]]
    head = f"{'':18}{'games':>6} {'MAE':>7} {'SU%':>7} {'ATS W-L-P':>12} {'ATS%':>7}" + "".join(
        f" {'edge>=' + str(e):>9}" for e in edges
    )
    lines = []
    for split in SPLITS:
        if split not in metrics:
            continue
        m = metrics[split]["all"]
        lines.append(f"{SPLIT_TITLES[split]} {seasons_label(seasons.get(split) or [])}")
        lines.append(head)
        lines.append(
            f"{'model':18}{m['n']:>6} {num(m['model_mae']):>7} {pct(m['su_pct']):>7} {m['ats']:>12} {pct(m['ats_pct']):>7}"
            + "".join(f" {pct(m[f'ats{e}_pct']):>9}" for e in edges)
        )
        lines.append(
            f"{'line (baseline)':18}{m['n_lined']:>6} {num(m['line_mae']):>7} {pct(m['line_su_pct']):>7} {'-':>12} {'-':>7}"
            + "".join(f" {'-':>9}" for _ in edges)
        )
        if m["n_lined"] != m["n"]:
            lines.append(f"{'model, lined only':18}{m['n_lined']:>6} {num(m['model_mae_lined']):>7} {pct(m['model_su_lined']):>7}")
        w, l, _ = (int(x) for x in m["ats"].split("-"))
        if w + l:
            se = 100 * (0.25 / (w + l)) ** 0.5
            lines.append(f"  (ATS% noise: +/-{se:.1f} pts (1 SE) over {w + l} decided picks; the edge>= columns have fewer picks and more noise)")
        lines.append("")
    return "\n".join(lines).rstrip()


def totals_table(metrics: dict, cfg: dict, split: str) -> str:
    """Totals against the betting total for one split: every season first, then the pooled result
    (naming its years), then weeks, postseason, conference and spread size. Each over/under band
    shows its rate and its W-L-P record. Empty when the split has no totals grades."""
    by_group = metrics.get(split) or {}
    if not by_group.get("all", {}).get("n_total_lined"):
        return ""
    edges = [int(e) for e in cfg["report"]["edge_thresholds"]]
    seasons = sorted(k for k in by_group if k.startswith("s") and k[1:].isdigit())
    rest = [k for k in ("early", "late", "post", "conf", "nonconf") if k in by_group]
    rest += [k for k, _, _ in line_bucket_keys(cfg["report"]["line_buckets"]) if k in by_group]
    head = (
        f"{split.upper() + ' totals':20}{'games':>6} {'model MAE':>9} {'line MAE':>9} {'diff':>6} {'model bias':>10} "
        f"{'line bias':>9} {'O/U W-L-P':>12} {'O/U%':>6}" + "".join(f" {'O/U ' + str(e) + '+':>18}" for e in edges)
    )
    out = [head]
    for key in seasons + ["all"] + rest:
        m = by_group[key]
        if not m.get("n_total_lined"):
            continue
        if key == "all":
            label = f"Pooled {seasons_label(int(k[1:]) for k in seasons)}"
        elif key.startswith("line_"):
            label = group_label(key, cfg).replace("Line", "Spread", 1)  # strata by the spread's size
        else:
            label = group_label(key, cfg)
        out.append(
            f"{label:20}{m['n_total_lined']:>6} {num(m['total_mae_lined']):>9} {num(m['line_total_mae']):>9} "
            f"{num(m['total_mae_vs_line'], signed=True):>6} {num(m['total_bias_lined'], signed=True):>10} "
            f"{num(m['line_total_bias'], signed=True):>9} {m['ou']:>12} {pct(m['ou_pct']):>6}"
            + "".join(f" {pct(m[f'ou{e}_pct']) + ' ' + m[f'ou{e}']:>18}" for e in edges)
        )
    return "\n".join(out)


def breakdown_table(metrics: dict, cfg: dict, split: str) -> str:
    edges = [int(e) for e in cfg["report"]["edge_thresholds"]]
    head = (
        f"{split.upper() + ' breakdown':18}{'games':>6} {'model MAE':>9} {'line MAE':>9} {'diff':>6} "
        f"{'model SU':>9} {'line SU':>8} {'ATS W-L-P':>12} {'ATS%':>6}" + "".join(f" {'>=' + str(e):>6}" for e in edges)
    )
    out = [head]
    for key, m in metrics[split].items():
        if not m["n"]:
            continue
        out.append(
            f"{group_label(key, cfg):18}{m['n']:>6} {num(m['model_mae_lined'] if m['n_lined'] else m['model_mae']):>9} "
            f"{num(m['line_mae']):>9} {num(m['mae_vs_line'], signed=True):>6} {pct(m['model_su_lined'] if m['n_lined'] else m['su_pct']):>9} "
            f"{pct(m['line_su_pct']):>8} {m['ats']:>12} {pct(m['ats_pct']):>6}"
            + "".join(f" {pct(m[f'ats{e}_pct']):>6}" for e in edges)
        )
    return "\n".join(out)
