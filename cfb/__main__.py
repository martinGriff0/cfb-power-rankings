"""Command line entry point:  python -m cfb <command> [options]

Commands
  update     fetch new results, rate every team, write output/ and docs/index.html (what CI runs)
  fetch      fetch and cache raw data (games, optionally betting lines) for seasons
  backtest   walk-forward backtest vs. results and the betting line; logs an experiment run
  compare    compare two experiment runs (config diffs, metric changes, flipped games)
  runs       list logged experiment runs
  report     regenerate docs/backtest.html from the experiment log
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time

from .api import ApiError, CFBDClient, load_api_key, log_calls
from .backtest import evaluation_rows
from .cache import Fetcher, RawCache
from .config import ROOT, ConfigError, load_config, parse_overrides, set_dotted, validate
from .data import load_games, season_summary
from .efficiency import AMENDED_CAP, ATTEMPT_CAP, attempts_logged, check_gaps, fetch_advanced, load_efficiency
from .engine import Engine
from .experiments import (
    LOG_PATH,
    append_log,
    compare_runs,
    git_commit,
    holdout_looks,
    log_entry,
    next_run_id,
    parse_sweep,
    read_log,
    save_run,
)
from .lines import load_lines, load_totals, source_summary
from .metrics import SPLIT_TITLES, SPLITS, breakdown_table, compute, num, overview_table, pct, seasons_label, totals_table
from .preseason import load_roster_signals, roster_fetch_plan, same_season_capture_warning, weights_active
from .rankings import build_rankings, display_week, last_regular_week, write_json_if_changed
from .site import render_rankings_page
from .timeutil import current_season, iso, parse_time, utcnow

OUTPUT_DIR = ROOT / "output"


def make_cache(cfg: dict) -> RawCache:
    return RawCache(ROOT / cfg["data"]["raw_dir"])


def make_client(cfg: dict) -> CFBDClient:
    return CFBDClient(load_api_key(), max_calls=int(cfg["data"]["max_calls_per_run"]))


def ensure_roster(fetcher: Fetcher, cfgs: list[dict], last_season: int) -> None:
    """Fetch talent/returning production (once per season) for every season any of these configs
    uses, e.g. all arms of a sweep, including the previous season when talent is lagged."""
    for need in roster_fetch_plan(cfgs, last_season):
        if need.lagged:  # next season's talent: coverage retries, and the opener deadline under the freeze
            fetcher.ensure_season_file(need.kind, need.season, value_field="talent", min_coverage=need.min_coverage, deadline=need.deadline)
        else:  # a same-season file for a replay without the kickoff cutoff
            fetcher.ensure_season_file(need.kind, need.season)


def extra_config(cfg: dict, extra: list[int], warmup_from: int) -> dict:
    """The same model, replayed from ``warmup_from`` so the pre-2021 extra seasons can be graded.
    Preseason priors apply from the first extra season, exactly as they do from 2021 on."""
    xcfg = copy.deepcopy(cfg)
    xcfg["seasons"]["first"] = warmup_from
    xcfg["preseason"]["first_season"] = min(extra)
    return xcfg


def capture_preseason_snapshots(fetcher: Fetcher, cache: RawCache, cfg: dict, season: int) -> list[str]:
    """Before the season's first kickoff, save its talent / returning-production numbers as dated
    snapshots (data/raw/snapshots/), so same-season inputs can be tested honestly later (roadmap
    item 1). They are research data only: next season's lagged talent is its own regular-file copy."""
    pre = cfg["preseason"]
    if not pre.get("capture_snapshots", True):
        return []
    records = cache.records("games", season)
    starts = [parse_time(r["startDate"]) for r in records if r.get("startDate")]
    kickoff = min(starts) if starts else None
    fbs = {r[f"{side}Team"] for r in records for side in ("home", "away") if r.get(f"{side}Classification") == "fbs"}
    notes = []
    for kind in ("talent", "returning"):
        field = "talent" if kind == "talent" else pre.get("returning_metric", "usage")
        note = fetcher.capture_snapshot(kind, season, fbs, kickoff, float(pre.get("snapshot_min_coverage", 0.9)), field)
        if note:
            notes.append(note)
    return notes


def roster_for(cache: RawCache, seasons: range, cfg: dict) -> tuple[dict | None, list[str]]:
    """Roster signals and coverage notes for a config, or (None, []) when both weights are 0."""
    if not weights_active(cfg):
        return None, []
    return load_roster_signals(cache, seasons, cfg)


def refresh_lines(fetcher: Fetcher, season: int) -> str | None:
    """Bring the ranked season's betting lines up to date, cached for later backtests. The ratings
    use game results only, so a lines failure (network, HTTP error, call cap, garbled response) is
    a warning, never a reason to skip the rankings. Returns the warning, or None."""
    try:
        fetcher.ensure("lines", season)
    except ApiError as exc:
        return f"could not refresh {season} betting lines: {exc}"
    return None


def finish_api(client: CFBDClient, command: str) -> None:
    """Every command reports its API calls; ones that made calls also append to data/api_calls.csv."""
    print(client.summary())
    if client.calls:
        log_calls(client, command)


# ---- update ----------------------------------------------------------------------------------
def eff_weight(cfg: dict) -> float:
    return float(cfg["model"]["blend"].get("eff", 0) or 0)


def cmd_update(args, cfg) -> int:
    if eff_weight(cfg) > 0:  # checked before any API call
        raise ConfigError(
            "model.blend.eff > 0: the efficiency rating (roadmap item 4) isn't switched on for the published "
            "rankings. Switching it on is its own step (live data rules, re-rating, page labels); keep it at 0 here."
        )
    now = utcnow()
    season = args.season or current_season(now)
    first = int(cfg["seasons"]["first"])
    if season < first:
        raise ConfigError(f"season {season} is before seasons.first ({first})")
    cache, client = make_cache(cfg), make_client(cfg)
    fetcher = Fetcher(cache, client, cfg["data"], now=now, verbose=False)
    print(f"Updating {season} (history from {first}):")
    warning = same_season_capture_warning(cfg)
    if warning:
        print(f"  warning: {warning}")
    try:
        for year in range(first, season + 1):
            fetcher.ensure("games", year)
        if weights_active(cfg):
            ensure_roster(fetcher, [cfg], season)
        for note in capture_preseason_snapshots(fetcher, cache, cfg, season):
            print(f"  {note}")
        lines_warning = refresh_lines(fetcher, season)
        if lines_warning:
            print(f"  warning: {lines_warning}", file=sys.stderr)
    finally:
        finish_api(client, f"update {season}")

    games = load_games(cache, range(first, season + 1))
    season_games = games.get(season, [])
    if not season_games:
        print(f"No {season} schedule is available yet, so there is nothing to rank. Nothing written.")
        return 0
    roster, notes = roster_for(cache, range(first, season + 1), cfg)
    for note in notes:
        print(f"  roster {note}")
    _, timeline = Engine(cfg, roster).run(games, record_season=season)
    last_regular = last_regular_week(season_games)
    played_weeks = sorted({display_week(g, last_regular) for g in season_games if g.played})
    latest = played_weeks[-1] if played_weeks else 0
    if args.week is not None and args.week not in played_weeks + [0]:
        raise ConfigError(f"no completed games in week {args.week} of {season} (weeks with results: {played_weeks})")
    weeks = (played_weeks or [0]) if args.backfill else [args.week if args.week is not None else latest]

    stamp = iso(now)
    pre = cfg["preseason"]
    model_info = (
        {
            "preseason": {
                "talent_weight": float(pre["talent_weight"]),
                "talent_lag": int(pre["talent_lag"]),
                "returning_weight": float(pre["returning_weight"]),
                "talent_exclude": list(pre.get("talent_exclude") or []),
            }
        }
        if weights_active(cfg)
        else {}
    )
    written = []
    for week in weeks:
        data = build_rankings(season, week, timeline, season_games, stamp, model_info)
        if write_json_if_changed(OUTPUT_DIR / f"rankings_{season}_week{week}.json", data):
            written.append(f"rankings_{season}_week{week}.json")
    newest = build_rankings(season, max(weeks), timeline, season_games, stamp, model_info)
    if write_json_if_changed(OUTPUT_DIR / "latest.json", newest):
        written.append("latest.json")
    with open(OUTPUT_DIR / "latest.json", encoding="utf-8") as fh:  # keeps the old timestamp if unchanged
        page_changed = render_rankings_page(json.load(fh))

    print(f"\n{season} {newest['week_label']} rankings ({newest['games_played']} games through {newest['games_through']}):")
    print(f"{'#':>3}  {'team':24} {'record':>7} {'rating':>7} {'off':>6} {'def':>6} {'change':>7} {'SOS':>6} {'SOS#':>5}")
    for row in newest["teams"][:25]:
        chg = "-" if not row["rank_change"] else f"{row['rank_change']:+d}"
        sos = "-" if row["sos"] is None else f"{row['sos']:+.1f}"
        print(f"{row['rank']:>3}  {row['team']:24} {row['record']:>7} {row['rating']:>+7.1f} {row['offense']:>+6.1f} {row['defense']:>+6.1f}"
              f" {chg:>7} {sos:>6} {row['sos_rank'] or '-':>5}")
    print(f"\nWrote: {', '.join(written) if written else 'nothing (no changes)'}"
          f"{'; docs/index.html' if page_changed else ''}")
    return 0


# ---- item 4 verdict ----------------------------------------------------------------------------
def cmd_item4(args, cfg) -> int:
    from .item4 import report

    try:
        report(tuple(args.tune), tuple(args.context), args.described)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return 0


def cmd_item4_holdout(args, cfg) -> int:
    from .item4 import holdout_look

    try:
        holdout_look(args.dry_run, roster_for=roster_for, render=render_report)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return 0


def cmd_item4_replication(args, cfg) -> int:
    from .replication import no_overrides, replication

    no_overrides(args)
    try:
        replication(args.dry_run, roster_for=roster_for, render=render_report, resume=args.resume)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return 0


# ---- fetch -----------------------------------------------------------------------------------
def cmd_fetch(args, cfg) -> int:
    if args.replication:  # item 4's 2026 request: from the cache only, nothing else fetched in the same command
        from .efficiency import REPLICATION_SEASON
        from .replication import fetch_replication, no_overrides

        if not args.advanced or args.season != [REPLICATION_SEASON] or args.lines or args.roster or args.gap_check or args.holdout_look:
            raise ConfigError(f"--replication is exactly: fetch --season {REPLICATION_SEASON} --advanced --replication "
                              "--confirmed MANIFEST (or --dry-run), with nothing else")
        no_overrides(args)
        cfg = load_config()  # the pinned config, the same one every check, the reservation and the client use
        cache, client = make_cache(cfg), make_client(cfg)
        try:
            print(fetch_replication(client, cache, args.confirmed, dry_run=args.dry_run, roster_for=roster_for))
        finally:
            finish_api(client, f"fetch {REPLICATION_SEASON} --advanced --replication")
        return 0
    seasons = args.season or [current_season(utcnow())]
    cache, client = make_cache(cfg), make_client(cfg)
    fetcher = Fetcher(cache, client, cfg["data"])
    kinds = ["games"] + (["lines"] if args.lines else [])
    print("Fetch plan" + (" (dry run: no API calls)" if args.dry_run else "") + ":")
    if args.advanced or args.gap_check:  # the cap counts across commands; the client caps one command only
        print(f"  item 4 requests so far: {attempts_logged()} (failed ones included); cap {ATTEMPT_CAP}, amended to "
              f"{AMENDED_CAP} solely for three named 2024 week checks")
    try:
        for season in seasons:
            for kind in kinds:
                fetcher.ensure(kind, season, dry_run=args.dry_run)
            if args.roster:
                for kind in ("talent", "returning"):
                    fetcher.ensure_season_file(kind, season, dry_run=args.dry_run)
            if args.advanced:  # research data (item 4): explicit only; a failed check stops before later seasons
                print("  " + fetch_advanced(client, cache, season, dry_run=args.dry_run, holdout_look=args.holdout_look))
            if args.gap_check:  # item 4: one call per affected week, only with the user's OK (pre-registered)
                print("  " + check_gaps(client, cache, season, dry_run=args.dry_run))
    finally:
        flags = (" --lines" if args.lines else "") + (" --roster" if args.roster else "") + (" --advanced" if args.advanced else "") + (" --holdout-look" if args.holdout_look else "") + (" --gap-check" if args.gap_check else "")
        finish_api(client, "fetch " + " ".join(map(str, seasons)) + flags)
    print("Cached data:")
    for season, games in load_games(cache, seasons).items():
        print(season_summary(season, games))
    return 0


# ---- backtest --------------------------------------------------------------------------------
def holdout_warning(cfg: dict, holdout: list[int], new_looks: int) -> None:
    looks = holdout_looks()
    limit = int(cfg["backtest"]["holdout_warn_after"])
    after = looks + new_looks
    print(f"HOLDOUT: evaluating {seasons_label(holdout)}. Holdout looks so far: {looks}; after this run: {after}.")
    if new_looks > 1:
        print(f"!! A sweep with --holdout counts as {new_looks} looks: that is tuning on the holdout.")
    if after > limit:
        print(f"!! You have now looked at the holdout {after} times (warning threshold: {limit}).")
        print("!! Each look leaks information into your choices; the holdout stops being an honest test.")
        print(f"!! Tune on {seasons_label(cfg['backtest']['tune_seasons'])} and look at the holdout rarely, ideally once at the end.")
    print()


def cmd_backtest(args, cfg) -> int:
    if args.sweep and args.sweep.strip().startswith("backtest."):
        raise ConfigError("--sweep can't vary backtest.* settings: the graded seasons are read once per run. Run each value separately.")
    bt = cfg["backtest"]
    tune = [int(s) for s in bt["tune_seasons"]]  # config.validate_seasons keeps the columns disjoint
    holdout_cfg = [int(s) for s in bt["holdout_seasons"]]
    holdout = holdout_cfg if args.holdout else []
    eval_seasons = tune + holdout
    extra = [int(s) for s in bt.get("extra_seasons") or []] if args.extra else []
    if args.extra and not extra:
        raise ConfigError("--extra needs backtest.extra_seasons in config.yaml")
    extra_first = int(bt.get("extra_warmup_from", min(extra) - 1)) if extra else 0
    sweep_key, sweep_values = parse_sweep(args.sweep) if args.sweep else (None, [None])
    configured = load_config(args.config)["backtest"]["tune_seasons"]  # the file's own tuning set, without --set
    cohort_of_run = "tuning set" if sorted(tune) == sorted(configured) else "context"
    if holdout:
        holdout_warning(cfg, holdout, len(sweep_values))
    if extra:
        print(f"EXTRA DATA: also grading {seasons_label(extra)} (warm-up from {extra_first}) in a separate column. "
              "It is a robustness check only and never feeds a decision.\n")

    run_cfgs = []
    for value in sweep_values:
        run_cfg = cfg
        if sweep_key is not None:
            run_cfg = copy.deepcopy(cfg)
            set_dotted(run_cfg, sweep_key, value)
            validate(run_cfg)
        run_cfgs.append(run_cfg)
    if any(eff_weight(c) > 0 for c in run_cfgs):
        if holdout:  # pre-registered: a holdout look needs the spread-only mode and the r052 match, not built yet
            raise ConfigError("the efficiency rating can't be run on the holdout yet: item 4's pre-registered look needs "
                              "its spread-only mode, built only after the development result passes")
        if extra:
            raise ConfigError("the efficiency rating has no pre-2021 data (phase 1 fetched 2019-2024); run without --extra")

    cache, client = make_cache(cfg), make_client(cfg)
    fetcher = Fetcher(cache, client, cfg["data"], verbose=False)
    first, last = int(cfg["seasons"]["first"]), max(eval_seasons)
    try:
        for season in range(first, last + 1):
            fetcher.ensure("games", season)
        for season in eval_seasons:
            fetcher.ensure("lines", season)
        if any(weights_active(c) for c in run_cfgs):
            ensure_roster(fetcher, run_cfgs, last)
        if extra:
            for season in range(extra_first, max(extra) + 1):
                fetcher.ensure("games", season)
            for season in extra:
                fetcher.ensure("lines", season)
            extra_cfgs = [extra_config(c, extra, extra_first) for c in run_cfgs]
            if any(weights_active(c) for c in extra_cfgs):
                ensure_roster(fetcher, extra_cfgs, max(extra))
    finally:
        finish_api(client, "backtest" + (" --holdout" if holdout else "") + (" --extra" if extra else ""))

    games = load_games(cache, range(first, last + 1))
    extra_games = load_games(cache, range(extra_first, max(extra) + 1)) if extra else {}
    efficiency: dict[int, dict] = {}  # replay start -> checked efficiency pairs (loaded once)
    summaries = []
    for value, run_cfg in zip(sweep_values, run_cfgs):
        if sweep_key is not None and sweep_key.startswith("seasons."):
            games = load_games(cache, range(int(run_cfg["seasons"]["first"]), last + 1))
        run_first = int(run_cfg["seasons"]["first"])
        roster, roster_notes = roster_for(cache, range(run_first, last + 1), run_cfg)
        lines = load_lines(cache, eval_seasons, run_cfg["lines"])
        # the totals benchmark: Bovada closing totals only (config-checked); a game without one has no total line
        totals = load_totals(cache, eval_seasons, {"providers": list(run_cfg["lines"]["total_providers"]), "prefer": "closing"}, fallback=False)
        started = time.perf_counter()
        eff_obs, eff_diag = None, {}
        if eff_weight(run_cfg) > 0:
            if run_first not in efficiency:
                efficiency[run_first], eff_notes = load_efficiency(cache, range(run_first, last + 1))
                for note in eff_notes:
                    print(f"  {note}")
            eff_obs = efficiency[run_first]
        rows = evaluation_rows(run_cfg, games, lines, eval_seasons, holdout, roster, totals, eff_obs, eff_diag)
        line_source = source_summary(rows)
        total_source = source_summary(rows, "total_line_provider", "total_line_kind")
        if extra:  # separate replay from extra_first; same model, rows labeled "extra"
            xcfg = extra_config(run_cfg, extra, extra_first)
            xroster, xnotes = roster_for(cache, range(extra_first, max(extra) + 1), xcfg)
            # the 2017-19 benchmark: TeamRankings closing spreads only (config-checked); a game without one has no line
            xlines_cfg = {"providers": list(run_cfg["lines"]["extra_providers"]), "prefer": "closing"}
            # pre-2021 totals stay outside item 3: the extra data's totals aren't graded
            xrows = evaluation_rows(xcfg, extra_games, load_lines(cache, extra, xlines_cfg, fallback=False), extra, [], xroster)
            for row in xrows:
                row["split"] = "extra"
            line_source = f"decisions: {line_source}; extra data: {source_summary(xrows)}"
            total_source = f"decisions: {total_source}; extra data: not graded"
            rows += xrows
            roster_notes = roster_notes + [f"(extra data) {n}" for n in xnotes]
        metrics = compute(rows, run_cfg)
        summary = {
            "run_id": next_run_id(),
            "timestamp": iso(utcnow()),
            "git_commit": git_commit(),
            "note": args.note or "",
            "sweep": f"{sweep_key}={value}" if sweep_key else "",
            "tune_seasons": tune,
            "holdout_seasons": holdout,
            "holdout_evaluated": bool(holdout),
            "cohort": cohort_of_run,
            "extra_seasons": extra,
            "line_source": line_source,
            "total_line_source": total_source,
            "roster_notes": roster_notes,
            "games": len(rows),
            "seconds": round(time.perf_counter() - started, 2),
            "config": run_cfg,
            "metrics": metrics,
        }
        if eff_diag:  # roadmap item 4: reported for every replayed season, never deciding
            summary["efficiency"] = {"margin": str((run_cfg.get("efficiency") or {}).get("margin", "per_play")),
                                     "seasons": {str(k): v for k, v in sorted(eff_diag.items())}}
        save_run(summary, rows)
        append_log(log_entry(summary))
        summaries.append(summary)
        if sweep_key is None:
            print_run(summary, run_cfg)

    if sweep_key is not None:
        print_sweep(sweep_key, summaries, cfg)
    render_report()
    return 0


def print_run(s: dict, cfg: dict) -> None:
    print(f"\nRun {s['run_id']} logged  note={s['note']!r}  commit {s['git_commit']}  ({s['seconds']}s)")
    print(f"Lines used: {s['line_source']}")
    if s.get("total_line_source"):
        print(f"Totals lines used: {s['total_line_source']}")
    if s.get("cohort"):
        print(f"Cohort: {s['cohort']}" + (" (these seasons aren't the configured tuning set: context only)" if s["cohort"] == "context" else ""))
    for note in s.get("roster_notes") or []:
        print(f"Roster {note}")
    eff = s.get("efficiency")
    if eff:
        print(f"Efficiency part ({eff['margin']} margin), by replayed season: c = points per unit of margin (earlier "
              "seasons only); L = eligible plays per offense at the start / end; coverage = games with a checked pair")
        for season, d in eff["seasons"].items():
            cov = f"{d['fbs_used']}/{d['fbs_games']} FBS-vs-FBS, {d['fcs_used']}/{d['fcs_games']} with FCS"
            cap = "-" if d.get("cap_rate") is None else f"{d['cap_rate']:.1%}"
            print(f"  {season}: c {d['c']:.3f} from {d['c_games']} games; L {d['L_start']:.1f} -> {d.get('L_end', float('nan')):.1f}; "
                  f"home field {d.get('hfa_end', float('nan')):+.2f}; past the cap {cap}; {cov}")
    print()
    seasons = {"tune": s["tune_seasons"], "holdout": s["holdout_seasons"], "extra": s.get("extra_seasons") or []}
    print(overview_table(s["metrics"], cfg, seasons))
    for split in SPLITS:
        if split in s["metrics"]:
            print()
            print(breakdown_table(s["metrics"], cfg, split))
    for split in SPLITS:
        table = totals_table(s["metrics"], cfg, split)
        if table:
            print("\nTOTALS against the betting total (each season, then pooled; model vs. line on the same games):")
            print(table)
    print(f"\nPer-game file: experiments/runs/{s['run_id']}/games.csv   Log: {LOG_PATH.relative_to(ROOT).as_posix()}")


def print_sweep(key: str, summaries: list[dict], cfg: dict) -> None:
    edges = [int(e) for e in cfg["report"]["edge_thresholds"]]
    seen_notes: set[tuple] = set()
    for s in summaries:  # roster coverage for each distinct set of inputs (arms with the prior on)
        notes = tuple(s.get("roster_notes") or [])
        if notes and notes not in seen_notes:
            seen_notes.add(notes)
            print(f"\nRoster coverage ({s['run_id']}, {s['sweep']}):")
            for note in notes:
                print(f"  {note}")
    for split in SPLITS:
        if split not in summaries[0]["metrics"]:
            continue
        seasons = summaries[0].get(f"{split}_seasons") or []
        print(f"\nSweep of {key}  ({SPLIT_TITLES[split]} {seasons_label(seasons)})")
        print(f"{'run':6}{key:>22} {'games':>6} {'MAE':>7} {'SU%':>7} {'ATS W-L-P':>12} {'ATS%':>7}" + "".join(f" {'>=' + str(e):>7}" for e in edges))
        best = min(summaries, key=lambda s: s["metrics"][split]["all"]["model_mae"])
        for s in summaries:
            m = s["metrics"][split]["all"]
            mark = "  <- lowest MAE" if s is best and split == "tune" else ""  # only the tuning split guides choices
            print(
                f"{s['run_id']:6}{s['sweep'].split('=', 1)[1]:>22} {m['n']:>6} {num(m['model_mae']):>7} {pct(m['su_pct']):>7} {m['ats']:>12} {pct(m['ats_pct']):>7}"
                + "".join(f" {pct(m[f'ats{e}_pct']):>7}" for e in edges)
                + mark
            )
        m = summaries[0]["metrics"][split]["all"]
        print(f"{'line':6}{'(baseline)':>22} {m['n_lined']:>6} {num(m['line_mae']):>7} {pct(m['line_su_pct']):>7}")
    print(f"\nLogged {len(summaries)} runs: {summaries[0]['run_id']}..{summaries[-1]['run_id']}")


# ---- compare / runs ---------------------------------------------------------------------------
def cmd_compare(args, cfg) -> int:
    compare_runs(args.run_a, args.run_b, cfg, top=args.top)
    return 0


def cmd_runs(args, cfg) -> int:
    rows = read_log()
    if not rows:
        print("No runs logged yet. Try: python -m cfb backtest --note \"first run\"")
        return 0
    print(f"{'run':6}{'when (UTC)':18}{'commit':14}{'tune MAE':>9}{'line MAE':>9}{'SU%':>7}{'ATS%':>7}{'holdout':>9}  note")
    for r in rows[-args.last:]:
        def f(key, kind="num"):
            v = r.get(key, "")
            if v in ("", None):
                return "-"
            return pct(float(v)) if kind == "pct" else num(float(v))
        hold = f("holdout.all.model_mae") if r.get("holdout_evaluated", "").lower() == "true" else "-"
        note = r.get("note", "") + (f" [{r['sweep']}]" if r.get("sweep") else "")
        print(
            f"{r['run_id']:6}{r['timestamp'][:16].replace('T', ' '):18}{r['git_commit']:14}{f('tune.all.model_mae'):>9}"
            f"{f('tune.all.line_mae'):>9}{f('tune.all.su_pct', 'pct'):>7}{f('tune.all.ats_pct', 'pct'):>7}{hold:>9}  {note}"
        )
    print(f"\nHoldout looks so far: {holdout_looks()}")
    return 0


def render_report() -> None:
    from .report import render_backtest_report

    path = render_backtest_report()
    print(f"Report page: {path.relative_to(ROOT).as_posix()} ({path.stat().st_size // 1024} KB)")


# ---- parser ----------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cfb", description="College football power rankings")
    parser.add_argument("--config", help="path to config.yaml (default: repo config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_set(p):
        p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value, e.g. elo.k=30 (repeatable)")

    p = sub.add_parser("update", help="fetch new results and write rankings + docs/index.html")
    p.add_argument("--season", type=int, help="season to rank (default: current season)")
    p.add_argument("--week", type=int, help="rank as of this week (default: latest week with results)")
    p.add_argument("--backfill", action="store_true", help="write a rankings file for every week of the season")
    add_set(p)
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("fetch", help="fetch and cache raw data")
    p.add_argument("--season", type=int, nargs="+", help="season(s); default: current season")
    p.add_argument("--lines", action="store_true", help="also fetch betting lines")
    p.add_argument("--roster", action="store_true", help="also fetch team talent and returning production")
    p.add_argument("--advanced", action="store_true",
                   help="also fetch per-game advanced stats (roadmap item 4 research data: one call per season, never re-fetched)")
    p.add_argument("--holdout-look", action="store_true",
                   help="item 4: allow the sealed 2025 efficiency fetch, only for the owner-authorized holdout look (one request)")
    p.add_argument("--replication", action="store_true",
                   help="item 4: the 2026 replication's one pre-registered request (exactly the 12th), from the cache only, "
                        "once 2026 is shown complete and the owner has confirmed the manifest")
    p.add_argument("--confirmed", metavar="MANIFEST", help="with --replication: the manifest hash the owner confirmed")
    p.add_argument("--gap-check", action="store_true",
                   help="item 4: refetch the weeks of FBS games missing from a saved advanced file, to tell a gap at CFBD's end "
                        "from a cut-off response (one call per week; pre-registered to need the user's OK)")
    p.add_argument("--dry-run", action="store_true", help="show the plan without calling the API")
    add_set(p)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("backtest", help="walk-forward backtest; logs an experiment run")
    p.add_argument("--note", default="", help='short description, e.g. "HFA 2.5 -> 3.0"')
    p.add_argument("--holdout", action="store_true", help="also evaluate the holdout season(s) (use rarely)")
    p.add_argument("--extra", action="store_true", help="also grade the pre-2021 extra seasons (robustness only, never a decision)")
    p.add_argument("--sweep", metavar="KEY=VALUES", help="try several values of ONE setting: elo.k=15,20,25 or elo.k=15:35:5")
    add_set(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("item4", help="roadmap item 4: the pre-registered verdict from logged runs (grades nothing itself)")
    p.add_argument("--tune", nargs=2, metavar=("BASE", "ARM"), required=True, help="2023-24 runs: today's model, then the arm")
    p.add_argument("--context", nargs=2, metavar=("BASE", "ARM"), required=True, help="2021-22 runs: today's model, then the arm")
    p.add_argument("--described", nargs="*", default=[], metavar="RUN", help="other weights or margins: numbers only, never a verdict")
    p.set_defaults(func=cmd_item4)

    p = sub.add_parser("item4-holdout", help="roadmap item 4: the registered 2025 holdout look (spread-only, third counted look)")
    p.add_argument("--dry-run", action="store_true", help="check everything that doesn't touch 2025, and stop")
    p.set_defaults(func=cmd_item4_holdout)

    p = sub.add_parser("item4-replication", help="roadmap item 4: the pre-registered 2026 replication (offline, spread-only)")
    p.add_argument("--dry-run", action="store_true", help="check completeness and the frozen models, list the postseason, and stop")
    p.add_argument("--resume", action="store_true", help="resume an interrupted run (only if its recorded input pins still hold)")
    p.set_defaults(func=cmd_item4_replication)

    p = sub.add_parser("compare", help="compare two runs")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--top", type=int, default=15, help="flipped games to list per category (default 15)")
    add_set(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("runs", help="list logged runs")
    p.add_argument("--last", type=int, default=30, help="how many recent runs to show")
    add_set(p)
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("report", help="regenerate docs/backtest.html from the experiment log")
    add_set(p)
    p.set_defaults(func=lambda args, cfg: render_report() or 0)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # team names like "Hawaiʻi" break cp1252 consoles
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, parse_overrides(getattr(args, "set", None)))
        return args.func(args, cfg)
    except (ApiError, ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
