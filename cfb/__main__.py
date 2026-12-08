"""Command line entry point:  python -m cfb <command> [options]

Commands
  fetch      fetch and cache raw data (games, optionally betting lines) for seasons
"""

from __future__ import annotations

import argparse
import sys

from .api import ApiError, CFBDClient, load_api_key, log_calls
from .cache import Fetcher, RawCache
from .config import ROOT, ConfigError, load_config, parse_overrides
from .data import load_games, season_summary
from .timeutil import current_season, utcnow


def make_cache(cfg: dict) -> RawCache:
    return RawCache(ROOT / cfg["data"]["raw_dir"])


def make_client(cfg: dict) -> CFBDClient:
    return CFBDClient(load_api_key(), max_calls=int(cfg["data"]["max_calls_per_run"]))


def cmd_fetch(args, cfg) -> int:
    seasons = args.season or [current_season(utcnow())]
    cache, client = make_cache(cfg), make_client(cfg)
    fetcher = Fetcher(cache, client, cfg["data"])
    kinds = ["games"] + (["lines"] if args.lines else [])
    print("Fetch plan" + (" (dry run: no API calls)" if args.dry_run else "") + ":")
    try:
        for season in seasons:
            for kind in kinds:
                fetcher.ensure(kind, season, dry_run=args.dry_run)
    finally:
        print(client.summary())
        if not args.dry_run:
            log_calls(client, "fetch " + " ".join(map(str, seasons)) + (" --lines" if args.lines else ""))
    print("Cached data:")
    for season, games in load_games(cache, seasons).items():
        print(season_summary(season, games))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cfb", description="College football power rankings")
    parser.add_argument("--config", help="path to config.yaml (default: repo config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_set(p):
        p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value, e.g. elo.k=30")

    p = sub.add_parser("fetch", help="fetch and cache raw data")
    p.add_argument("--season", type=int, nargs="+", help="season(s), default: current season")
    p.add_argument("--lines", action="store_true", help="also fetch betting lines")
    p.add_argument("--dry-run", action="store_true", help="show the plan without calling the API")
    add_set(p)
    p.set_defaults(func=cmd_fetch)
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
    except (ApiError, ConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
