"""Load config.yaml and apply command-line overrides such as ``elo.k=30``."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


class ConfigError(ValueError):
    pass


# Settings added after v1, filled in with the values they were added with when a config file lacks
# them (an older copy passed with --config). Anything else that's missing is still an error.
ADDED_DEFAULTS = {
    "srs.total_prior_games": 1,
    "srs.total_season_regression": 0.35,
    "srs.points_prior_games": 20,
    "srs.points_per_team": 28.0,
    "lines.extra_providers": ["teamrankings"],
    "lines.total_providers": ["Bovada"],
    "model.blend.eff": 0.0,  # roadmap item 4: older configs and runs had no efficiency part
    "efficiency.margin": "per_play",
}
EFFICIENCY_MARGINS = ("per_play", "total", "success_rate")  # = cfb.efficiency.MARGINS (no import: avoids a cycle)
BLEND_KEYS = ("srs", "elo", "eff")


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    for key, value in ADDED_DEFAULTS.items():
        *parents, name = key.split(".")
        node: Any = cfg
        for part in parents:  # fill only inside sections that exist; a missing section stays missing
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.setdefault(name, value)
    for key, value in (overrides or {}).items():
        set_dotted(cfg, key, value)
    validate(cfg)
    return cfg


def parse_value(text: str) -> Any:
    """Parse a command-line value: '30' -> 30, '0.5' -> 0.5, 'true' -> True, '[1, 2]' -> [1, 2]."""
    text = text.strip()
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        return text
    if isinstance(value, str):  # YAML 1.1 reads '1e-3' as a string
        for cast in (int, float):
            try:
                return cast(text)
            except ValueError:
                pass
    return value


def parse_assignment(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise ConfigError(f"expected key=value, got {item!r}")
    key, value = item.split("=", 1)
    return key.strip(), parse_value(value)


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    return dict(parse_assignment(item) for item in (items or []))


def get_dotted(cfg: dict, key: str) -> Any:
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"unknown config key {key!r} (see config.yaml)")
        node = node[part]
    return node


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    """Set an EXISTING dotted key. Unknown keys raise, so a typo can't silently do nothing."""
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            raise ConfigError(f"unknown config key {key!r} (see config.yaml)")
        node = node[part]
    if parts[-1] not in node:
        raise ConfigError(f"unknown config key {key!r} (see config.yaml)")
    node[parts[-1]] = value


def flatten(cfg: dict, prefix: str = "") -> dict[str, Any]:
    """{'elo': {'k': 25}} -> {'elo.k': 25}. Lists become JSON strings so they fit in one CSV cell."""
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(list(v))
        else:
            out[key] = v
    return out


# Every key is a finite number (or a list of them) except these. Checked on every load, --set and
# sweep arm, so a quoted "nan" or "0.5" can't slip into the model as text (Astra item 3 review).
REQUIRED_SECTIONS = ("seasons", "data", "model", "srs", "elo", "preseason", "lines", "backtest", "report")
STRING_KEYS = {"data.raw_dir", "lines.prefer", "preseason.returning_metric", "efficiency.margin"}
STRING_LIST_KEYS = {"lines.providers", "lines.extra_providers", "lines.total_providers", "preseason.talent_exclude"}
BOOL_KEYS = {"srs.fit_hfa", "elo.autocorrelation", "preseason.require_pre_kickoff_snapshot", "preseason.capture_snapshots",
             "backtest.include_fcs_games"}


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_types(cfg: dict) -> None:
    missing = [name for name in REQUIRED_SECTIONS if not isinstance(cfg.get(name), dict)]
    if missing:
        raise ConfigError(f"the config needs these sections: {missing}")

    def walk(node: dict, path: str) -> None:
        for key, value in node.items():
            name = f"{path}.{key}" if path else str(key)
            if isinstance(value, dict):
                walk(value, name)
            elif name in STRING_KEYS:
                if not (isinstance(value, str) and value):
                    raise ConfigError(f"{name} must be text, got {value!r}")
            elif name in STRING_LIST_KEYS:
                if not (isinstance(value, list) and all(isinstance(x, str) and x for x in value)):
                    raise ConfigError(f"{name} must be a list of names, got {value!r}")
            elif name in BOOL_KEYS:
                if not isinstance(value, bool):
                    raise ConfigError(f"{name} must be true or false, got {value!r}")
            elif isinstance(value, list):
                if not all(finite_number(x) for x in value):
                    raise ConfigError(f"{name} must be a list of finite numbers, got {value!r}")
            elif not finite_number(value):
                raise ConfigError(f"{name} must be a finite number, got {value!r}")

    walk(cfg, "")


def validate(cfg: dict) -> None:
    """Catch settings that would silently produce nonsense."""
    check_types(cfg)
    if cfg["lines"]["prefer"] not in ("closing", "opening"):
        raise ConfigError(f"lines.prefer must be closing or opening, got {cfg['lines']['prefer']!r}")
    model = cfg.get("model")
    if model:
        weights = model.get("blend", {})
        unknown = sorted(set(weights) - set(BLEND_KEYS))
        if unknown or not {"srs", "elo"} <= set(weights):
            raise ConfigError(f"model.blend takes srs, elo and (optionally) eff, got {sorted(weights)}")
        total = sum(float(w) for w in weights.values())
        if any(float(w) < 0 for w in weights.values()) or not (math.isfinite(total) and total > 0):
            raise ConfigError("model.blend weights must be >= 0, not all zero, with a finite total")
    margin = (cfg.get("efficiency") or {}).get("margin", "per_play")
    if margin not in EFFICIENCY_MARGINS:
        raise ConfigError(f"efficiency.margin must be one of {list(EFFICIENCY_MARGINS)}, got {margin!r}")
    for section, key in (("srs", "season_regression"), ("elo", "season_regression"), ("srs", "total_season_regression")):
        reg = (cfg.get(section) or {}).get(key)
        if reg is not None and not 0.0 <= float(reg) <= 1.0:
            raise ConfigError(f"{section}.{key} must be between 0 and 1")
    srs = cfg.get("srs")
    if isinstance(srs, dict):  # the totals fit (roadmap item 2): numbers, never null
        limits = {"total_prior_games": (0, None), "points_prior_games": (0, None), "points_per_team": (None, None),
                  "total_season_regression": (0, 1)}
        for key, (low, high) in limits.items():
            value = srs.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"srs.{key} must be a number, got {value!r}")
            if (low is not None and value < low) or (high is not None and value > high) or (key == "points_per_team" and value <= 0):
                raise ConfigError(f"srs.{key} is out of range: {value!r}")
    pre = cfg.get("preseason") or {}
    if pre:
        from .preseason import RETURNING_METRICS, TALENT_LAGS  # local import: preseason imports config's callers

        if pre.get("returning_metric", "usage") not in RETURNING_METRICS:
            raise ConfigError(f"preseason.returning_metric must be one of {list(RETURNING_METRICS)}")
        lag = pre.get("talent_lag", 0)
        if isinstance(lag, bool) or not isinstance(lag, int) or lag not in TALENT_LAGS:
            raise ConfigError(f"preseason.talent_lag must be one of {list(TALENT_LAGS)} (a whole number), got {lag!r}")
        for key in ("require_pre_kickoff_snapshot", "capture_snapshots"):
            if key in pre and not isinstance(pre[key], bool):
                raise ConfigError(f"preseason.{key} must be true or false, got {pre[key]!r}")
        freeze = pre.get("freeze_inputs_from_season")
        if freeze is not None and (isinstance(freeze, bool) or not isinstance(freeze, int)):
            raise ConfigError(f"preseason.freeze_inputs_from_season must be a season year, got {freeze!r}")
        cov = pre.get("snapshot_min_coverage", 0.9)
        if isinstance(cov, bool) or not isinstance(cov, (int, float)) or not 0 < cov <= 1:
            raise ConfigError(f"preseason.snapshot_min_coverage must be between 0 and 1, got {cov!r}")
    lines = cfg.get("lines")
    if isinstance(lines, dict) and lines.get("total_providers") != TOTAL_LINE_PROVIDERS:
        raise ConfigError(
            f"lines.total_providers must be {TOTAL_LINE_PROVIDERS}, got {lines.get('total_providers')!r}: totals are "
            "graded against Bovada closing totals only, and a game without one has no total line"
        )
    if isinstance(lines, dict) and lines.get("extra_providers") != EXTRA_LINE_PROVIDERS:
        raise ConfigError(
            f"lines.extra_providers must be {EXTRA_LINE_PROVIDERS}, got {lines.get('extra_providers')!r}: the 2017-19 "
            "benchmark uses TeamRankings closing spreads only, and a game without one has no line"
        )
    bt = cfg["backtest"]
    validate_seasons(bt)
    graded = bt["tune_seasons"] + bt["holdout_seasons"]
    if cfg["seasons"]["first"] > min(graded):
        raise ConfigError(
            f"seasons.first ({cfg['seasons']['first']}) is after {min(graded)}, the first tuning or holdout season: "
            "the replay would skip seasons the run says it grades"
        )


# The ground rules for which seasons are graded where (README, Roadmap). They're constants here, so
# no --set, sweep or --config file can bend them:
#   * 2020 is never graded;
#   * decisions (tuning and holdout) use 2021 and later: oldest_season can be raised, never lowered
#     below 2021, and extra data is pre-2021 only;
#   * 2025 is the sealed holdout: graded only as the holdout, with --holdout;
#   * every graded season sits in exactly one column.
ALWAYS_NEVER_GRADED = (2020,)  # COVID season: 19 cross-tier games, half schedules
MIN_DECISION_SEASON = 2021  # first season of the one-time transfer exception
SEALED_HOLDOUT = (2025,)
EXTRA_LINE_PROVIDERS = ["teamrankings"]  # the 2017-19 benchmark's line source (user decision, 2026-12-08)
TOTAL_LINE_PROVIDERS = ["Bovada"]  # the totals benchmark: Bovada closing totals only (Astra item 3 review)


def season_list(bt: dict, key: str) -> list[int]:
    value = bt.get(key)
    if value is None and key == "extra_seasons":
        return []
    if not isinstance(value, list) or any(isinstance(s, bool) or not isinstance(s, int) for s in value):
        raise ConfigError(f"backtest.{key} must be a list of season years, got {value!r}")
    return value


def validate_seasons(bt: dict) -> None:
    never = season_list(bt, "never_grade")
    kept_out = sorted(set(ALWAYS_NEVER_GRADED) - set(never))
    if kept_out:
        raise ConfigError(f"backtest.never_grade must keep {kept_out}: the 2020 COVID season is never graded in any column")
    columns = {key: season_list(bt, key) for key in ("tune_seasons", "holdout_seasons", "extra_seasons")}
    if not columns["tune_seasons"]:
        raise ConfigError("backtest.tune_seasons must list at least one season")
    unsealed = sorted(set(SEALED_HOLDOUT) - set(columns["holdout_seasons"]))
    if unsealed:
        raise ConfigError(
            f"backtest.holdout_seasons must keep {unsealed}: the holdout is sealed and is graded only with --holdout, "
            "never as tuning or extra data"
        )
    decision = columns["tune_seasons"] + columns["holdout_seasons"]
    extra = columns["extra_seasons"]
    banned = sorted({s for s in decision + extra if s in never})
    if banned:
        raise ConfigError(f"season(s) {banned} are in backtest.never_grade and can't be graded in any column")
    oldest = bt.get("oldest_season")
    if isinstance(oldest, bool) or not isinstance(oldest, int):
        raise ConfigError(f"backtest.oldest_season must be a season year (the first season decisions may use), got {oldest!r}")
    if oldest < MIN_DECISION_SEASON:
        raise ConfigError(f"backtest.oldest_season can't be before {MIN_DECISION_SEASON}: decisions use {MIN_DECISION_SEASON} and later (raise it, never lower it)")
    pre_floor = sorted(s for s in extra if s >= MIN_DECISION_SEASON)
    if pre_floor:
        raise ConfigError(f"backtest.extra_seasons {pre_floor} must be before {MIN_DECISION_SEASON}: extra data is pre-{MIN_DECISION_SEASON} only")
    too_old = sorted(s for s in decision if s < oldest)
    if too_old:
        raise ConfigError(
            f"backtest seasons {too_old} are before backtest.oldest_season ({oldest}). Tuning and holdout "
            f"decisions use {oldest} and later; older seasons belong in backtest.extra_seasons (--extra)."
        )
    too_new = sorted(s for s in extra if s >= oldest)
    if too_new:
        raise ConfigError(f"backtest.extra_seasons {too_new} must be before backtest.oldest_season ({oldest})")
    keys = list(columns)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            both = sorted(set(columns[a]) & set(columns[b]))
            if both:
                raise ConfigError(f"season(s) {both} are in both backtest.{a} and backtest.{b}: each graded season belongs to one column")
    warmup = bt.get("extra_warmup_from", min(extra) if extra else None)
    if extra and (isinstance(warmup, bool) or not isinstance(warmup, int) or warmup >= min(extra)):
        raise ConfigError("backtest.extra_warmup_from must be a season earlier than the first extra season (it only warms up)")
