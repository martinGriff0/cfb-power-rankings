"""Load config.yaml and apply command-line overrides such as ``elo.k=30``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


class ConfigError(ValueError):
    pass


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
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


def validate(cfg: dict) -> None:
    """Catch settings that would silently produce nonsense."""
    model = cfg.get("model")
    if model:
        weights = model.get("blend", {})
        if any(float(w) < 0 for w in weights.values()) or sum(float(w) for w in weights.values()) <= 0:
            raise ConfigError("model.blend weights must be >= 0 and not all zero")
    for section, key in (("srs", "season_regression"), ("elo", "season_regression"), ("srs", "total_season_regression")):
        reg = (cfg.get(section) or {}).get(key)
        if reg is not None and not 0.0 <= float(reg) <= 1.0:
            raise ConfigError(f"{section}.{key} must be between 0 and 1")
    srs = cfg.get("srs") or {}
    for key in ("total_prior_games", "points_prior_games"):
        if key in srs and (isinstance(srs[key], bool) or not isinstance(srs[key], (int, float)) or srs[key] < 0):
            raise ConfigError(f"srs.{key} must be a number >= 0, got {srs[key]!r}")
    ppt = srs.get("points_per_team")
    if ppt is not None and (isinstance(ppt, bool) or not isinstance(ppt, (int, float)) or ppt <= 0):
        raise ConfigError(f"srs.points_per_team must be a positive number, got {ppt!r}")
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
    providers = (cfg.get("lines") or {}).get("extra_providers")
    if providers is not None and (not isinstance(providers, list) or not all(isinstance(p, str) and p for p in providers)):
        raise ConfigError(f"lines.extra_providers must be a list of provider names, got {providers!r}")
    bt = cfg.get("backtest")
    if bt:
        validate_seasons(bt)


# The ground rules for which seasons are graded where (README, Roadmap). No override can bend them:
# 2020 is never graded, every graded season sits in exactly one column, and decisions (tuning and
# holdout) use backtest.oldest_season and later only.
ALWAYS_NEVER_GRADED = (2020,)  # COVID season: 19 cross-tier games, half schedules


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
    decision = columns["tune_seasons"] + columns["holdout_seasons"]
    extra = columns["extra_seasons"]
    banned = sorted({s for s in decision + extra if s in never})
    if banned:
        raise ConfigError(f"season(s) {banned} are in backtest.never_grade and can't be graded in any column")
    oldest = bt.get("oldest_season")
    if isinstance(oldest, bool) or not isinstance(oldest, int):
        raise ConfigError(f"backtest.oldest_season must be a season year (the first season decisions may use), got {oldest!r}")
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
