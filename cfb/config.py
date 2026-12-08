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
    for section in ("srs", "elo"):
        reg = (cfg.get(section) or {}).get("season_regression")
        if reg is not None and not 0.0 <= float(reg) <= 1.0:
            raise ConfigError(f"{section}.season_regression must be between 0 and 1")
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
    bt = cfg.get("backtest") or {}
    never = {int(s) for s in bt.get("never_grade") or []}
    decision = [int(s) for s in [*bt.get("tune_seasons", []), *bt.get("holdout_seasons", [])]]
    extra = [int(s) for s in bt.get("extra_seasons") or []]
    banned = sorted({s for s in decision + extra if s in never})
    if banned:
        raise ConfigError(f"season(s) {banned} are in backtest.never_grade and can't be graded in any column")
    if bt.get("oldest_season") is not None:
        oldest = int(bt["oldest_season"])
        too_old = sorted(s for s in decision if s < oldest)
        if too_old:
            raise ConfigError(
                f"backtest seasons {too_old} are before backtest.oldest_season ({oldest}). Tuning and holdout "
                f"decisions use {oldest} and later; older seasons belong in backtest.extra_seasons (--extra)."
            )
        too_new = sorted(s for s in extra if s >= oldest)
        if too_new:
            raise ConfigError(f"backtest.extra_seasons {too_new} must be before backtest.oldest_season ({oldest})")
    if extra and int(bt.get("extra_warmup_from", min(extra))) >= min(extra):
        raise ConfigError("backtest.extra_warmup_from must be earlier than the first extra season (it only warms up)")
