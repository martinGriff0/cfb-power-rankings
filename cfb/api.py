"""Minimal CollegeFootballData.com API v2 client that counts every call.

The free tier allows 1,000 calls per month, so this client:
  * never retries on its own (every retry would cost a call),
  * refuses to make more than ``max_calls`` calls in one command,
  * only connects when a command actually needs data that isn't cached, so commands that
    work from the cache run without an API key.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import ROOT
from .timeutil import iso, utcnow

BASE_URL = "https://api.collegefootballdata.com"
CALL_LOG = ROOT / "data" / "api_calls.csv"


class ApiError(RuntimeError):
    pass


def load_api_key(root: Path = ROOT) -> str | None:
    """CFBD_API_KEY from the environment (GitHub Actions) or from .env (local)."""
    key = os.environ.get("CFBD_API_KEY", "").strip()
    if key:
        return key
    env_file = root / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "CFBD_API_KEY":
                return value.strip().strip('"').strip("'") or None
    return None


@dataclass
class CallRecord:
    endpoint: str
    params: dict
    status: int | None = None
    records: int | None = None

    def describe(self) -> str:
        args = ",".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.endpoint}?{args} -> {self.status} ({self.records} records)"


class CFBDClient:
    def __init__(self, api_key: str | None, max_calls: int = 40, timeout: float = 60.0):
        self.max_calls = max_calls
        self.timeout = timeout
        self.calls: list[CallRecord] = []
        self.remaining: str | None = None  # monthly calls left, if the API reports it
        self._api_key = api_key
        self._session: requests.Session | None = None

    def _connect(self) -> requests.Session:
        if not self._api_key:
            raise ApiError(
                "This command needs data that isn't cached yet, but CFBD_API_KEY is not set. "
                "Put it in .env locally, or add it as a repository secret for GitHub Actions."
            )
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update(
                {
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                    "User-Agent": "cfb-power-rankings",
                }
            )
        return self._session

    def get(self, endpoint: str, **params):
        session = self._connect()
        if len(self.calls) >= self.max_calls:
            raise ApiError(
                f"Refusing to make more than data.max_calls_per_run={self.max_calls} API calls in one "
                "command. Raise it in config.yaml only if you really mean to."
            )
        record = CallRecord(endpoint, dict(params))
        self.calls.append(record)  # counted before sending: failed requests may still count
        try:
            resp = session.get(BASE_URL + endpoint, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise ApiError(f"GET {endpoint} failed: {exc}") from exc
        record.status = resp.status_code
        for header in ("X-CallLimit-Remaining", "x-calllimit-remaining"):
            if header in resp.headers:
                self.remaining = resp.headers[header]
                break
        if resp.status_code == 401:
            raise ApiError("401 Unauthorized: CFBD_API_KEY is missing or invalid.")
        if resp.status_code == 429:
            raise ApiError("429 Too Many Requests: the API's rate or monthly limit was hit. Try later.")
        if resp.status_code >= 400:
            raise ApiError(f"GET {endpoint} {params} -> HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
        except ValueError as exc:  # a garbled body is an API failure like any other, not a crash
            raise ApiError(f"GET {endpoint} {params} returned a body that isn't JSON: {resp.text[:120]!r}") from exc
        record.records = len(data) if isinstance(data, list) else None
        return data

    def summary(self) -> str:
        lines = [f"API calls this run: {len(self.calls)}"]
        lines += [f"  {c.describe()}" for c in self.calls]
        if self.remaining is not None:
            lines.append(f"  monthly calls remaining (reported by API): {self.remaining}")
        return "\n".join(lines)


def log_calls(client: CFBDClient, command: str, path: Path = CALL_LOG) -> None:
    """Append one row per command to data/api_calls.csv (kept in git as a usage history)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        if new_file:
            writer.writerow(["timestamp_utc", "command", "calls", "remaining", "requests"])
        writer.writerow(
            [
                iso(utcnow()),
                command,
                len(client.calls),
                client.remaining if client.remaining is not None else "",
                " | ".join(f"{c.endpoint}?{','.join(f'{k}={v}' for k, v in c.params.items())}" for c in client.calls),
            ]
        )
