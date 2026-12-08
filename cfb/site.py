"""Render docs/index.html (the public rankings page) from the latest rankings data."""

from __future__ import annotations

import json
from pathlib import Path

from .config import ROOT

TEMPLATE = Path(__file__).parent / "templates" / "index.html"
OUT_PATH = ROOT / "docs" / "index.html"


def render_rankings_page(latest: dict, out_path: Path = OUT_PATH) -> bool:
    """Write the page; returns False (and leaves the file alone) when nothing changed."""
    payload = json.dumps(latest, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload, 1)
    if out_path.exists() and out_path.read_text(encoding="utf-8") == html:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8", newline="\n")
    nojekyll = out_path.parent / ".nojekyll"  # serve files as-is on GitHub Pages
    if not nojekyll.exists():
        nojekyll.write_text("", encoding="utf-8")
    return True
