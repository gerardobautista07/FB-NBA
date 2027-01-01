from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
}


def _get_json(url: str, timeout: int = 15) -> dict[str, Any]:
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_scoreboard(date_yyyymmdd: str, cache_path: Path | None = None) -> dict[str, Any]:
    query = urlencode({"dates": date_yyyymmdd})
    data = _get_json(f"{BASE_URL}/scoreboard?{query}")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def fetch_summary(event_id: str, cache_path: Path | None = None) -> dict[str, Any]:
    query = urlencode({"event": event_id})
    data = _get_json(f"{BASE_URL}/summary?{query}")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data
