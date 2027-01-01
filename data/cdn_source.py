from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

BASE_URL = "https://cdn.nba.com/static/json/liveData"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Referer": "https://www.nba.com/",
}


def _get_json(url: str, timeout: int = 15) -> dict[str, Any]:
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_scoreboard_today(cache_path: Path | None = None) -> dict[str, Any]:
    data = _get_json(f"{BASE_URL}/scoreboard/todaysScoreboard_00.json")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def fetch_playbyplay(game_id: str, cache_path: Path | None = None) -> dict[str, Any]:
    data = _get_json(f"{BASE_URL}/playbyplay/playbyplay_{game_id}.json")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def fetch_boxscore(game_id: str, cache_path: Path | None = None) -> dict[str, Any]:
    data = _get_json(f"{BASE_URL}/boxscore/boxscore_{game_id}.json")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data
