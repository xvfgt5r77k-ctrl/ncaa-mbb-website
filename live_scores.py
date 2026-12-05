"""Live men's college basketball scores from ESPN's public scoreboard."""
from __future__ import annotations

from datetime import date, timedelta

import requests

SCOREBOARD = ("https://site.api.espn.com/apis/site/v2/sports/basketball/"
              "mens-college-basketball/scoreboard")


def parse_scoreboard(payload: dict) -> dict[str, dict]:
    """game id -> live state, for games that have started."""
    games = {}
    for event in (payload or {}).get("events") or []:
        try:
            competition = event["competitions"][0]
            status = (competition.get("status") or event["status"])["type"]
            sides = {c["homeAway"]: c for c in competition["competitors"]}
            state = status["state"]  # "pre", "in" or "post"
            if state not in ("in", "post"):
                continue
            games[str(event["id"])] = {
                "state": state,
                "final": bool(status.get("completed")),
                "detail": status.get("shortDetail") or status.get("detail") or "",
                "home_id": str(sides["home"]["team"]["id"]),
                "away_id": str(sides["away"]["team"]["id"]),
                "home_score": int(sides["home"]["score"]),
                "away_score": int(sides["away"]["score"]),
            }
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    return games


def fetch_scores(day: date) -> dict[str, dict]:
    """Scores for `day`, plus the next ESPN date for late-night tipoffs."""
    games = {}
    for each in (day, day + timedelta(days=1)):
        response = requests.get(
            SCOREBOARD, timeout=9,
            params={"dates": each.strftime("%Y%m%d"), "groups": 50, "limit": 500},
            headers={"Accept": "application/json",
                     "User-Agent": "NCAA-MBB-Dashboard/1.0"})
        response.raise_for_status()
        games.update(parse_scoreboard(response.json()))
    return games


def apply_live(game: dict, scores: dict[str, dict]) -> tuple[dict, dict | None]:
    """The database game with ESPN's newer score laid over it, if it matches."""
    live = scores.get(str(game.get("game_id")))
    if (not live or live["home_id"] != str(game.get("home_id"))
            or live["away_id"] != str(game.get("away_id"))):
        return game, None
    updated = dict(game)
    updated.update(home_score=live["home_score"], away_score=live["away_score"],
                   completed=1 if live["final"] else 0,
                   status_detail=live["detail"])
    return updated, live
