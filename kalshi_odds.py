"""Kalshi Odds page: live college basketball prices, read without an API key."""
from __future__ import annotations

import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

BASE = "https://external-api.kalshi.com/trade-api/v2"
CT, ET = ZoneInfo("America/Chicago"), ZoneInfo("America/New_York")
MONEYLINE_SERIES = "KXNCAAMBGAME"
# A word after a school name that means it is a different school.
OTHER_SCHOOL = {"state", "tech", "a&m", "southern", "central", "northern",
                "eastern", "western", "atlantic", "international",
                "christian", "valley", "poly", "st"}


def fetch_markets(series: str) -> list[dict]:
    rows, cursor = [], ""
    for _ in range(20):
        for attempt in range(3):
            response = requests.get(
                f"{BASE}/markets", timeout=15,
                params={"series_ticker": series, "status": "open",
                        "limit": 1000, "cursor": cursor})
            if response.status_code != 429:
                break
            time.sleep(attempt + 1)
        response.raise_for_status()
        data = response.json()
        rows += data.get("markets") or []
        cursor = data.get("cursor")
        if not cursor:
            break
    return rows


def number(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def prices(market: dict) -> tuple[float | None, float | None]:
    """(cost to buy Yes, cost to buy No); None if nothing is for sale."""
    if market.get("status", "active") != "active":
        return None, None
    yes, no = number(market.get("yes_ask_dollars")), number(market.get("no_ask_dollars"))
    # Buying No takes the other side of a Yes bid.
    yes_ok = 0 < yes < 1 and number(market.get("yes_ask_size_fp")) >= 1
    no_ok = (0 < no < 1 and number(market.get("yes_bid_size_fp")) >= 1
             and number(market.get("yes_bid_dollars")) > 0)
    return (yes if yes_ok else None), (no if no_ok else None)


def american(price: float | None) -> str:
    if price is None:
        return "—"
    if price >= 0.5:
        return f"-{round(100 * price / (1 - price))}"
    return f"+{round(100 * (1 - price) / price)}"


def event_of(market: dict) -> str:
    return str(market.get("event_ticker") or
               str(market.get("ticker", "")).rsplit("-", 1)[0])


def game_date(market: dict):
    match = re.search(r"-(\d{2}[A-Z]{3}\d{2})", str(market.get("ticker", "")))
    try:
        return datetime.strptime(match.group(1), "%y%b%d").date()
    except (AttributeError, ValueError):
        return None


def normalize(name) -> str:
    words = re.sub(r"[^a-z0-9& ]+", "", str(name).lower().replace("-", " ")).split()
    # "Kent St." means Kent State; a leading "St." means Saint.
    return " ".join("state" if w == "st" and i else w for i, w in enumerate(words))


def same_team(kalshi_name, db_name) -> bool:
    short, full = normalize(kalshi_name), normalize(db_name)
    if not short or not full.startswith(short):
        return False
    rest = full[len(short):]
    return not rest or (rest[0] == " " and rest.split()[0] not in OTHER_SCHOOL)


def match_game(names: list[str], day, games: list[dict]):
    """The one game on `day` between the two named teams, else None.

    Returns (game, {kalshi name: "home" or "away"}).
    """
    if len(names) != 2:
        return None
    found = []
    for game in games:
        if game["day"] != day:
            continue
        for home, away in (names, names[::-1]):
            if same_team(home, game["home_team"]) and same_team(away, game["away_team"]):
                found.append((game, {home: "home", away: "away"}))
    return found[0] if len(found) == 1 else None


def moneyline_prices(markets: list[dict], games: list[dict]) -> dict:
    """(game id, "home" or "away") -> price to buy that team to win."""
    events: dict[str, list[dict]] = {}
    for market in markets:
        events.setdefault(event_of(market), []).append(market)
    found = {}
    for group in events.values():
        names = [str(m.get("yes_sub_title") or "") for m in group]
        matched = match_game(names, game_date(group[0]), games)
        if not matched:
            continue
        game, sides = matched
        for market, name in zip(group, names):
            price, _ = prices(market)
            if price is not None:
                found[(game["id"], sides[name])] = price
    return found


def confidence_picks(games: list[dict], quotes: dict, now: datetime) -> list[dict]:
    """Upcoming saved picks at 80% confidence or more, with any Kalshi price."""
    picks = []
    for game in games:
        home = game["home_probability"]
        if home is None or game["tipoff"] <= now:
            continue
        side = "home" if home >= 0.5 else "away"
        chance = max(home, 1 - home)
        if chance < 0.80:
            continue
        price = quotes.get((game["id"], side))
        picks.append({
            "band": "90–100%" if chance >= 0.90 else "80–89%",
            "tipoff": game["tipoff"],
            "Tipoff (CT)": game["tipoff"].astimezone(CT).strftime("%b %d, %-I:%M %p"),
            "Game": f"{game['away_team']} at {game['home_team']}",
            "Pick": game[f"{side}_team"],
            "Confidence (%)": round(chance * 100, 1),
            "Price (¢)": None if price is None else round(price * 100),
            "American odds": american(price),
            "Chance minus price": None if price is None
            else round((chance - price) * 100, 1),
        })
    return sorted(picks, key=lambda p: p["tipoff"])


def high_confidence_page(load_games) -> None:
    st.title("🔒 High Confidence Picks")
    st.caption("Saved winner-v1.0 forecasts of 80% or more for games that have not "
               "started, with live Kalshi moneylines. Confidence is the model's "
               "estimate, not a guarantee. Prices exclude Kalshi's fees.")
    today_only = st.toggle("Today only", value=True, key="confidence_today")
    if st.button("🔄 Refresh odds", key="confidence_refresh"):
        cached_markets.clear()
    now = datetime.now(CT)
    try:
        games = db_games(load_games(now.date(), 14))
    except Exception:
        st.error("Couldn't load saved predictions from the database.")
        return
    try:
        quotes = moneyline_prices(cached_markets(MONEYLINE_SERIES), games)
    except (requests.RequestException, ValueError):
        st.warning("Could not load Kalshi prices; showing picks without them.")
        quotes = {}
    picks = confidence_picks(games, quotes, now)
    if today_only:
        picks = [p for p in picks if p["tipoff"].astimezone(CT).date() == now.date()]

    for band in ("90–100%", "80–89%"):
        st.subheader(f"{band} confidence")
        rows = [{k: v for k, v in p.items() if k not in ("band", "tipoff")}
                for p in picks if p["band"] == band]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        else:
            st.info("No upcoming picks in this range.")
    st.caption("A blank price means no contract is for sale or the teams could not "
               "be matched. 'Chance minus price' is in percentage points; a negative "
               "number means the price is higher than the model's chance.")


def winner_rows(markets: list[dict], games: list[dict], now: datetime) -> list[dict]:
    events: dict[str, list[dict]] = {}
    for market in markets:
        events.setdefault(event_of(market), []).append(market)
    rows = []
    for group in events.values():
        names = [str(m.get("yes_sub_title") or "") for m in group]
        day = game_date(group[0])
        matched = match_game(names, day, games)
        for market, name in zip(group, names):
            price, _ = prices(market)
            if price is None:
                continue
            chance, tip = None, None
            if matched:
                game, sides = matched
                tip = game["tipoff"]
                home = game["home_probability"]
                # Saved forecasts are pregame, so none is compared after tipoff.
                if home is not None and tip is not None and tip > now:
                    chance = home if sides[name] == "home" else 1 - home
            rows.append({
                "date": day,
                "Game": market.get("title") or " vs ".join(names),
                "Tipoff (CT)": tip.astimezone(CT).strftime("%b %d, %-I:%M %p") if tip else "—",
                "Team": name,
                "Price (¢)": round(price * 100),
                "American odds": american(price),
                "Model chance (%)": None if chance is None else round(chance * 100, 1),
                "Chance minus price": None if chance is None
                else round((chance - price) * 100, 1),
            })
    return rows


@st.cache_data(ttl=30, show_spinner=False)
def cached_markets(series: str) -> list[dict]:
    return fetch_markets(series)


def db_games(frame: pd.DataFrame) -> list[dict]:
    games = []
    for record in frame.to_dict("records"):
        tip = pd.to_datetime(record.get("start_time_utc"), utc=True, errors="coerce")
        if pd.isna(tip):
            continue
        probability = pd.to_numeric(record.get("home_win_probability"), errors="coerce")
        pick = str(record.get("predicted_winner_team_id"))
        valid = (pd.notna(probability) and 0 <= probability <= 1
                 and pick in (str(record["home_id"]), str(record["away_id"])))
        games.append({
            "id": str(record.get("game_id")),
            "day": tip.tz_convert(ET).date(), "tipoff": tip.to_pydatetime(),
            "home_team": record["home_team"], "away_team": record["away_team"],
            "home_probability": float(probability) if valid else None,
        })
    return games


def show(rows: list[dict], today_only: bool, search: str) -> None:
    today = datetime.now(CT).date()
    rows = [r for r in rows
            if r["date"] is not None
            and (r["date"] == today if today_only else r["date"] >= today)
            and search.lower() in f"{r['Game']} {r.get('Team', '')}".lower()]
    if not rows:
        st.info("No Kalshi prices for sale match this view right now.")
        return
    rows.sort(key=lambda r: (r["date"], r["Game"]))
    frame = pd.DataFrame(rows).rename(columns={"date": "Date"})
    st.dataframe(frame, hide_index=True, use_container_width=True)


def kalshi_odds_page(load_games) -> None:
    """`load_games(first_day, days)` returns schedule rows with saved forecasts."""
    st.title("💹 Kalshi Odds")
    st.caption("Live Kalshi moneylines for men's college basketball, cached up to 30 seconds. "
               "Only contracts for sale are shown. Prices exclude Kalshi's fees.")
    left, right = st.columns(2)
    today_only = left.toggle("Today only", value=True)
    search = right.text_input("Find a team")
    if st.button("🔄 Refresh odds"):
        cached_markets.clear()

    try:
        markets = cached_markets(MONEYLINE_SERIES)
    except (requests.RequestException, ValueError):
        st.error("Could not load Kalshi prices. Try again in a minute.")
        return
    try:
        games = db_games(load_games(datetime.now(CT).date(), 14))
    except Exception:  # odds are still useful without the database
        st.warning("Couldn't load saved predictions; showing prices only.")
        games = []
    show(winner_rows(markets, games, datetime.now(CT)), today_only, search)
    st.caption("'Model chance' is your saved winner-v1.0 forecast, made before tipoff. "
               "'Chance minus price' is in percentage points. Blank means no forecast, "
               "no confident team match, or the game has started. A big gap can mean "
               "the market knows something the model does not.")
