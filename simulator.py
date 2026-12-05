"""$10 flat-bet simulation of saved high-confidence picks at real Kalshi prices.

Read-only: nothing here places a bet or writes to the database.
"""
from __future__ import annotations

import time

import pandas as pd
import requests
import streamlit as st

import kalshi_odds as k

STAKE = 10.0
BANDS = ("80–89%", "90–100%")
# Chance minus price, in percentage points: (label, lowest value in the group)
EDGE_BANDS = (("Below 0", float("-inf")), ("0 to 5", 0), ("5 to 10", 5),
              ("10 and up", 10))
LOOKBACK = 24 * 3600  # how far before tipoff a price may come from

PICKS_SQL = """
SELECT g.game_id::text AS game_id, g.start_time_utc::text AS start_time_utc,
       f.home_win_probability, f.predicted_winner_team_id::text AS pick_id,
       f.home_team_id::text AS home_id, f.away_team_id::text AS away_id,
       g.home_score, g.away_score,
       ht.name AS home_team, at.name AS away_team
FROM public.mbb_winner_forecasts f
JOIN public.games g ON g.game_id::text = f.game_id
JOIN public.teams ht ON ht.team_id = g.home_team_id
JOIN public.teams at ON at.team_id = g.away_team_id
WHERE f.model_version = %s AND g.season = %s AND g.completed = 1
  AND g.home_score IS NOT NULL AND g.away_score IS NOT NULL
  AND g.home_score <> g.away_score
  AND NOT ((g.home_score=0 AND g.away_score=2) OR (g.home_score=2 AND g.away_score=0))
  AND f.created_at < f.tipoff_utc
  AND GREATEST(f.home_win_probability, 1 - f.home_win_probability) >= 0.80
ORDER BY f.tipoff_utc, f.game_id
"""


def get_json(path: str, **params) -> dict:
    for attempt in range(4):
        response = requests.get(f"{k.BASE}{path}", params=params, timeout=15)
        if response.status_code != 429:
            break
        time.sleep(attempt + 1)
    response.raise_for_status()
    return response.json()


def paged_markets(path: str, **params) -> list[dict]:
    rows, cursor = [], ""
    for _ in range(50):
        data = get_json(path, limit=1000, cursor=cursor, **params)
        rows += data.get("markets") or []
        cursor = data.get("cursor")
        if not cursor:
            break
    return rows


@st.cache_data(ttl=1800, show_spinner=False)
def past_markets() -> list[dict]:
    """Finished moneyline markets. Kalshi moves older ones to /historical."""
    series = k.MONEYLINE_SERIES
    recent = paged_markets("/markets", series_ticker=series, status="settled")
    older = paged_markets("/historical/markets", series_ticker=series)
    return list({m["ticker"]: m for m in older + recent}.values())


def last_ask(candles: list[dict], tipoff_ts: int) -> float | None:
    """The newest Yes asking price from a candle that ended by tipoff."""
    for candle in sorted(candles, key=lambda c: c.get("end_period_ts", 0), reverse=True):
        if candle.get("end_period_ts", 0) > tipoff_ts:
            continue
        ask = candle.get("yes_ask") or {}
        price = k.number(ask.get("close_dollars") or ask.get("close"))
        if 0 < price < 1:
            return price
    return None


@st.cache_data(ttl=None, show_spinner=False)
def pregame_price(ticker: str, tipoff_ts: int) -> float | None:
    window = {"start_ts": tipoff_ts - LOOKBACK, "end_ts": tipoff_ts,
              "period_interval": 60}
    candles = []
    try:
        candles = get_json(f"/series/{k.MONEYLINE_SERIES}/markets/{ticker}/candlesticks",
                           **window).get("candlesticks") or []
    except requests.HTTPError as error:
        if error.response.status_code != 404:
            raise
    if not candles:
        candles = get_json(f"/historical/markets/{ticker}/candlesticks",
                           **window).get("candlesticks") or []
    return last_ask(candles, tipoff_ts)


def graded_picks(frame: pd.DataFrame) -> list[dict]:
    picks = []
    for record in frame.to_dict("records"):
        tip = pd.to_datetime(record["start_time_utc"], utc=True, errors="coerce")
        if pd.isna(tip):
            continue
        home = float(record["home_win_probability"])
        side = "home" if str(record["pick_id"]) == record["home_id"] else "away"
        chance = home if side == "home" else 1 - home
        if chance < 0.80:
            continue
        home_won = float(record["home_score"]) > float(record["away_score"])
        picks.append({
            "id": record["game_id"], "day": tip.tz_convert(k.ET).date(),
            "tipoff": tip.to_pydatetime(), "side": side,
            "home_team": record["home_team"], "away_team": record["away_team"],
            "band": "90–100%" if chance >= 0.90 else "80–89%",
            "chance": chance, "won": home_won == (side == "home"),
        })
    return picks


def pick_tickers(markets: list[dict], picks: list[dict]) -> dict:
    """game id -> the Kalshi market for the picked team."""
    events: dict[str, list[dict]] = {}
    for market in markets:
        events.setdefault(k.event_of(market), []).append(market)
    by_id = {p["id"]: p for p in picks}
    found = {}
    for group in events.values():
        names = [str(m.get("yes_sub_title") or "") for m in group]
        matched = k.match_game(names, k.game_date(group[0]), picks)
        if not matched:
            continue
        game, sides = matched
        for market, name in zip(group, names):
            if sides[name] == by_id[game["id"]]["side"]:
                found[game["id"]] = market["ticker"]
    return found


def profit(price: float, won: bool) -> float:
    """Result of $10, fees included, buying fractions of a contract if needed."""
    cost = price + 0.07 * price * (1 - price)  # estimated Kalshi fee
    return STAKE / cost - STAKE if won else -STAKE


def simulate(load_picks) -> tuple[pd.DataFrame, int, int]:
    """(bets, picks with no Kalshi price, picks that failed to load)."""
    picks = graded_picks(load_picks())
    if not picks:
        return pd.DataFrame(), 0, 0
    tickers = pick_tickers(past_markets(), picks)
    bets, no_price, failed = [], 0, 0
    progress = st.progress(0.0, text="Getting past Kalshi prices...")
    for number, pick in enumerate(picks, 1):
        progress.progress(number / len(picks), text="Getting past Kalshi prices...")
        ticker = tickers.get(pick["id"])
        try:
            price = (pregame_price(ticker, int(pick["tipoff"].timestamp()))
                     if ticker else None)
        except (requests.RequestException, ValueError):
            failed += 1
            continue
        if price is None:
            no_price += 1
            continue
        bets.append({**pick, "price": price, "profit": profit(price, pick["won"])})
    progress.empty()
    return pd.DataFrame(bets), no_price, failed


def run(load_picks):
    st.caption("Pretend $10 bets on every saved winner-v1.0 pick of 80% or more for "
               "finished games this season, bought at Kalshi's last hourly asking price "
               "before tipoff (up to 24 hours before), with estimated fees. It assumes "
               "that price and amount were available. No real money is involved.")
    try:
        bets, no_price, failed = simulate(load_picks)
    except Exception:
        st.error("Couldn't load the picks or Kalshi's past markets. Try again in a minute.")
        return None
    if failed:
        st.warning(f"{failed} picks failed to load, so totals are incomplete. "
                   "Refresh the page to retry them.")
    if no_price:
        st.caption(f"{no_price} finished picks are left out: no matching Kalshi "
                   "market or no pregame price.")
    if bets.empty:
        st.info("No finished picks with a Kalshi price yet.")
        return None
    return bets


def simulator_page(load_picks) -> None:
    st.title("🧪 $10 Simulator")
    bets = run(load_picks)
    if bets is None:
        return
    for band in (*BANDS, "Both"):
        group = bets if band == "Both" else bets[bets["band"] == band]
        st.subheader("Both ranges" if band == "Both" else f"{band} confidence")
        if group.empty:
            st.info("No finished bets in this range.")
            continue
        total, staked = group["profit"].sum(), STAKE * len(group)
        a, b, c, d = st.columns(4)
        a.metric("Record", f"{int(group['won'].sum())}–{int((~group['won']).sum())}")
        b.metric("Staked", f"${staked:,.0f}")
        c.metric("Profit / loss", f"{'-' if total < 0 else '+'}${abs(total):,.2f}")
        d.metric("Return", f"{total / staked:+.1%}")
    st.subheader("Every bet")
    newest = bets.sort_values("tipoff", ascending=False)
    st.dataframe(pd.DataFrame({
        "Date": newest["day"],
        "Range": newest["band"],
        "Pick": [r.home_team if r.side == "home" else r.away_team
                 for r in newest.itertuples()],
        "Opponent": [r.away_team if r.side == "home" else r.home_team
                     for r in newest.itertuples()],
        "Confidence (%)": (newest["chance"] * 100).round(1),
        "Price (¢)": (newest["price"] * 100).round(),
        "Result": newest["won"].map({True: "Won", False: "Lost"}),
        "Profit / loss ($)": newest["profit"].round(2),
    }), hide_index=True, use_container_width=True)


def edge_band(chance: float, price: float) -> str:
    points = round((chance - price) * 100, 1)
    return [label for label, lowest in EDGE_BANDS if points >= lowest][-1]


def running_totals(bets: pd.DataFrame, column: str = "band",
                   groups: tuple = BANDS) -> pd.DataFrame:
    """End-of-day cumulative profit for each group, starting from $0."""
    daily = (bets.pivot_table(index="day", columns=column, values="profit",
                              aggfunc="sum")
             .reindex(columns=list(groups)).fillna(0.0))
    daily.index = pd.to_datetime(daily.index)
    daily.loc[daily.index.min() - pd.Timedelta(days=1)] = 0.0
    totals = daily.sort_index().cumsum()
    totals.index.name = "Date"
    return totals.reset_index().melt("Date", var_name="Range", value_name="Profit ($)")


def profit_graph_page(load_picks) -> None:
    import altair as alt

    st.title("📈 Profit Graph")
    bets = run(load_picks)
    if bets is None:
        return
    chart = (alt.Chart(running_totals(bets)).mark_line(point=True)
             .encode(x=alt.X("Date:T", title="Game date"),
                     y=alt.Y("Profit ($):Q", title="Running profit / loss",
                             axis=alt.Axis(format="$,.0f")),
                     color=alt.Color("Range:N", title="Confidence"),
                     tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Range:N"),
                              alt.Tooltip("Profit ($):Q", format="$,.2f")])
             .properties(height=380))
    st.altair_chart(chart, use_container_width=True)


def edge_profit_page(load_picks) -> None:
    """The same 80%+ picks, grouped by chance minus price."""
    import altair as alt

    st.title("🎯 Edge Profit")
    st.caption("High confidence picks (80% or more) grouped by chance minus price, "
               "in percentage points, at the price before tipoff. Each group includes "
               "its lower number but not its upper one. Fees are not part of the "
               "grouping but are included in profit.")
    bets = run(load_picks)
    if bets is None:
        return
    bets = bets.assign(edge=[edge_band(c, p) for c, p in
                             zip(bets["chance"], bets["price"])])
    labels = tuple(label for label, _ in EDGE_BANDS)

    rows = []
    for label in labels:
        group = bets[bets["edge"] == label]
        total = group["profit"].sum()
        wins = int(group["won"].sum()) if len(group) else 0
        rows.append({
            "Chance minus price": label,
            "Bets": len(group),
            "Record": f"{wins}–{len(group) - wins}",
            "Staked ($)": STAKE * len(group),
            "Profit / loss ($)": round(total, 2),
            "Return (%)": round(100 * total / (STAKE * len(group)), 1)
            if len(group) else None,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # Only groups that have bets get a line.
    present = tuple(label for label in labels if (bets["edge"] == label).any())
    totals = running_totals(bets, "edge", present)
    chart = (alt.Chart(totals).mark_line(point=True)
             .encode(x=alt.X("Date:T", title="Game date"),
                     y=alt.Y("Profit ($):Q", title="Running profit / loss",
                             axis=alt.Axis(format="$,.0f")),
                     color=alt.Color("Range:N", title="Chance minus price",
                                     sort=list(present)),
                     tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Range:N"),
                              alt.Tooltip("Profit ($):Q", format="$,.2f")])
             .properties(height=380))
    st.altair_chart(chart, use_container_width=True)
