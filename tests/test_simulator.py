import unittest
from datetime import date

import pandas as pd

import simulator as s


class SimulatorTests(unittest.TestCase):
    def test_profit_includes_fee(self):
        self.assertEqual(s.profit(0.8, False), -10)
        self.assertAlmostEqual(s.profit(0.8, True), 10 / 0.8112 - 10)

    def test_price_comes_from_before_tipoff(self):
        candles = [{"end_period_ts": 100, "yes_ask": {"close_dollars": "0.8000"}},
                   {"end_period_ts": 200, "yes_ask": {"close": "0.8500"}},
                   {"end_period_ts": 300, "yes_ask": {"close_dollars": "0.9900"}}]
        self.assertEqual(s.last_ask(candles, 250), 0.85)
        self.assertIsNone(s.last_ask(candles, 50))

    def test_grading_and_matching_the_away_pick(self):
        frame = pd.DataFrame([{
            "game_id": "1", "start_time_utc": "2026-11-20T23:00:00Z",
            "home_win_probability": 0.08, "pick_id": "2", "home_id": "1",
            "away_id": "2", "home_score": 60, "away_score": 70,
            "home_team": "Elon Phoenix", "away_team": "Duke Blue Devils"}])
        picks = s.graded_picks(frame)
        self.assertEqual((picks[0]["band"], picks[0]["won"]), ("90–100%", True))
        markets = [{"ticker": f"KXNCAAMBGAME-26NOV20DUKEELON-{t}", "yes_sub_title": n}
                   for t, n in (("DUKE", "Duke"), ("ELON", "Elon"))]
        self.assertEqual(s.pick_tickers(markets, picks),
                         {"1": "KXNCAAMBGAME-26NOV20DUKEELON-DUKE"})

    def test_edge_groups(self):
        cases = ((0.85, 0.86, "Below 0"), (0.85, 0.85, "0 to 5"),
                 (0.85, 0.80, "5 to 10"), (0.90, 0.80, "10 and up"))
        for chance, price, label in cases:
            self.assertEqual(s.edge_band(chance, price), label)

    def test_running_totals(self):
        bets = pd.DataFrame({"day": [date(2026, 11, 1), date(2026, 11, 2)],
                             "band": ["80–89%", "90–100%"], "profit": [2.0, -10.0]})
        totals = s.running_totals(bets)
        last = totals[totals["Date"] == totals["Date"].max()]
        self.assertEqual(dict(zip(last["Range"], last["Profit ($)"])),
                         {"80–89%": 2.0, "90–100%": -10.0})


if __name__ == "__main__":
    unittest.main()
