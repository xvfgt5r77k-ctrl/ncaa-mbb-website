import unittest
from datetime import date, datetime, timezone

import kalshi_odds as k


def market(team, ask="0.6000"):
    return {"ticker": f"KXNCAAMBGAME-26DEC05KUKSU-{team[:3]}", "title": "A at B",
            "yes_sub_title": team, "yes_ask_dollars": ask, "yes_ask_size_fp": "5.00"}


GAME = {"day": date(2026, 12, 5), "home_team": "Kansas State Wildcats",
        "away_team": "Kansas Jayhawks", "home_probability": 0.3,
        "tipoff": datetime(2026, 12, 5, 23, tzinfo=timezone.utc)}


class KalshiOddsTests(unittest.TestCase):
    def test_team_names(self):
        self.assertTrue(k.same_team("Kansas", "Kansas Jayhawks"))
        self.assertFalse(k.same_team("Kansas", "Kansas State Wildcats"))
        self.assertTrue(k.same_team("Kansas St.", "Kansas State Wildcats"))
        self.assertTrue(k.same_team("St. John's", "St. John's Red Storm"))

    def test_prices_need_something_for_sale(self):
        self.assertEqual(k.prices(market("Kansas")), (0.6, None))
        self.assertEqual(k.prices({**market("Kansas"), "yes_ask_size_fp": "0"}),
                         (None, None))
        self.assertEqual(k.american(0.75), "-300")
        self.assertEqual(k.american(0.25), "+300")

    def test_high_confidence_picks(self):
        early = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        games = [{**GAME, "id": str(i), "home_probability": p}
                 for i, p in enumerate((0.1, 0.8, 0.79, 0.95, None))]
        picks = k.confidence_picks(games, {("0", "away"): 0.85}, early)
        self.assertEqual([p["band"] for p in picks], ["90–100%", "80–89%", "90–100%"])
        self.assertEqual(picks[0]["Pick"], "Kansas Jayhawks")
        self.assertEqual(picks[0]["Chance minus price"], 5.0)
        self.assertIsNone(picks[1]["Price (¢)"])
        late = datetime(2026, 12, 6, tzinfo=timezone.utc)
        self.assertEqual(k.confidence_picks(games, {}, late), [])

    def test_prices_are_matched_to_the_right_team(self):
        quotes = k.moneyline_prices(
            [market("Kansas"), market("Kansas St.", "0.4000")],
            [{**GAME, "id": "7"}])
        self.assertEqual(quotes, {("7", "away"): 0.6, ("7", "home"): 0.4})

    def test_model_comparison_only_before_tipoff(self):
        markets = [market("Kansas"), market("Kansas St.")]
        early = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        rows = k.winner_rows(markets, [GAME], early)
        self.assertEqual(rows[0]["Model chance (%)"], 70.0)
        self.assertEqual(rows[0]["Chance minus price"], 10.0)
        late = datetime(2026, 12, 6, tzinfo=timezone.utc)
        self.assertIsNone(k.winner_rows(markets, [GAME], late)[0]["Model chance (%)"])


if __name__ == "__main__":
    unittest.main()
