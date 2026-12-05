import unittest

import live_scores as live

PAYLOAD = {"events": [{"id": "9", "competitions": [{
    "status": {"type": {"state": "in", "completed": False,
                        "shortDetail": "10:23 - 2nd"}},
    "competitors": [
        {"homeAway": "home", "score": "41", "team": {"id": "1"}},
        {"homeAway": "away", "score": "38", "team": {"id": "2"}}]}]}]}
GAME = {"game_id": "9", "home_id": "1", "away_id": "2", "completed": 0,
        "home_score": None, "away_score": None, "status_detail": "Scheduled"}


class LiveScoreTests(unittest.TestCase):
    def test_live_score_replaces_database_score(self):
        game, state = live.apply_live(GAME, live.parse_scoreboard(PAYLOAD))
        self.assertEqual((game["away_score"], game["home_score"]), (38, 41))
        self.assertEqual((game["status_detail"], state["state"]), ("10:23 - 2nd", "in"))

    def test_mismatched_teams_are_ignored(self):
        game, state = live.apply_live({**GAME, "home_id": "5"},
                                      live.parse_scoreboard(PAYLOAD))
        self.assertIsNone(state)
        self.assertIsNone(game["home_score"])

    def test_bad_payload_is_skipped(self):
        self.assertEqual(live.parse_scoreboard({"events": [{"id": "1"}]}), {})


if __name__ == "__main__":
    unittest.main()
