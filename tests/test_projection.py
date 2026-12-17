"""Replay a few settled pivots through the real wave counter and scenario builder."""
import json
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import wave_tracker as tracker
from waves.projection import project


CONFIG = json.loads(tracker.CONFIG.read_text(encoding="utf-8"))
QQQ = {
    "2026-10-06": 759.66, "2026-11-05": 647.05, "2026-11-11": 690.38,
    "2026-11-20": 608.45, "2026-11-23": 651.03, "2026-12-03": 672.16,
    "2026-12-15": 626.53, "2026-12-16": 638.94,
}
BTC = {
    "2024-09-06": 53948.75, "2025-10-06": 124752.53, "2026-06-30": 58558.86,
    "2026-09-21": 86602.91, "2026-12-03": 52760.89, "2026-12-05": 43018.34,
    "2026-12-09": 50420.13, "2026-12-15": 44234.39,
}


def forecast(asset, points, live=None):
    cfg = CONFIG[asset]
    series = pd.Series(points, dtype=float)
    series.index = pd.to_datetime(series.index)
    state = tracker.evaluate(series, cfg)
    if live is not None:
        series.loc[series.index[-1] + pd.Timedelta(days=1)] = live
    return project(series, state, cfg)


def replay(asset, points):
    result = forecast(asset, points)
    return result["rule"], {route["key"]: route for route in result["routes"]}


class TestProjection(unittest.TestCase):
    def test_qqq_confirmation_and_conditional_b_retracement(self):
        rule, routes = replay("QQQ", QQQ)
        self.assertIn("站上 690.38", rule)
        self.assertEqual(routes["up"]["steps"][0], 672.16)
        self.assertEqual(routes["up"]["steps"][-1], 701.90)
        self.assertEqual(routes["down"]["steps"][-1], 577.77)
        self.assertEqual(routes["range"]["band"], [608.45, 672.16])

    def test_btc_previous_fourth_wave_is_not_the_confirmation(self):
        rule, routes = replay("BTC", BTC)
        self.assertIn("站上 86,602.91", rule)
        self.assertEqual(routes["up"]["steps"][0], 50420.13)
        self.assertEqual(routes["up"]["steps"][-1], 53948.75)
        self.assertEqual(routes["down"]["steps"][-1], 40651.42)

    def test_lower_low_replaces_confirmation_and_resets_range(self):
        rule, routes = replay("BTC", {**BTC, "2026-12-16": 41000})
        self.assertIn("站上 50,420.13", rule)
        self.assertNotIn("range", routes)
        self.assertEqual(routes["up"]["steps"][-1], 50420.13)

    def test_b_wave_continues_up_and_confirms_down(self):
        rule, routes = replay("QQQ", {**QQQ, "2026-12-17": 697, "2026-12-18": 650})
        self.assertIn("跌破 626.53", rule)
        self.assertEqual(routes["up"]["steps"][-1], 701.90)
        self.assertEqual(routes["down"]["steps"][-1], 626.53)

    def test_done_and_invalid_counts_disable_all_routes(self):
        done = forecast("BTC", {**BTC, "2026-12-16": 87000})
        invalid = forecast("QQQ", {"2026-10-06": 759.66, "2026-11-20": 610, "2026-12-16": 770})
        for result in (done, invalid):
            self.assertFalse(result["routes"])
            self.assertNotIn("schedule", result)

    def test_initial_a_rebound_does_not_project_through_the_impulse_top(self):
        rule, routes = replay("QQQ", {"2026-10-06": 759.66, "2026-10-07": 750})
        self.assertIn("尚无独立确认线", rule)
        self.assertLess(max(routes["up"]["steps"]), 759.66)

    def test_unsettled_prices_cannot_change_the_projection(self):
        for asset, points, live in (("QQQ", QQQ, 710), ("BTC", BTC, 39000)):
            with self.subTest(asset=asset):
                self.assertEqual(forecast(asset, points, live), forecast(asset, points))

    def test_checkpoint_dates_and_prices_across_year_end(self):
        # QQQ skips Christmas, New Year and MLK Day. BTC includes Sundays.
        cases = [
            ("QQQ", QQQ, "sessions", ["2026-12-23", "2026-12-29", "2027-01-06", "2027-01-19"]),
            ("BTC", BTC, "days", ["2026-12-20", "2026-12-23", "2026-12-28", "2027-01-05"]),
        ]
        for asset, values, unit, dates in cases:
            with self.subTest(asset=asset):
                result = forecast(asset, values)
                self.assertEqual(result["schedule"]["unit"], unit)
                self.assertEqual(result["schedule"]["end"], dates[-1])
                checkpoints = list(zip([5, 8, 13, 21], dates))
                for route in result["routes"]:
                    points = route["points"]
                    self.assertEqual([p["price"] for p in points], route["steps"])
                    self.assertEqual([(p["bar"], p["date"]) for p in points], checkpoints[-len(points):])

    def test_next_close_rolls_schedule_but_not_wave_dates(self):
        # Fill all QQQ sessions in the historical leg, excluding Thanksgiving.
        days = pd.bdate_range("2026-10-06", "2026-12-16").drop(pd.Timestamp("2026-11-26"))
        prices = pd.Series(QQQ)
        prices.index = pd.to_datetime(prices.index)
        prices = prices.reindex(days).ffill()
        original = forecast("QQQ", prices)
        prices.loc[pd.Timestamp("2026-12-17")] = 640
        updated = forecast("QQQ", prices)
        self.assertEqual(updated["schedule"]["end"], "2027-01-20")
        band = next(r for r in updated["routes"] if r["key"] == "range")
        self.assertEqual(band["points"][0]["date"], "2026-12-24")  # shortened session
        for result in (original, updated):
            # Exclude expired c=a and the whole-correction reference on Jan 19.
            self.assertEqual([m["date"] for m in result["schedule"]["marks"]], ["2027-01-05"])
        self.assertEqual([m["date"] for m in forecast("BTC", BTC)["schedule"]["marks"]], ["2027-01-01"])

    def test_no_extrapolation_past_the_last_target(self):
        low = {**BTC, "2026-12-16": 40000}
        self.assertNotIn("down", replay("BTC", low)[1])
        _, routes = replay("BTC", {**low, "2026-12-17": 42000})
        self.assertEqual(routes["down"]["steps"], [40000])
        self.assertEqual(routes["down"]["points"], [{"bar": 21, "date": "2027-01-07", "price": 40000}])
        self.assertEqual(routes["range"]["band"], [40000, 42000])
