"""Offline replays of selected closes and hypothetical follow-up bars."""
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import wave_tracker as tracker
from waves.analysis import analyse
from waves.projection import project

CONFIG = json.loads(tracker.CONFIG.read_text(encoding="utf-8"))
QQQ = {
    "2026-10-06": 759.66, "2026-11-05": 647.05, "2026-11-11": 690.38,
    "2026-11-20": 608.45, "2026-11-23": 651.03, "2026-12-03": 672.16,
    "2026-12-15": 626.53, "2026-12-16": 638.94,
}
BTC = {
    "2025-10-06": 124752.53, "2026-06-30": 58558.86, "2026-09-21": 86602.91,
    "2026-12-03": 52760.89, "2026-12-05": 43018.34, "2026-12-09": 50420.13,
    "2026-12-15": 44234.39,
}


def closes(points):
    return pd.Series(list(points.values()), index=pd.to_datetime(list(points)), dtype=float)


def readout(asset, points):
    cfg, series = CONFIG[asset], closes(points)
    state = tracker.evaluate(series, cfg)
    return state, json.dumps(analyse(series, state, cfg), ensure_ascii=False)


class TestAnalysis(unittest.TestCase):
    def test_qqq_inner_legs_and_giveback(self):
        state, text = readout("QQQ", QQQ)
        self.assertEqual(state["leg"], "A")
        for item in ("38.5%", "72.8%", "2026-11-23", "52.1%", "5.01%", "690.38", "577.77"):
            self.assertIn(item, text)
        self.assertNotIn("已低于门槛", text)

    def test_btc_latched_turn_and_fallback(self):
        state, text = readout("BTC", BTC)
        self.assertEqual(state["state"], "turned")
        for item in ("83.6%", "2.83%", "已低于门槛", "6%", "暂用 B 浪顶", "86,602.91", "40,651.42"):
            self.assertIn(item, text)

    def test_lower_low_resets_turn_and_changes_confirmation(self):
        state, text = readout("BTC", {**BTC, "2026-12-16": 41000})
        self.assertEqual(state["state"], "running")
        self.assertEqual(state["confirm_level"], 50420.13)
        self.assertIn("站上 50,420.13", text)
        self.assertNotIn("已回吐", text)

    def test_confirmation_requires_strict_break_then_reverses_direction(self):
        self.assertEqual(readout("QQQ", {**QQQ, "2026-12-17": 690.38})[0]["leg"], "A")
        state, text = readout("QQQ", {**QQQ, "2026-12-17": 697, "2026-12-18": 650})
        self.assertEqual(state["leg"], "B")
        # B starts at the A low, so its last internal dip is already 626.53.
        self.assertEqual(state["confirm_date"], "2026-12-15")
        for item in ("B 浪高点待确认", "收盘跌破 626.53", "收盘站上 697.00", "转入 C 浪"):
            self.assertIn(item, text)

    def test_a_without_counter_swing_and_invalid_count(self):
        points = {"2026-10-06": 759.66, "2026-11-20": 608.45, "2026-11-23": 630}
        _, text = readout("QQQ", points)
        self.assertIn("尚无独立", text)
        self.assertNotIn("转入 B 浪", text)
        _, text = readout("QQQ", {**points, "2026-11-24": 770})
        self.assertIn("复核", text)
        self.assertNotIn("怎样确认换浪", text)

    def test_finished_c_no_longer_projects(self):
        state, text = readout("BTC", {**BTC, "2026-12-16": 87000})
        self.assertEqual(state["state"], "done")
        self.assertIn("2026-12-16 收盘后确认", text)
        self.assertNotIn("40,651", text)

    def test_page_uses_closed_bars_even_if_live_price_changes_leg(self):
        def fetch(ticker, start):
            is_q = ticker == "QQQ"
            series = closes({**(QQQ if is_q else BTC), "2026-12-17": 705 if is_q else 40000})
            return series, {"provisional": True, "price": series.iloc[-1], "source": ticker}

        with TemporaryDirectory() as tmp, patch.object(tracker, "fetch_daily", fetch), \
                patch.object(tracker, "overnight_estimate", side_effect=lambda s, info, proxy: (s, info)), \
                patch.object(tracker, "wave_tree", return_value=[]):
            out = Path(tmp)
            with patch("builtins.print"):
                tracker.run_once(out, send=False)
            html = (out / "index.html").read_text(encoding="utf-8")
            raw = json.loads(re.search(r'id="series" type="application/json">(.*?)</script>', html).group(1))
            self.assertEqual(raw["QQQ"]["status"]["leg"], "B")
            self.assertEqual(raw["BTC"]["status"]["state"], "running")
            for asset, points in (("QQQ", QQQ), ("BTC", BTC)):
                series = closes(points)
                state = tracker.evaluate(series, CONFIG[asset])
                self.assertEqual(raw[asset]["final"]["analysis"], analyse(series, state, CONFIG[asset]))
                self.assertEqual(raw[asset]["final"]["projection"], project(series, state, CONFIG[asset]))
                self.assertTrue(raw[asset]["timing"]["eps"])
            recorded = (out / "wave_state.json").read_text(encoding="utf-8")
            self.assertNotIn('"analysis"', recorded)
            self.assertNotIn('"projection"', recorded)
            self.assertIn('id="reading-sections"', html)
            self.assertIn('id="forecast-chart"', html)
