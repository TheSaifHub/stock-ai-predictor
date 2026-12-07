import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import live_ledger as ledger


class WriterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ledger.csv"
        index = pd.bdate_range("2026-01-01", periods=25)
        self.bars = pd.DataFrame({name: np.arange(100., 125.) for name in
                                  ("Open", "High", "Low", "Close")}, index=index)

    def issue(self, bars, hour=19):
        stamp = datetime.combine(bars.index[-1].date(), datetime.min.time(), ledger.IST)
        return ledger.append_session(self.path, bars, stamp.replace(hour=hour))

    def test_duplicate_and_first_newer_bar_after_missed_job(self):
        self.issue(self.bars.iloc[:-3])
        original = self.path.read_bytes()
        self.assertEqual(self.issue(self.bars.iloc[:-3]), [])
        revised = self.bars.copy()
        revised.iloc[-4, :] = 140.
        resolution, prediction = self.issue(revised)
        self.assertEqual(resolution["target_session"], str(self.bars.index[-3].date()))
        self.assertAlmostEqual(resolution["return"], 122/121 - 1)
        self.assertTrue(self.path.read_bytes().startswith(original))
        self.assertEqual(prediction["data_as_of"], str(self.bars.index[-1].date()))
        self.assertEqual(len(ledger.read_events(self.path.read_text())[1]), 1)

    def test_cutoffs(self):
        day = self.bars.index[-1].date()
        for offset, hour, minute in [(0, 18, 29), (1, 9, 15), (3, 18, 30)]:
            now = datetime.combine(day, ledger.time(hour, minute), ledger.IST) + ledger.timedelta(days=offset)
            self.assertEqual(ledger.append_session(self.path, self.bars, now), [])
        self.assertFalse(self.path.exists())
        before_open = datetime.combine(day + ledger.timedelta(days=1), ledger.time(9, 14), ledger.IST)
        self.assertEqual(len(ledger.append_session(self.path, self.bars, before_open)), 1)

    def test_stale_fetch(self):
        with patch.object(ledger, "market_data", return_value=(self.bars, True)):
            self.assertEqual(ledger.run(self.path), [])
        self.assertFalse(self.path.exists())

    def test_missing_overlap_and_invalid_bar_do_not_append(self):
        self.issue(self.bars.iloc[:21])
        original = self.path.read_bytes()
        later = self.bars.copy()
        later.index = later.index + pd.Timedelta(days=100)
        with self.assertRaises(KeyError):
            self.issue(later)
        later.iloc[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            self.issue(later)
        self.assertEqual(self.path.read_bytes(), original)
