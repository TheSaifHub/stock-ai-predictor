import csv
import io
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from fastapi import HTTPException
from api import ledger
from src.live_ledger import FIELDS, VERSION


def fixture(count):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, FIELDS)
    writer.writeheader()
    for i in range(count):
        day = date(2026, 1, 1) + timedelta(days=i)
        writer.writerow(dict(event="prediction", data_as_of=day, model_version=VERSION,
                             probability_up=.75 if i % 2 else .25, base_rate=.55, close_T=100))
        writer.writerow(dict(event="resolution", data_as_of=day, target_session=day + timedelta(days=1),
                             outcome="up" if i % 2 else "down"))
    return stream.getvalue()


class EvaluationTests(unittest.TestCase):
    def test_void_excluded_from_thresholds_and_scores(self):
        from src.live_ledger import void_event
        for count in (60, 61, 250, 251):
            stream = io.StringIO()
            stream.write(fixture(count))
            anchor = date(2026, 1, 1) + timedelta(days=count-1)
            csv.DictWriter(stream, FIELDS).writerow(void_event(str(anchor), "", 100, 101))
            summary = ledger.summarize(stream.getvalue())
            expected = ledger.summarize(fixture(count-1))
            self.assertEqual(summary["voided"], 1)
            for field in ("resolved", "metrics", "headline"):
                self.assertEqual(summary[field], expected[field])

    def test_thresholds_and_metrics(self):
        self.assertIsNone(ledger.summarize(fixture(59))["metrics"])
        result = ledger.summarize(fixture(60))
        self.assertIsNone(result["headline"])
        m = result["metrics"]
        self.assertEqual([m["auc"], m["accuracy"], m["baseline_accuracy"]], [1, 1, .5])
        self.assertEqual(m["auc_ci_95"], [1, 1])
        self.assertAlmostEqual(m["brier_skill"], 1 - .0625 / .2525)

    def test_headline_locked(self):
        self.assertIsNone(ledger.summarize(fixture(249))["headline"])
        first = ledger.summarize(fixture(250))
        later = ledger.summarize(fixture(251))
        self.assertEqual(first["metrics"], later["headline"])
        self.assertNotEqual(later["metrics"], later["headline"])

    def test_ties_and_single_class(self):
        self.assertEqual(ledger.metrics([(i % 2, .5, .55) for i in range(60)])["auc"], .5)
        single = ledger.metrics([(1, .6, .55)] * 60)
        self.assertIsNone(single["auc"])
        self.assertIsNone(single["auc_ci_95"])

    def test_empty_cache_and_failure(self):
        with patch.object(ledger, "_expires", 0), patch.object(ledger, "_cached", None):
            with patch.object(ledger, "urlopen", side_effect=OSError):
                with self.assertRaises(HTTPException) as error:
                    ledger.ledger()
                self.assertEqual(error.exception.status_code, 503)
            absent = ledger.HTTPError("ledger-v2.csv",404,"absent",{},None)
            with patch.object(ledger, "urlopen", side_effect=[io.BytesIO(fixture(0).encode()),absent,absent]) as fetch:
                self.assertEqual(ledger.ledger()["resolved"], 0)
                self.assertEqual(ledger.ledger()["days_tracked"], 0)
                self.assertEqual(fetch.call_count,3)
