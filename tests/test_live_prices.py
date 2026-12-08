import unittest
from datetime import date
from src.live_prices import Quote, live_close, verify, report_close, feature_window
import pandas as pd

DAY=date(2026,12,7)

class PriceTests(unittest.TestCase):
    def test_reports(self):
        valid = "The BSE Sensex rose by 681.19 points to close at 84,478.13. The Nifty settled at 25,921.20."
        self.assertEqual(report_close(valid,DAY,DAY),84478.13)
        for text in ["Sensex gained while Nifty closed at 25,921.20.",
                     "Sensex touched a high of 84,505.04.",
                     "Yesterday the Sensex settled at 83,796.94.",
                     "The previous close for Sensex stood at 83,796.94.",
                     "Sensex could close at 85,000.00.", "Sensex futures settled at 84,500.",
                     "Sensex closed at 84,478.13. Sensex settled at 84,199.85.",
                     "Nifty settled at 25,921.20; Sensex rallied 681.19 points."]:
            self.assertIsNone(report_close(text,DAY,DAY),text)
        self.assertIsNone(report_close(valid,date(2026,12,8),DAY))

    def test_independence_and_conflict(self):
        def q(name,n,origin=None):
            return Quote(DAY,n,name,origin or name,"https://example.org")
        yahoo = q("Yahoo", 100)
        et = q("ET Markets", 105, "pti")
        mint = q("Livemint", 105.02)
        self.assertIsNone(verify(DAY,[yahoo,q("Livemint",100.04)]))
        override = verify(DAY,[yahoo,et,mint])
        self.assertAlmostEqual(override["Close"],105.01)
        self.assertIn("disagrees",override["evidence"])
        self.assertIsNone(verify(DAY,[yahoo,et,q("Livemint",105,"pti")]))
        self.assertAlmostEqual(verify(DAY,[et,mint])["Close"],105.01)
        self.assertIsNone(verify(DAY,[yahoo,et]))
        self.assertIsNone(verify(DAY,[yahoo]))

    def test_yahoo_provisional_and_any_report_veto(self):
        yahoo = Quote(DAY,100,"Yahoo","Yahoo","https://example.org/yahoo")
        def report(price, publisher):
            return Quote(DAY,price,publisher,publisher,"https://example.org/"+publisher)
        matching = report(100.05,"Livemint")
        self.assertEqual(live_close(DAY,[yahoo])["Close"],100)
        self.assertIn("Livemint",live_close(DAY,[yahoo,matching])["evidence"])
        self.assertIsNone(live_close(DAY,[yahoo,matching,report(99.949,"ET Markets")]))
        self.assertIsNone(live_close(DAY,[matching,report(100.05,"ET Markets")]))

    def test_gap(self):
        dates=pd.date_range("2026-01-01",periods=22).strftime("%Y-%m-%d")
        frame=pd.DataFrame({"Date":dates,"previous_session":["",*dates[:-1]],"Close":range(1,23)})
        self.assertEqual(len(feature_window(frame)),21)
        with self.assertRaises(ValueError):
            feature_window(frame.drop(5))
