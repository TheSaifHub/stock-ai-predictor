import csv
import io
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import forward_test as forward
from src import live_ledger as ledger
from src.live_prices import Quote


class WriterTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.frame=pd.read_csv(forward.STORE,keep_default_na=False).tail(22)
        self.day=self.frame.iloc[-1].Date
        self.now=datetime(2026,12,8,10,tzinfo=ledger.IST)
        self.news={"sources":[],"sentiment_mean":None,"count":None}

    def legacy(self,day,price):
        stream=io.StringIO()
        writer=csv.DictWriter(stream,ledger.FIELDS)
        writer.writeheader()
        writer.writerow(dict(event="prediction",data_as_of=day,model_version=ledger.VERSION,
                             close_T=price,probability_up=.54,base_rate=.53))
        return stream.getvalue()

    def test_audited_correction_without_successor(self):
        old=self.legacy("2026-12-07",84199.8515625)
        path=self.root/"ledger.csv"
        path.write_bytes(old.encode())
        with patch.object(forward,"fetch_reports",return_value=[]),patch.object(forward,"collect",return_value=[]):
            void,=ledger.run(path)
            self.assertEqual(void["event"],"void")
            self.assertEqual(void["verified_close"],84478.13)
            self.assertIn("Business Standard",void["verification_sources"])
            self.assertEqual(ledger.run(path),[])
        self.assertEqual(path.read_bytes(),old.encode())
        self.assertEqual(path.read_text().splitlines(),old.splitlines())

    def test_changing_bar_writes_nothing(self):
        day=date(2026,12,7)
        def quotes(value):
            return [Quote(day,value,s,s,"https://example.org") for s in ("A","B")]
        (self.root/"ledger.csv").write_bytes(self.legacy("2026-12-07",84199.8515625).encode())
        with patch.object(forward,"fetch_reports",return_value=[]),patch.object(forward,"collect",
                side_effect=[quotes(100),quotes(101)]) as fetch,patch.object(forward,"sleep") as wait:
            self.assertEqual(forward.run(self.root),[])
            self.assertEqual(fetch.call_count,2)
            wait.assert_called_once_with(120)
        self.assertFalse((self.root/"ledger-v2.csv").exists())

    def test_missing_sources_writes_no_prediction(self):
        with patch.object(forward,"fetch_reports",return_value=[]),patch.object(forward,"collect",return_value=[]):
            self.assertEqual(forward.run(self.root),[])
        self.assertFalse((self.root/"ledger-v2.csv").exists())

    def test_first_successor_after_missed_runs_and_stored_denominator(self):
        anchor=self.frame.iloc[-4]
        successor=self.frame.iloc[-3]
        quotes=[]
        for row in (anchor,successor):
            quotes.extend(Quote(date.fromisoformat(row.Date),row.Close,s,s,"https://example.org") for s in ("A","B"))
        price=anchor.Close+.01
        resolution,=forward.make_events(self.legacy(anchor.Date,price),"",self.frame,quotes,self.news,self.now)
        self.assertEqual(resolution["target_session"],successor.Date)
        self.assertAlmostEqual(resolution["return"],successor.Close/price-1)

    def test_mismatch_voids_on_official_audit(self):
        day=date.fromisoformat(self.day)
        p=float(self.frame.iloc[-1].Close)
        quote=Quote(day,p,"BSE","BSE","https://api.bseindia.com/")
        void,=forward.make_events(self.legacy(self.day,p*.99),"",self.frame,[quote],self.news,self.now)
        self.assertEqual(void["event"],"void")
        self.assertEqual(void["verified_close"],p)

    def test_missing_anchor_is_pending(self):
        events=forward.make_events(self.legacy("2026-03-01",100),"",self.frame,[],self.news,self.now)
        self.assertEqual(events,[])
