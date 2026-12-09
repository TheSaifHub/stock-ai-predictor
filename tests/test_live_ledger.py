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
            void,=forward.run(self.root,audit_only=True)
            self.assertEqual(void["event"],"void")
            self.assertEqual(void["verified_close"],84478.13)
            self.assertIn("BSE",void["verification_sources"])
            self.assertEqual(forward.run(self.root,audit_only=True),[])
        self.assertEqual(path.read_bytes(),old.encode())
        self.assertEqual(path.read_text().splitlines(),old.splitlines())

    def test_changing_bar_writes_nothing(self):
        day=date(2026,12,7)
        def quotes(value):
            return [Quote(day,value,s,s,"https://example.org") for s in ("Yahoo","ET Markets")]
        base=self.root/"seed.csv"
        self.frame[self.frame.Date < "2026-12-07"].to_csv(base,index=False)
        with patch.object(forward,"STORE",base),patch.object(forward,"ROOT",self.root),patch.object(
                forward,"fetch_reports",return_value=[]),patch.object(forward,"collect",
                side_effect=[quotes(100),quotes(101)]) as fetch,patch.object(forward,"sleep") as wait,patch.object(
                forward,"make_events",return_value=[]) as generate:
            self.assertEqual(forward.run(self.root,replay_session=day),[])
            generate.assert_not_called()
            self.assertEqual(fetch.call_count,2)
            wait.assert_called_once_with(120)
        self.assertFalse((self.root/"ledger-v3.csv").exists())

    def test_missing_sources_writes_no_prediction(self):
        with patch.object(forward,"fetch_reports",return_value=[]),patch.object(forward,"collect",return_value=[]):
            self.assertEqual(forward.make_events("","",self.frame,[],self.news,self.now),[])
        self.assertFalse((self.root/"ledger-v3.csv").exists())

    def test_december_official_anchor_replays(self):
        with patch.object(forward, "fetch_reports", return_value=[]), patch.object(forward, "collect") as collect:
            for day, close in [(date(2026,12,7), 84478.13), (date(2026,12,8), 84406.94)]:
                events = forward.run(self.root, replay_session=day)
                prediction, = [row for row in events if row["event"] == "prediction"]
                self.assertEqual((prediction["data_as_of"], prediction["close_T"]), (day.isoformat(), close))
                self.assertIn("BSE", prediction["verification_sources"])
                path = self.root / "ledger-v3.csv"
                before = path.read_bytes()
                self.assertEqual(forward.run(self.root, replay_session=day), [])
                self.assertEqual(path.read_bytes(), before)
            collect.assert_not_called()

    def test_first_successor_after_missed_runs_and_stored_denominator(self):
        anchor=self.frame.iloc[-4]
        successor=self.frame.iloc[-3]
        quotes=[]
        for row in (anchor,successor):
            quotes.extend(Quote(date.fromisoformat(row.Date),row.Close,s,s,"https://example.org") for s in ("Yahoo","ET Markets"))
        price=anchor.Close+.01
        confirmation,resolution=forward.make_events(self.legacy(anchor.Date,price),"",self.frame,quotes,self.news,self.now)
        self.assertEqual(confirmation["event"],"confirmed")
        self.assertEqual(resolution["target_session"],successor.Date)
        self.assertAlmostEqual(resolution["return"],successor.Close/price-1)

    def test_mismatch_voids_on_corroborated_audit(self):
        day=date.fromisoformat(self.day)
        p=float(self.frame.iloc[-1].Close)
        quotes=[Quote(day,p,s,s,"https://example.org") for s in ("Yahoo","ET Markets")]
        void,=forward.make_events(self.legacy(self.day,p*.99),"",self.frame,quotes,self.news,self.now)
        self.assertEqual(void["event"],"void")
        self.assertEqual(void["verified_close"],p)

    def test_import_audits_previously_resolved_prediction_once(self):
        from src.live_prices import merge_verified
        old = self.legacy("2026-12-08",84539.02)
        stream = io.StringIO()
        stream.write(old)
        csv.DictWriter(stream,ledger.FIELDS).writerow(dict(event="resolution",data_as_of="2026-12-08",
                        target_session="2026-12-09",outcome="up"))
        path = self.root/"ledger.csv"
        path.write_bytes(stream.getvalue().encode())
        original = path.read_bytes()
        before = self.frame[self.frame.Date < "2026-12-08"]
        export = self.root/"bse_sensex_next.csv"
        export.write_text("Date,Close,Points Change\n8-December-2026,84406.94,-71.19\n")
        history = merge_verified(before,self.root)
        void, = forward.make_events(stream.getvalue(),"",history,[],self.news,self.now,audit_only=True)
        self.assertEqual((void["event"],void["verified_close"]),("void",84406.94))
        ext = io.StringIO()
        writer = csv.DictWriter(ext,forward.V3)
        writer.writeheader()
        writer.writerow(void)
        self.assertEqual(forward.make_events(stream.getvalue(),ext.getvalue(),history,[],self.news,self.now,audit_only=True),[])
        self.assertFalse(forward.combined(stream.getvalue(),ext.getvalue())[2][1])
        self.assertEqual(path.read_bytes(),original)

    def test_missing_anchor_is_pending(self):
        events=forward.make_events(self.legacy("2026-03-01",100),"",self.frame,[],self.news,self.now)
        self.assertEqual(events,[])
