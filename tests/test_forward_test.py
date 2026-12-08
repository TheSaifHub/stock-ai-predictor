import csv
import io
import tempfile
import unittest
from datetime import date,datetime,timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import forward_test as forward, live_prices as prices, live_news
from src.shadow_news import evaluate


def serialize(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,forward.V3)
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


class ForwardTests(unittest.TestCase):
    def setUp(self):
        self.dates=pd.date_range(end="2026-12-07",periods=23)
        self.history=pd.DataFrame({"Date":self.dates.strftime("%Y-%m-%d"),
                 "previous_session":(self.dates-pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                 "Close":range(100,123),"sources":"A + B","evidence":"[]"})
        self.now=datetime(2026,12,8,6,5,tzinfo=forward.IST)
        self.news=dict(count=1,sources=["RBI"],sentiment_mean=.25)
        self.quotes=[prices.Quote(d.date(),100+i,s,s,"https://"+s+".example",str((d-timedelta(days=1)).date()))
                     for i,d in enumerate(self.dates) for s in ("Yahoo","ET Markets")]

    def test_no_bse_prediction_resolution_and_duplicate(self):
        hist=self.history.iloc[:-1]
        now=self.now-timedelta(days=1)
        # Last observed bar was Sunday, next weekday issue is Monday.
        p,=forward.make_events("","",hist,self.quotes,self.news,now)
        self.assertEqual(p["news_sentiment_mean"],.25)
        self.assertEqual(p["price_sources_agree"],2)
        self.assertEqual(p["close_T"],121)
        ext=serialize([p])
        rows=forward.make_events("",ext,self.history,self.quotes,self.news,self.now)
        self.assertEqual([r["event"] for r in rows],["resolution","prediction"])
        self.assertEqual(rows[0]["ref_id"],p["prediction_id"])
        self.assertEqual(rows[0]["close_T+1"],122)
        self.assertEqual(forward.make_events("",serialize([p,*rows]),self.history,self.quotes,self.news,self.now),[])

    def test_status_lifecycle_and_metrics_across_audits(self):
        from api.ledger import summarize
        pending, = forward.make_events("","",self.history,self.quotes,self.news,self.now)
        self.assertEqual(pending["verification_status"],"provisional")
        original = serialize([pending])
        self.assertEqual(summarize("", "", original)["provisional"],1)
        official = self.history.copy()
        official.loc[official.index[-1],["sources","evidence"]] = [prices.OFFICIAL,'[{"source":"BSE","file":"new.csv"}]']
        confirmed, = forward.make_events("","",official,[],self.news,self.now,current=original,audit_only=True)
        self.assertEqual(confirmed["event"],"confirmed")
        events = serialize([pending,confirmed])
        result = summarize("","",events)
        self.assertEqual((result["confirmed"],result["provisional"],result["voided"]),(1,0,0))
        self.assertEqual(forward.make_events("","",official,[],self.news,self.now,current=events,audit_only=True),[])
        # A subsequently corrected official close can supersede an earlier confirmation.
        official.loc[official.index[-1],"Close"] = 130
        void, = forward.make_events("","",official,[],self.news,self.now,current=events,audit_only=True)
        result = summarize("","",serialize([pending,confirmed,void]))
        self.assertEqual((result["confirmed"],result["provisional"],result["voided"]),(0,0,1))

    def test_existing_official_download_cannot_confirm_its_own_forecast(self):
        official = self.history.copy()
        official.loc[official.index[-1],["sources","evidence"]] = [prices.OFFICIAL,'[{"source":"BSE","file":"old.csv"}]']
        pending, = forward.make_events("","",official,self.quotes,self.news,self.now)
        self.assertEqual(forward.make_events("","",official,[],self.news,self.now,
                         current=serialize([pending]),audit_only=True),[])

    def test_cutoff_and_missing_sources(self):
        for now in [self.now.replace(hour=5),self.now.replace(hour=9,minute=15)]:
            self.assertEqual(forward.make_events("","",self.history,self.quotes,self.news,now),[])
        self.assertEqual(forward.make_events("","",self.history,[],self.news,self.now),[])

    def test_actual_collect_fallback_and_restricted_source(self):
        day = self.now.date()
        domains = ["www.moneycontrol.com","www.livemint.com","upstox.com","www.rbi.org.in"]
        rows = [dict(url="https://"+d+"/article", source=d, feed_host=d, published=self.now.replace(hour=17),
                     text="BSE Sensex closed at 84,478.13.", credit="PTI") for d in domains]
        yahoo = prices.Quote(day,84199.85,"Yahoo","Yahoo",prices.YAHOO)
        with patch.object(prices,"yahoo_quotes",return_value=[yahoo]):
            quotes = prices.collect(day,day,rows)
            self.assertEqual(len(quotes),3)
            self.assertIsNone(prices.verify(day,quotes))
            rows[1]["credit"] = "Mint staff"
            self.assertEqual(prices.verify(day,prices.collect(day,day,rows))["Close"],84478.13)

    def test_rss_linked_wire_byline(self):
        domain = "economictimes.indiatimes.com"
        row = dict(feed_host=domain, source=domain, url="https://"+domain+"/close",
                   published=self.now.replace(hour=17), text="Market close: Sensex rises.")
        from unittest.mock import Mock
        page = Mock(status_code=200, content=b'<div data-name="art-details">PTI</div>'
                    b'<article>Sensex closed at 84,478.13.</article>')
        with patch.object(live_news.requests,"get",return_value=page), patch.object(prices,"yahoo_quotes",return_value=[]):
            reports = live_news.closing_reports([row],self.now.date(),self.now.date())
            quote, = prices.collect(self.now.date(),self.now.date(),reports)
        self.assertEqual((quote.source,quote.origin,quote.close),("ET Markets","pti",84478.13))

    def test_filters_news(self):
        def item(t,d=0):
            return dict(title=t,source="www.rbi.org.in",url="https://a.example/"+t,published=self.now+timedelta(hours=d))
        rows=[item("RBI reviews repo rate"),item("RBI reviews repo rate"),item("Sensex closes higher"),
              item("RBI changes repo rate",1),item("RBI cuts repo rate",-26)]
        result=live_news.select(rows,self.now)
        self.assertEqual(result["count"],1)
        self.assertEqual(result["items"][0]["title"],"RBI reviews repo rate")
        self.assertIsNone(live_news.select([],self.now)["sentiment_mean"])

    def test_cached_reports_and_missing_shadow(self):
        with patch.object(live_news,"_expires",0),patch.object(live_news,"fetch_reports",return_value=[]) as fetch:
            self.assertFalse(live_news.live_news()["available"])
            live_news.live_news()
            fetch.assert_called_once()
        rows=forward.make_events("","",self.history,self.quotes,dict(count=None,sources=[],sentiment_mean=None),self.now)
        self.assertEqual(rows[0]["probability_up"],rows[0]["shadow_probability_up"])

    def test_future_and_previous_levels(self):
        for text in ["Sensex closed at 84,478.13 on Friday.","Sensex closed at 84,478.13 last week.",
                     "Sensex gained while the rupee settled at 84,478.13.","Sensex closed at 84,478.13 points higher."]:
            self.assertIsNone(prices.report_close(text,date(2026,12,7),date(2026,12,7)),text)

    def test_once_only_cohort_definition(self):
        rows=[dict(prediction_id=str(i),up=i%2,probability_up=.53,shadow_probability_up=.53,base_rate=.54)
              for i in range(251)]
        self.assertIsNone(evaluate(rows[:249]))
        result=evaluate(rows)
        self.assertEqual(result["ids"][-1],"249")
        self.assertEqual(result["ci_95"],[0,0])
        self.assertFalse(result["evidence_news_helps"])
