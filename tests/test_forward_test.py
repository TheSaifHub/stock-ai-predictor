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
    writer=csv.DictWriter(f,forward.V2)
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
                     for i,d in enumerate(self.dates) for s in ("A","B")]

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

    def test_cutoff_and_missing_sources(self):
        for now in [self.now.replace(hour=5),self.now.replace(hour=9,minute=15)]:
            self.assertEqual(forward.make_events("","",self.history,self.quotes,self.news,now),[])
        self.assertEqual(forward.make_events("","",self.history,[],self.news,self.now),[])

    def test_actual_collect_fallback_and_restricted_source(self):
        from unittest.mock import Mock
        permission=lambda origin: dict(origin=origin,permission_url="https://example.org/license",
                                       price_reports=True)
        domain1="news-a.example"
        domain2="news-b.example"
        rows=[dict(url="https://"+d+"/article",source=d,published=self.now.replace(hour=17),
                text="BSE Sensex closed at 84,478.13.") for d in [domain1,domain2,"upstox.com"]]
        with patch.object(prices,"grants",return_value={domain1:permission("wire A"),domain2:permission("wire B")}):
            quotes=prices.collect(self.now.date(),self.now.date(),rows)
        result=prices.verify(self.now.date(),quotes)
        self.assertEqual(result["Close"],84478.13)
        self.assertEqual(len(quotes),2)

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
