import os
import unittest
from unittest.mock import patch

from api import chat_tools
from src import tavily_search as search


class ToolTests(unittest.TestCase):
    def test_tavily_cache_and_cap(self):
        with patch.dict(os.environ, TAVILY_API_KEY="test"), patch.object(search, "_cache", {}), patch.object(
                search, "_day", None), patch.object(search, "_used", 0), patch.object(search.requests, "post") as post:
            post.return_value.json.return_value = {"results": []}
            with patch.object(search, "monotonic", return_value=0):
                search.search(" RBI  policy ")
                search.search("rbi policy")
                self.assertEqual(post.call_count, 1)
            with patch.object(search, "monotonic", return_value=901):
                search.search("RBI policy")
                for i in range(28):
                    search.search(str(i))
                with self.assertRaises(ValueError):
                    search.search("one more")
                self.assertEqual(post.call_count, 30)

    def test_market_provenance(self):
        status = dict(data_as_of="2026-12-08", level=84406.94, change=-71.19, stale=False,
                      official=True, source_links=[{"url": "https://example.org/close"}])
        with patch.object(chat_tools, "snapshot", return_value=(None, status)):
            result = chat_tools.get_market()
            self.assertEqual(result["data"]["level"], status["level"])
            self.assertIn(status["source_links"][0]["url"], result["urls"])
