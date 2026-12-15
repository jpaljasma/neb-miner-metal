"""Offline quote parsing, transport, and poller tests."""

from datetime import datetime, timezone
import json
import ssl
import threading
import unittest
from unittest.mock import patch

import neb_price
from suprnova_stats import API_HOST


STAMP = "2026-01-01T12:00:00.223Z"
FETCHED = datetime(2026, 1, 1, 12, 0, 0, 223000, tzinfo=timezone.utc)
NOW = FETCHED.timestamp() + 5


def payload(**overrides):
    data = dict(usd=0.4, change24hPct=-12.5, source="SafeTrade", market="NEB/USDT",
                fetchedAt=STAMP, ageSeconds=5, stale=False)
    data.update(overrides)
    return data


class QuoteParsing(unittest.TestCase):
    def test_validates_price_currency_source_and_timestamp(self):
        quote = neb_price.parse_quote(payload(fetchedAt="2026-01-01T13:00:00.223+01:00"), now=NOW)
        self.assertEqual((quote.price, quote.change, quote.fetched_at, quote.stale), (0.4, -12.5, FETCHED, False))
        for bad in (0, -1, False, "0.4", float("inf"), float("nan"), 10**400):
            with self.subTest(usd=bad):
                self.assertIsNone(neb_price.parse_quote(payload(usd=bad)))
        for bad in (dict(source="Other"), dict(market="NEB/BTC"), dict(fetchedAt="2026-01-01T12:00:00"),
                    dict(fetchedAt=None), dict(fetchedAt="invalid")):
            with self.subTest(**bad):
                self.assertIsNone(neb_price.parse_quote(payload(**bad)))
        self.assertIsNone(neb_price.parse_quote(None))

    def test_malformed_or_absent_optional_change_leaves_price_available(self):
        quote_data = payload()
        del quote_data["change24hPct"]
        self.assertIsNone(neb_price.parse_quote(quote_data, now=NOW).change)
        for invalid in (None, True, "-12.5", float("inf")):
            self.assertIsNone(neb_price.parse_quote(payload(change24hPct=invalid), now=NOW).change)

    def test_quote_age_reaches_one_hour(self):
        self.assertIsNone(neb_price.parse_quote(payload(), now=FETCHED.timestamp()-31))
        self.assertFalse(neb_price.parse_quote(payload(stale=True, ageSeconds=3599), now=NOW).stale)
        self.assertTrue(neb_price.parse_quote(payload(ageSeconds=3600), now=NOW).stale)
        self.assertFalse(neb_price.parse_quote(payload(stale=True), now=FETCHED.timestamp()+3599).stale)
        self.assertTrue(neb_price.parse_quote(payload(), now=FETCHED.timestamp()+3600).stale)
        quote = neb_price.parse_quote(payload(ageSeconds=3585), now=NOW, monotonic=2000)
        self.assertFalse(quote.current(2014.9).stale)
        self.assertTrue(quote.current(2015).stale)
        self.assertEqual(quote.current(2015).price, quote.price)


class QuoteTransport(unittest.TestCase):
    @patch("suprnova_stats.http.client.HTTPSConnection")
    def test_fetch_uses_only_the_verified_public_url_and_bounded_body(self, https):
        client = https.return_value
        response = client.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.read.return_value = json.dumps(payload()).encode()
        self.assertEqual(neb_price.fetch_quote().price, 0.4)
        self.assertEqual(https.call_args.args, (API_HOST,))
        options = https.call_args.kwargs
        self.assertEqual(options["timeout"], 5)
        self.assertEqual(options["context"].verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(options["context"].check_hostname)
        client.request.assert_called_once_with("GET", "/api/pools/neb/price", headers={"Accept": "application/json"})
        response.read.assert_called_once_with(neb_price.PRICE_RESPONSE_LIMIT + 1)
        client.close.assert_called_once()

        response.status = 302
        response.read.reset_mock()
        self.assertIsNone(neb_price.fetch_quote())
        response.read.assert_not_called()
        response.status = 200
        response.read.return_value = b" " * (neb_price.PRICE_RESPONSE_LIMIT + 1)
        self.assertIsNone(neb_price.fetch_quote())
        client.request.side_effect = OSError("offline")
        self.assertIsNone(neb_price.fetch_quote())


class Polling(unittest.TestCase):
    def test_construction_is_idle_and_reads_do_not_wait_for_https(self):
        entered, release = threading.Event(), threading.Event()

        def fetch():
            entered.set()
            release.wait(2)
            return neb_price.parse_quote(payload(), now=NOW)

        with patch.object(neb_price, "fetch_quote", side_effect=fetch) as mocked:
            poller = neb_price.PricePoller()
            mocked.assert_not_called()
            try:
                self.assertIsNone(poller.read())
                self.assertTrue(entered.wait(1))
                for _ in range(10):
                    self.assertIsNone(poller.read())
                mocked.assert_called_once_with()
                self.assertTrue(poller._thread.daemon)
                poller.close()
                self.assertIsNone(poller.read())
            finally:
                poller.close()
                release.set()
                poller._thread.join(2)
            self.assertFalse(poller._thread.is_alive())

    def test_transient_failure_keeps_the_last_quote(self):
        after_failure, release = threading.Event(), threading.Event()
        quote = neb_price.parse_quote(payload(), now=NOW)

        def fetch():
            if mocked.call_count == 1:
                return quote
            if mocked.call_count == 2:
                return None
            after_failure.set()
            release.wait(2)
            return None

        with patch.object(neb_price, "POLL_SECONDS", 0.01), patch.object(neb_price, "fetch_quote", side_effect=fetch) as mocked:
            poller = neb_price.PricePoller()
            poller.read()
            try:
                self.assertTrue(after_failure.wait(1))
                self.assertIs(poller.read(), quote)
            finally:
                poller.close()
                release.set()
                poller._thread.join(2)
