import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from suprnova_stats import API_HOST, RESPONSE_LIMIT, PoolLogin, PoolPoller, PoolReport
from suprnova_stats import fetch_pool_report, official_pool, parse_pool_report


LOGIN = PoolLogin("test-worker", 1, 1_000.8)
NOW = 1_100


def payload(solo, pplns, seen=1_000):
    stamp = datetime.fromtimestamp(seen, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return {"performance": {"workers": {LOGIN.worker: {"solo": solo, "pplns": pplns, "lastShare": stamp}}}}


class SuprnovaStats(unittest.TestCase):
    def test_only_official_stratum_hosts_are_eligible(self):
        for scheme in ("stratum+tcp", "stratum+ssl"):
            for host in ("neb", "stratum-ca", "stratum-us", "stratum-uk", "stratum-apac",
                         "stratum-eu2", "stratum-pl", "stratum-ru"):
                self.assertTrue(official_pool(f"{scheme}://{host}.suprnova.cc:7804"))
        for url in ("https://neb.suprnova.cc:443", "stratum+ssl://neb.suprnova.cc.evil.invalid:7804",
                    "stratum+tcp://other.suprnova.cc:7804", "stratum+tcp://neb.suprnova.cc",
                    "stratum+tcp://test@neb.suprnova.cc:7804", "stratum+tcp://neb.suprnova.cc:7804/path",
                    "stratum+tcp://neb.suprnova.cc:99999"):
            self.assertFalse(official_pool(url))

    def test_reports_only_explicit_flags_for_exact_worker_and_fresh_login(self):
        for solo, pplns, expected in ((True, True, "SOLO + PPLNS"), (True, False, "SOLO"),
                                      (False, True, "PPLNS"), (False, False, None),
                                      (True, 0, None), ("true", False, None)):
            with self.subTest(solo=solo, pplns=pplns):
                report = parse_pool_report(payload(solo, pplns), LOGIN, NOW)
                self.assertEqual(report.scheme if report else None, expected)
        self.assertIsNone(parse_pool_report(payload(True, False, 999), LOGIN, NOW))
        self.assertIsNone(parse_pool_report(payload(True, False, 1_131), LOGIN, NOW))
        self.assertIsNone(parse_pool_report(payload(True, False), LOGIN, 1_301))
        self.assertIsNone(parse_pool_report(payload(True, False), PoolLogin("Test-worker", 1, 1000.8), NOW))
        for stamp in (None, 1000, "", "1970-01-01T00:16:40", "1970-01-01T01:16:40+01:00"):
            data = payload(True, False)
            data["performance"]["workers"][LOGIN.worker]["lastShare"] = stamp
            self.assertIsNone(parse_pool_report(data, LOGIN, NOW))
        data["performance"]["workers"][LOGIN.worker].pop("lastShare")
        self.assertIsNone(parse_pool_report(data, LOGIN, NOW))
        data["performance"]["workers"][LOGIN.worker] = {"solo": False}
        self.assertIsNone(parse_pool_report(data, LOGIN, NOW))

    @patch("suprnova_stats.time.time", return_value=NOW)
    @patch("suprnova_stats.http.client.HTTPSConnection")
    def test_fetch_is_verified_bounded_and_never_follows_redirects(self, https, _):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fake-payout"
            address = "neb1" + "x" * 58
            path.write_text(address + "\n")
            client = https.return_value
            response = client.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = json.dumps(payload(False, True)).encode()
            self.assertEqual(fetch_pool_report(path, LOGIN).scheme, "PPLNS")
            args, kwargs = https.call_args
            self.assertEqual(args, (API_HOST,))
            self.assertEqual(kwargs["timeout"], 5)
            self.assertTrue(kwargs["context"].check_hostname)
            client.request.assert_called_once_with("GET", f"/api/pools/neb/miners/{address}",
                                                   headers={"Accept": "application/json"})
            response.read.assert_called_once_with(RESPONSE_LIMIT + 1)
            response.read.reset_mock()
            response.status = 302
            https.reset_mock()
            self.assertIsNone(fetch_pool_report(path, LOGIN))
            self.assertEqual(https.call_count, 1)
            response.read.assert_not_called()
            response.status = 200
            response.read.return_value = b" " * (RESPONSE_LIMIT + 1)
            self.assertIsNone(fetch_pool_report(path, LOGIN))
            client.request.side_effect = OSError("private URL and address")
            self.assertIsNone(fetch_pool_report(path, LOGIN))
            https.reset_mock()
            path.write_text("invalid local input")
            self.assertIsNone(fetch_pool_report(path, LOGIN))
            https.assert_not_called()

    @patch("suprnova_stats.time.monotonic")
    @patch("suprnova_stats.fetch_pool_report")
    def test_poll_is_nonblocking_rate_limited_and_discards_previous_login(self, fetch, clock):
        started, release = threading.Event(), threading.Event()

        def slow_poll(path, login):
            started.set()
            release.wait(2)
            return PoolReport("SOLO", 1000)

        clock.return_value = 0
        fetch.side_effect = slow_poll
        poller = PoolPoller(Path("fake-payout"))
        self.assertIsNone(poller.read(None, NOW))
        fetch.assert_not_called()
        try:
            self.assertIsNone(poller.read(LOGIN, NOW))
            self.assertTrue(started.wait(1))
            new_login = PoolLogin(LOGIN.worker, 2, 1_099)
            self.assertIsNone(poller.read(new_login, NOW))
            clock.return_value = 60
            self.assertIsNone(poller.read(new_login, NOW))
            self.assertEqual(fetch.call_count, 1)
        finally:
            release.set()
            poller._thread.join(1)
        clock.return_value = 59
        self.assertIsNone(poller.read(new_login, NOW))
        self.assertEqual(fetch.call_count, 1)
        fetch.side_effect = None
        fetch.return_value = PoolReport("PPLNS", 1100)
        clock.return_value = 60
        poller.read(new_login, NOW)
        poller._thread.join(1)
        self.assertEqual(poller.read(new_login, NOW), "PPLNS")
        self.assertIsNone(poller.read(new_login, 1401))
        self.assertEqual(poller.read(new_login, NOW), "PPLNS")
        fetch.return_value = None
        clock.return_value = 120
        poller.read(new_login, NOW)
        poller._thread.join(1)
        self.assertIsNone(poller.read(new_login, NOW))
        self.assertEqual(fetch.call_count, 3)
