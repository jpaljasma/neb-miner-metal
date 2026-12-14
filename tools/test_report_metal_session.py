"""Offline tests for private TESS timing events and their aggregate report."""
from argparse import Namespace
import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import report_metal_session as report
import test_metal_stratum as bridge


def timing(connection=1, sequence=2, nonce=1234567890, **overrides):
    event = dict(event="tess_share_timing", connection=connection, sequence=sequence, nonce=nonce,
                 ready_epoch_us=1_000_000, verify_begin_us=2_000, verified_us=5_000)
    return {**event, **overrides}


def submission(connection=1, sequence=2, nonce=1234567890, **overrides):
    event = dict(event="submitted", slot=1, connection=connection, sequence=sequence, nonce=nonce,
                 request=3, queued_epoch_us=1_009_000)
    return {**event, **overrides}


class WorkerTiming(unittest.IsolatedAsyncioTestCase):
    async def test_worker_stderr_is_logged_only_when_tracing_is_enabled(self):
        for trace in (True, False):
            with self.subTest(trace=trace), TemporaryDirectory() as temp:
                await self.check_worker_stderr(Path(temp) / "events.jsonl", trace)

    async def check_worker_stderr(self, path, trace):
        monitor = bridge.Monitor(Namespace(duration=60, test_reconnect=False, pause_file=None, log=path,
                                           trace_tess_shares=trace))
        try:
            monitor.connection = 3
            stderr = asyncio.StreamReader()
            stderr.feed_data(b"tess share timing 2 1234567890 1000000 2000 5000\n")
            stderr.feed_data(b"tess share timing 2 malformed timing\n")
            stderr.feed_eof()
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                await bridge.miner_log(SimpleNamespace(stderr=stderr), monitor)
        finally:
            monitor.log.close()
        events = report.read(path)
        for event in events:
            del event["utc"]
        self.assertEqual(events, [timing(connection=3)] if trace else [])
        self.assertEqual(stdout.getvalue(), "")


class ShareTimingReport(unittest.TestCase):
    def test_matches_in_both_event_orders_and_scopes_by_connection_sequence_and_nonce(self):
        events = [timing(), submission(connection=2, queued_epoch_us=1_016_000),
                  submission(), timing(connection=2, verify_begin_us=4_000, verified_us=10_000),
                  timing(connection=3), submission(connection=4),
                  timing(sequence=4), submission(sequence=5), timing(nonce=7), submission(nonce=8)]
        stats = report.tess_share_timings(events)
        self.assertEqual((stats["matched"], stats["invalid_matches"]), (2, 0))
        self.assertEqual(stats["verify_compute_ms"], dict(p50=4.5, p95=6))
        self.assertEqual(stats["batch_complete_to_verify_start_ms"], dict(p50=3, p95=4))
        self.assertEqual(stats["batch_complete_to_socket_queue_ms"], dict(p50=12.5, p95=16))
        self.assertEqual(stats["verified_to_socket_queue_ms"], dict(p50=5, p95=6))

    def test_skips_backward_queue_clock_invalid_verification_order_and_ambiguous_keys(self):
        events = [timing(), submission(queued_epoch_us=999_000),
                  timing(sequence=3), submission(sequence=3, queued_epoch_us=1_004_000),
                  timing(sequence=4, verified_us=1_000), submission(sequence=4),
                  timing(sequence=5), timing(sequence=5), submission(sequence=5)]
        stats = report.tess_share_timings(events)
        self.assertEqual((stats["matched"], stats["invalid_matches"]), (0, 4))
        self.assertIsNone(stats["verify_compute_ms"])

    def test_preserves_old_logs_and_reports_only_aggregate_timing(self):
        old = submission()
        del old["nonce"], old["queued_epoch_us"]
        base = dict(worker="offline", connection=1, utc="2026-01-01T00:00:00+00:00")
        first = dict(base, event="first_job")
        end = dict(base, event="summary", outcome="finished", utc="2026-01-01T00:00:02+00:00")
        with TemporaryDirectory() as temp:
            folder = Path(temp)

            def phase(*events):
                (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in (first, *events, end)))
                return report.phase(folder, handoff=False)

            self.assertNotIn("share_timing", phase({**base, **old})["slots"]["TESS"])
            self.assertNotIn("Combined", phase()["slots"])
            combined = phase(dict(base, event="job", slot=2), dict(base, event="submitted", slot=2, request=5),
                             dict(base, event="accepted", slot=2, request=5, latency_ms=15),
                             dict(base, event="slot_sample", slot=2, evaluated=64, screened=64, work_ns=1000000))
            self.assertEqual(combined["slots"]["Combined"]["evaluated"], 64)
            self.assertEqual(combined["slots"]["Combined"]["stale_pct"], 0)
            self.assertIsNone(combined["slots"]["TESS"]["stale_pct"])
            replies = phase(dict(base, event="job", slot=2),
                            *(dict(base, event="submitted", slot=2, request=i) for i in range(5)),
                            dict(base, event="accepted", slot=2, request=0, latency_ms=10),
                            dict(base, event="rejected", slot=2, request=1, code=21),
                            dict(base, event="rejected", slot=2, request=2, code=23),
                            dict(base, event="unconfirmed", slot=2, request=3))
            self.assertAlmostEqual(replies["slots"]["Combined"]["stale_pct"], 100 / 3)
            self.assertEqual([s["accepted"] for s in combined["slots"].values()], [0, 0, 1])
            result = phase({**base, **submission()}, {**base, **timing()})
            self.assertEqual(result["slots"]["TESS"]["share_timing"]["matched"], 1)
            self.assertNotIn("1234567890", json.dumps(result))
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                report.markdown([result])
            self.assertIn("local stream write", stdout.getvalue())
            self.assertNotIn("1234567890", stdout.getvalue())
