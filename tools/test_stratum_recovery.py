"""Offline Stratum fault tests. No external socket is opened."""
import asyncio
from argparse import Namespace
from collections import Counter
import json
import struct
import ssl
import unittest
from unittest.mock import AsyncMock, patch

import metal_pool_endpoints as pools
import test_metal_stratum as bridge


class SkyOptions(unittest.TestCase):
    def test_sky_is_opt_in_and_does_not_copy_the_pool_login(self):
        args = Namespace(sky=None, sky_threads=None, sky_address=None, sky_device=None, worker="pool-worker")
        self.assertEqual(bridge.sky_flags(args), [])
        args.sky, args.sky_threads, args.sky_device = "http://localhost:9000", 2, "test device"
        self.assertEqual(bridge.sky_flags(args), ["--sky", args.sky, "--sky-threads", "2", "--sky-device", "test device"])
        args.sky_address = "explicit-address"
        self.assertEqual(bridge.sky_flags(args), ["--sky", args.sky, "--sky-threads", "2",
                                                "--sky-address", "explicit-address", "--sky-device", "test device"])


class ReconnectBackoff(unittest.IsolatedAsyncioTestCase):
    def test_exponential_windows_include_jitter_and_stop_growing(self):
        for failures, low, high in [(1, 1, 2), (2, 2, 4), (4, 8, 16), (5, 16, 32), (100, 16, 32)]:
            with patch.object(bridge.secrets, "randbelow", return_value=0):
                self.assertEqual(bridge.reconnect_delay(failures), low)
            with patch.object(bridge.secrets, "randbelow", return_value=1000):
                self.assertEqual(bridge.reconnect_delay(failures), high)

    async def test_reconnect_streak_resets_after_an_accepted_share(self):
        args = Namespace(duration=60, test_reconnect=False, pause_file=None, log=None)
        monitor = bridge.Monitor(args)
        monitor.started = bridge.time.monotonic()

        async def disconnect(*_):
            if monitor.connection == 3:
                monitor.counts["accepted"] += 1
            if monitor.connection <= 4:
                raise ConnectionResetError()

        with patch.object(bridge, "run", side_effect=disconnect), patch.object(bridge.secrets, "randbelow", return_value=0), \
             patch.object(bridge.asyncio, "sleep") as sleep, patch("builtins.print"):
            await bridge.supervise(args, monitor)
        self.assertEqual([c.args[0] for c in sleep.await_args_list], [1, 2, 1, 2])


    async def test_retry_sleep_fits_the_remaining_session_and_certificate_errors_stop(self):
        args = Namespace(duration=60, test_reconnect=False, pause_file=None, log=None)
        monitor = bridge.Monitor(args)
        monitor.started = bridge.time.monotonic()
        with patch.object(monitor, "remaining", side_effect=[0.25, 0.25, 0]), \
             patch.object(bridge, "run", side_effect=ConnectionResetError()), \
             patch.object(bridge.asyncio, "sleep") as sleep, patch("builtins.print"):
            await bridge.supervise(args, monitor)
            sleep.assert_awaited_once_with(0.25)
        with patch.object(bridge, "run", side_effect=ssl.SSLCertVerificationError()), \
             patch.object(bridge.asyncio, "sleep") as sleep:
            with self.assertRaises(ssl.SSLCertVerificationError):
                await bridge.supervise(args, monitor)
            sleep.assert_not_awaited()

    async def test_authorization_refusal_tries_each_available_endpoint_at_most_once(self):
        endpoints = [f"stratum+tcp://{name}.example:7804" for name in ("first", "second", "third")]
        for explicit in (endpoints[:1], endpoints):
            with self.subTest(endpoints=explicit):
                args = Namespace(duration=60, test_reconnect=False, pause_file=None, log=None, pool=explicit)
                monitor = bridge.Monitor(args)
                dial = AsyncMock(return_value=object())

                async def refuse(*_):
                    await monitor.pool_selector.connect(monitor.event, dial)
                    raise bridge.AuthorizationRefused("pool refused payout address")

                with patch.object(bridge, "run", side_effect=refuse), patch("builtins.print"), \
                     patch.object(pools, "probe_endpoint", return_value=pools.Measurement(tcp_ms=1)):
                    with self.assertRaisesRegex(bridge.AuthorizationRefused, "refused payout"):
                        await bridge.supervise(args, monitor)
                self.assertEqual([call.args[0] for call in dial.await_args_list], explicit)
                self.assertEqual(monitor.counts["pool_authorization_refused"], len(explicit))


class Transport(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_tcp_and_verified_tls(self):
        with patch("asyncio.open_connection") as connect:
            await bridge.open_pool("stratum+tcp://pool.example:1234")
            connect.assert_awaited_once_with("pool.example", 1234, limit=262144)
            connect.reset_mock()
            await bridge.open_pool("stratum+ssl://pool.example:5678")
            self.assertEqual(connect.await_args.kwargs["server_hostname"], "pool.example")
            ctx = connect.await_args.kwargs["ssl"]
            self.assertTrue(ctx.check_hostname)
            self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)

    async def test_tls_failure_never_retries_plaintext(self):
        with patch("asyncio.open_connection", side_effect=ssl.SSLCertVerificationError()) as connect:
            with self.assertRaises(ssl.SSLCertVerificationError):
                await bridge.open_pool("stratum+ssl://pool.example:1234")
            self.assertEqual(connect.await_count, 1)


class Sink:
    def __init__(self):
        self.sent = asyncio.Queue()
        self.next_gate = None
        self.drain_gate = None

    def stall_next_write(self):
        self.next_gate = asyncio.Event()
        return self.next_gate

    def write(self, data):
        if self.next_gate is not None:
            self.drain_gate, self.next_gate = self.next_gate, None
        self.sent.put_nowait(data)

    async def drain(self):
        if self.drain_gate is not None:
            await self.drain_gate.wait()
            self.drain_gate = None

    def close(self):
        pass

    @property
    def transport(self):
        return self

    def get_write_buffer_size(self):
        return 0

    def is_closing(self):
        return False


class Events:
    duration = 1800
    started = None
    pause_file = None
    reconnect_test = False

    def __init__(self):
        self.slots = Counter()
        self.events = []

    def event(self, name, **details):
        self.events.append((name, details))

    def remaining(self):
        return 1800


class Recovery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pool, self.worker = asyncio.StreamReader(), asyncio.StreamReader()
        self.to_pool, self.to_worker = Sink(), Sink()
        self.events = Events()
        self.hints = Sink()
        self.worker.feed_data(bridge.frame(1, struct.pack("<HB", 1, 15) + b"neb-miner-metal"))
        # This login never leaves the in-memory transport.
        address_file = bridge.ROOT / ".neb-payout-address"
        self.login = (address_file.read_text().strip() if address_file.exists() else "OFFLINE") + ".neb-miner-metal"
        self.task = asyncio.create_task(bridge.session((self.pool, self.to_pool),
            (self.worker, self.to_worker), self.login, self.events, self.hints, share_timing=True))
        await self.recv_pool()

    async def asyncTearDown(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    def send(self, **msg):
        self.pool.feed_data(json.dumps(msg).encode() + b"\n")

    async def recv_pool(self):
        return json.loads(await asyncio.wait_for(self.to_pool.sent.get(), 1))

    async def job(self):
        self.send(id=1, result=[[], "12"*8, 8], error=None)
        auth = await self.recv_pool()
        self.assertTrue(auth["params"][0] == self.login, "payout worker changed")
        self.send(method="mining.set_difficulty", params=[1000000])
        self.send(method="mining.set_model", params=["ab"*32, 0, "A"*17334+"=="])
        self.notify("first", True)
        self.send(id=2, result=True, error=None)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)  # model
        await asyncio.wait_for(self.to_worker.sent.get(), 1)  # job

    def notify(self, job_id, clean):
        self.send(method="mining.notify", params=[job_id, "01"*32, "", "", [], "00000001",
            "dd800000", "00000001", clean, 12, "ab"*32, 0, "00000001", "02"*32, "00000060"])

    def hit(self, job, nonce):
        self.worker.feed_data(bridge.frame(6, struct.pack("<QI", job, nonce)))

    async def test_eof_with_pending_share_is_unknown(self):
        await self.job()
        self.hit(1, 3)
        req = await self.recv_pool()
        self.pool.feed_eof()
        with self.assertRaises(ConnectionError):
            await self.task
        unknown = [d for e,d in self.events.events if e == "unconfirmed"]
        self.assertEqual([d["request"] for d in unknown], [req["id"]])
        self.assertFalse(self.events.slots)

    async def test_early_tess_model_is_advisory_until_matching_job(self):
        await self.job()
        key = "cd"*32
        self.send(method="mining.set_model", params=[key, 1, "A"*17334+"=="])
        hint = await asyncio.wait_for(self.hints.sent.get(), 1)
        self.assertEqual(hint, bytes.fromhex(key) + bytes(13000))
        self.assertTrue(self.to_worker.sent.empty())
        # A later announcement must not displace a job's still-cached weights.
        self.send(method="mining.set_model", params=["ef"*32, 1, "A"*17334+"=="])
        self.send(method="mining.notify", params=["next", "01"*32, "", "", [], "00000001",
                  "dd800000", "00000001", True, 13, key, 1, "00000001", "02"*32, "00000060"])
        model = await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.assertEqual(model[4:38], bytes([7, 1]) + bytes.fromhex(key))
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        await asyncio.sleep(.12)
        self.assertTrue(self.hints.sent.empty())

    async def test_silent_pool_releases_unacknowledged_share(self):
        with patch.object(bridge,"ACK_TIMEOUT_S",0.02):
            await self.job()
            self.hit(1, 2)
            await self.recv_pool()
            with self.assertRaisesRegex(bridge.Reconnect,"acknowledgement timeout"):
                await asyncio.wait_for(self.task, 1)
        self.assertEqual(sum(e=="unconfirmed" for e,_ in self.events.events),1)

    async def test_logged_tess_submission_records_private_nonce_after_socket_write(self):
        await self.job()
        self.hit(1, 3)
        await self.recv_pool()
        kepler = next(d for e, d in self.events.events if e == "submitted")
        self.assertNotIn("nonce", kepler)
        self.assertNotIn("queued_epoch_us", kepler)

        key = "cd"*32
        self.send(method="mining.set_model", params=[key, 1, "A"*17334+"=="])
        self.send(method="mining.notify", params=["tess", "01"*32, "", "", [], "00000001",
                  "dd800000", "00000001", True, 13, key, 1, "00000001", "02"*32, "00000060"])
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)

        def queue_timestamp():
            self.assertEqual(self.to_pool.sent.qsize(), 1)
            return 123_456_789_000

        with patch.object(bridge.time, "time_ns", side_effect=queue_timestamp):
            self.hit(2, 17)
            submission = await self.recv_pool()
        self.assertEqual(submission["params"][-1], "00000011")
        tess = next(d for e, d in self.events.events if e == "submitted" and d["slot"] == 1)
        self.assertEqual((tess["sequence"], tess["nonce"], tess["queued_epoch_us"]), (2, 17, 123_456_789))

    async def test_blocked_socket_write_times_out_and_pending_share_is_unconfirmed(self):
        await self.job()
        self.to_pool.stall_next_write()
        with patch.object(bridge, "WRITE_TIMEOUT_S", 0.02):
            self.hit(1, 3)
            sent = await self.recv_pool()
            with self.assertRaisesRegex(bridge.Reconnect, "pool write timeout"):
                await asyncio.wait_for(self.task, 1)
        self.assertTrue(self.task.done())
        self.assertEqual([d["request"] for e, d in self.events.events if e == "unconfirmed"], [sent["id"]])

    async def test_silent_job_feed_reconnects(self):
        with patch.object(bridge,"JOB_TIMEOUT_S",0.02):
            await self.job()
            with self.assertRaisesRegex(bridge.Reconnect,"no fresh job"):
                await asyncio.wait_for(self.task,1)

    async def test_out_of_order_replies_and_stale_jobs(self):
        await self.job()
        self.notify("refresh", False)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.hit(1, 7)
        self.hit(2, 7)
        a, b = await self.recv_pool(), await self.recv_pool()
        self.assertNotEqual(a["params"][2], b["params"][2])
        self.send(id=b["id"], result=True)
        self.send(id=a["id"], result=False, error=[21, "stale", None])
        self.notify("clean", True)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.hit(2, 8)
        self.hit(3, 8)
        c = await self.recv_pool()
        self.assertEqual(c["params"][1], "clean")
        self.assertEqual(self.events.slots[0], 1)
        self.assertEqual([d["code"] for e,d in self.events.events if e=="rejected"], [21])
        self.assertIn("stale_local_hit", [e for e,_ in self.events.events])

    async def test_buffered_clean_notify_precedes_ready_miner_hit(self):
        await self.job()
        # All three frames are readable before the session loop next runs.
        self.send(method="mining.set_difficulty", params=[2_000_000])
        self.notify("new-parent", True)
        self.hit(1, 7)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.hit(2, 8)
        submission = await self.recv_pool()
        self.assertEqual(submission["params"][1], "new-parent")
        self.assertEqual(submission["params"][-1], "00000008")
        self.assertIn(("stale_local_hit", {"sequence": 1}), self.events.events)

    async def test_buffered_nonclean_refresh_preserves_ready_miner_hit(self):
        await self.job()
        self.send(method="mining.set_difficulty", params=[2_000_000])
        self.notify("same-parent", False)
        self.hit(1, 7)
        submission = await self.recv_pool()
        self.assertEqual(submission["params"][1], "first")
        sent = next(r for name, r in self.events.events if name == "submitted")
        self.assertEqual((sent["sequence"], sent["difficulty"]), (1, "1000000"))

    async def test_pool_ack_and_clean_job_progress_while_pool_write_drains(self):
        await self.job()
        release = self.to_pool.stall_next_write()
        self.hit(1, 71)
        sent = await self.recv_pool()
        self.send(id=sent["id"], result=True)
        self.notify("second", True)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.assertEqual(self.events.slots[0], 1)
        self.hit(1, 72)
        self.hit(2, 73)
        release.set()
        self.assertEqual((await self.recv_pool())["params"][-1], "00000049")
        self.assertIn("stale_local_hit", [name for name, _ in self.events.events])

    async def test_slow_miner_coalesces_jobs_and_retains_clean_invalidation(self):
        await self.job()
        release = self.to_worker.stall_next_write()
        self.notify("slow", False)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.notify("clean", True)
        self.notify("latest", False)
        self.hit(1, 81)
        async def wait_for_stale():
            while not any(name == "stale_local_hit" for name, _ in self.events.events):
                await asyncio.sleep(0)
        await asyncio.wait_for(wait_for_stale(), 1)
        self.assertTrue(self.to_worker.sent.empty())
        release.set()
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.hit(3, 82)
        self.assertEqual((await self.recv_pool())["params"][1], "latest")

    async def test_inflight_limit_allows_acks_and_retires_buffered_old_shares(self):
        await self.job()
        for n in range(bridge.MAX_PENDING + 2):
            self.hit(1, n)
        sent = [await self.recv_pool() for _ in range(bridge.MAX_PENDING)]
        self.notify("new", True)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.assertTrue(self.to_pool.sent.empty())
        self.send(id=sent[0]["id"], result=True)
        self.hit(2, 90)
        self.assertEqual((await self.recv_pool())["params"][1], "new")
        self.assertEqual(sum(name == "stale_local_hit" for name, _ in self.events.events), 2)

    async def test_request_reconnect_discards_peer_redirect(self):
        self.send(method="client.reconnect", params=["untrusted.invalid", 1234])
        with self.assertRaisesRegex(bridge.Reconnect, "pool requested reconnect"):
            await self.task

    async def test_exhausted_range_rolls_same_pool_job_without_reusing_en2(self):
        await self.job()
        self.hit(1, 17)
        first = await self.recv_pool()
        self.worker.feed_data(bridge.frame(8, struct.pack("<Q", 1)))
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.hit(2, 17)
        second = await self.recv_pool()
        self.assertEqual(first["params"][1], second["params"][1])
        self.assertNotEqual(first["params"][2], second["params"][2])
        self.assertEqual(len(second["params"][2]), 16)
        self.assertEqual(sum(e == "extranonce_roll" for e, _ in self.events.events), 1)

    async def test_malformed_notification_requires_fresh_subscription(self):
        self.pool.feed_data(b"[]\n")
        with self.assertRaisesRegex(bridge.Reconnect, "invalid protocol frame"):
            await self.task

    async def test_bad_share_fails_closed(self):
        await self.job()
        self.hit(1, 9)
        r = await self.recv_pool()
        self.send(id=r["id"], result=False, error=[23, "bad", None])
        with self.assertRaisesRegex(RuntimeError,"code 23"):
            await self.task

    async def test_late_low_difficulty_reply_preserves_retarget_and_pending_shares(self):
        await self.job()
        self.hit(1, 7)
        self.hit(1, 8)
        old, pending = await self.recv_pool(), await self.recv_pool()
        self.send(method="mining.set_difficulty", params=[2_000_000])
        self.notify("first", False)  # Reused pool job ID, new target and extranonce.
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.send(id=old["id"], result=False, error=[23, "low difficulty", None])
        self.send(id=pending["id"], result=True)
        self.hit(1, 9)
        self.hit(2, 10)
        current = await self.recv_pool()
        self.assertEqual(current["params"][-1], "0000000a")
        self.send(id=current["id"], result=True)
        self.notify("next", False)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.assertEqual(self.events.slots[0], 2)
        rejected = [r for name, r in self.events.events if name == "rejected"]
        self.assertEqual([(r["code"], r["difficulty"], r["current_job_difficulty"]) for r in rejected],
                         [(23, "1000000", "2000000")])
        self.assertFalse(any(name == "unconfirmed" for name, _ in self.events.events))

    async def test_authorization_refusal_stops(self):
        self.send(id=2, result=False, error=[24, "invalid", None])
        with self.assertRaisesRegex(RuntimeError, "refused payout"):
            await self.task

    async def test_timeout_drains_last_ack(self):
        await self.job()
        self.hit(1, 10)
        r = await self.recv_pool()
        self.events.remaining = lambda: 0
        self.send(id=r["id"], result=True)
        await asyncio.wait_for(self.task, 2)
        self.assertEqual(self.events.slots[0], 1)
        self.assertNotIn("unconfirmed", [e for e,_ in self.events.events])


if __name__ == "__main__":
    unittest.main()
