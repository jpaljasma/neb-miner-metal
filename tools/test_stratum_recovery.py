"""Offline Stratum fault tests. No external socket is opened."""
import asyncio
from argparse import Namespace
from collections import Counter
import json
from pathlib import Path
import struct
import ssl
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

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
    async def test_mode_switch_round_trip_preserves_live_region_and_ranking(self):
        with TemporaryDirectory() as directory:
            endpoints = ["stratum+tcp://neb.suprnova.cc:7804", "stratum+tcp://stratum-ca.suprnova.cc:7802"]
            args = Namespace(duration=60, test_reconnect=False, pause_file=None, log=Path(directory)/"events.jsonl",
                             pool=endpoints, pool_strategy=pools.STRATUM_STRATEGY)
            monitor = bridge.Monitor(args)
            self.addCleanup(monitor.log.close)
            paths = []
            async def run(args, monitor):
                selector = monitor.pool_selector
                self.assertEqual(selector.strategy, pools.STRATUM_STRATEGY)
                if monitor.connection == 1:
                    selector.selected = endpoints[1]
                else:
                    dial = AsyncMock(return_value=(None, Mock()))
                    await selector.connect(monitor.event, dial=dial)
                    port = 7805 if monitor.connection == 2 else 7802
                    dial.assert_awaited_once_with(f"stratum+tcp://stratum-ca.suprnova.cc:{port}")
                control = monitor.mode_control()
                self.assertNotIn(control.path, paths)
                if monitor.connection == 3:
                    self.assertEqual(selector.endpoints, tuple(endpoints))
                    return
                self.assertEqual(control.target, "SOLO" if monitor.connection == 1 else "PPLNS")
                control.path.touch()
                paths.append(control.path)
                return control

            with patch.object(bridge, "run", run), patch.object(bridge.asyncio, "sleep") as sleep:
                await bridge.supervise(args, monitor)
            sleep.assert_not_awaited()
            self.assertEqual(len(paths), 2)
            self.assertFalse(any(p.exists() for p in paths))

    async def test_planned_switch_prefers_target_without_failure_backoff(self):
        endpoints = ["stratum+tcp://first.example:7804", "stratum+tcp://second.example:7804"]
        monitor = bridge.Monitor(Namespace(duration=60, test_reconnect=False, pause_file=None, log=None,
                                           pool=endpoints))
        monitor.pool_selector.selected = endpoints[0]
        with patch.object(bridge, "run", side_effect=[(endpoints[1], 90.0), None]), \
             patch.object(monitor.pool_selector, "prefer_health_target", wraps=monitor.pool_selector.prefer_health_target) as prefer, \
             patch.object(bridge.asyncio, "sleep") as sleep:
            await bridge.supervise(Namespace(duration=60), monitor)
        prefer.assert_called_once_with(endpoints[1], 90.0)
        self.assertEqual(monitor.connection, 2)
        self.assertFalse(monitor.pool_selector.failures)
        sleep.assert_not_awaited()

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

    async def test_model_cache_renewal_retries_a_pinned_endpoint_even_in_one_share_mode(self):
        args = Namespace(duration=None, test_reconnect=False, pause_file=None, log=None,
                         pool=["stratum+tcp://first.example:7804"])
        monitor = bridge.Monitor(args)
        with patch.object(bridge, "run", side_effect=[bridge.RenewSubscription("model cache reached capacity"), None]) as run, \
             patch.object(monitor.pool_selector, "failed") as failed, patch.object(bridge.asyncio, "sleep"), \
             patch("builtins.print"):
            await bridge.supervise(args, monitor)
        self.assertEqual(run.await_count, 2)
        failed.assert_not_called()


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
        self.health = Mock()
        self.health.due.return_value = False
        self.worker.feed_data(bridge.frame(1, struct.pack("<HB", 1, 15) + b"neb-miner-metal"))
        self.login = "OFFLINE.neb-miner-metal"
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.control = bridge.ModeSwitch("SOLO", Path(temp.name) / "switch")
        self.task = asyncio.create_task(bridge.session((self.pool, self.to_pool),
            (self.worker, self.to_worker), self.login, self.events, self.hints, share_timing=True, health=self.health,
            mode_control=self.control))
        self.subscribe_request = await self.recv_pool()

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
        self.send(method="mining.set_model", params=["cd"*32, 1, "B"*17334+"=="])
        self.notify("first", True)
        self.send(id=2, result=True, error=None)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)  # both models with the job

    def notify(self, job_id, clean, height=None, weights=None, slots=None):
        if height is None:
            height = bridge.MAINNET_COMBINED_FROM + 1
        if weights is None:
            weights, slots = ["ab"*32, "cd"*32], [0, 1]
        self.send(method="mining.notify", params=[job_id, "01"*32, "", "", [], "00000001",
            "dd800000", "00000001", clean, height, weights, slots, "00000001", "02"*32, "00000060"])

    async def positional_models(self):
        """A positional session holding both mainnet models, as Suprnova sends them after activation."""
        self.send(id=1, result=[[], "12"*8, 8], error=None)
        self.assertEqual((await self.recv_pool())["params"][0], self.login)
        self.send(id=2, result=True, error=None)
        self.send(method="mining.set_difficulty", params=[1000000])
        self.send(method="mining.set_model", params=["ab"*32, 0, "A"*17334+"=="])
        self.send(method="mining.set_model", params=["cd"*32, 1, "B"*17334+"=="])

    @staticmethod
    def split_frames(packet):
        chunks = []
        while packet:
            size, = struct.unpack_from("<I", packet)
            chunks.append(packet[4:4 + size])
            packet = packet[4 + size:]
        return chunks

    async def official_subscribe(self):
        self.assertEqual(self.subscribe_request["params"], list(pools.SUBSCRIBE_PARAMS))
        result = dict(session="abcd", extranonce1="12"*4, extranonce2_size=12,
                      chain_id=pools.MAINNET_CHAIN_ID, dataset_hash=pools.MAINNET_DATASET_HASH)
        self.send(id=1, result=result, error=None)
        self.assertEqual((await self.recv_pool())["params"], [self.login, "x"])
        self.send(id=2, result=True, error=None)
        self.send(method="mining.set_target", params=[self.target(40)])

    @staticmethod
    def target(multiplier):
        return ((0x800000 << 167) * multiplier).to_bytes(32, "little").hex()

    def object_fields(self, job_id, **overrides):
        return dict(dict(job_id=job_id, clean=True, version=1, parent="01"*32, time_start=100,
                         time_window=60, bits=0xa7800000, target=self.target(1), share_target=self.target(32),
                         coinbase_prefix="aabb", coinbase_suffix="cc", branch=[], tx_count=1,
                         shares_root="02"*32, height=bridge.MAINNET_COMBINED_FROM, slots=[0, 1],
                         weights_hashes=["ab"*32, "cd"*32], expiry=int(bridge.time.time()) + 300),
                    **overrides)

    def object_models(self):
        # Deliberately reverse arrival order. The job model order is normative.
        self.send(method="mining.set_model", params=[1, "cd"*32, "11"*13000])
        self.send(method="mining.set_model", params=[0, "ab"*32, "22"*13000])

    async def recv_combined(self, serial, clean, work_expiry, digests=("ab", "cd"), payloads=("22", "11")):
        packet = await asyncio.wait_for(self.to_worker.sent.get(), 1)
        chunks = []
        while packet:
            size, = struct.unpack_from("<I", packet)
            chunks.append(packet[4:4 + size])
            packet = packet[4 + size:]
        self.assertEqual([p[0] for p in chunks], [7, 7, 2])
        for index, (digest, packed) in enumerate(zip(digests, payloads)):
            self.assertEqual(chunks[index], bytes([7, index]) + bytes.fromhex(digest*32 + packed*13000))
        job = chunks[2]
        self.assertEqual(struct.unpack_from("<QBI", job, 1), (serial, clean, 1))
        self.assertEqual(struct.unpack_from("<III", job, 46), (100, 60, 0xa7800000))
        self.assertEqual(job[58:90].hex(), self.target(1))
        self.assertEqual(job[90:122].hex(), self.target(40))
        self.assertEqual(job[-4:], struct.pack("<I", work_expiry))
        self.assertEqual(job[122], 13)
        self.assertEqual(job[123:129], bytes.fromhex("aabb" + "12"*4))
        self.assertEqual(job[138], 5)  # Native worker supplies five zero extranonce bytes.
        return job[129:136]

    async def test_official_combined_job_roll_refresh_and_share_use_one_slot(self):
        await self.official_subscribe()
        self.object_models()
        first = self.object_fields("first-combined")
        self.send(method="mining.notify", params=[first])
        tag = await self.recv_combined(1, True, first["expiry"])
        self.worker.feed_data(bridge.frame(8, struct.pack("<Q", 1)))
        roll_tag = await self.recv_combined(2, False, first["expiry"])
        self.assertNotEqual(tag, roll_tag)
        self.hit(2, 17)
        share = await self.recv_pool()
        self.assertEqual(share["params"], [self.login, "first-combined", (roll_tag + bytes(5)).hex(), 100, 17])
        self.worker.feed_data(bridge.frame(4, struct.pack("<Q", 2)))
        self.send(id=share["id"], result=True)
        refresh = self.object_fields("same-models", clean=False)
        self.send(method="mining.notify", params=[refresh])
        await self.recv_combined(3, False, refresh["expiry"])
        self.assertEqual(self.events.slots, Counter({2: 1}))
        self.assertEqual([r["slot"] for e, r in self.events.events if e == "job"], [2, 2, 2])
        submitted, = [r for e, r in self.events.events if e == "submitted"]
        self.assertEqual(submitted["slot"], 2)
        self.assertNotIn("nonce", submitted)
        self.assertIn(("block_candidate", {"sequence": 2, "slot": 2}), self.events.events)
        self.assertTrue(self.to_pool.sent.empty())
        self.assertTrue(self.hints.sent.empty())

    async def test_official_pre_activation_object_job_reconnects(self):
        await self.official_subscribe()
        self.object_models()
        job = self.object_fields("pre-fork", height=bridge.MAINNET_COMBINED_FROM-1, slot=1, weights_hash="cd"*32)
        del job["slots"], job["weights_hashes"]
        self.send(method="mining.notify", params=[job])
        with self.assertRaisesRegex(bridge.Reconnect, "predates combined activation"):
            await self.task
        self.assertTrue(self.to_worker.sent.empty(), "a refused job never reaches the worker")
        self.assertTrue(self.hints.sent.empty())

    async def test_positional_job_at_activation_disconnects_without_reusing_work(self):
        await self.job()
        self.notify("at-fork", True, bridge.MAINNET_COMBINED_FROM, weights="ab"*32, slots=0)
        self.hit(1, 9)
        with self.assertRaisesRegex(bridge.Reconnect, "required combined model set"):
            await self.task
        self.assertTrue(self.to_pool.sent.empty())
        self.assertTrue(self.to_worker.sent.empty())

    async def test_positional_job_below_activation_disconnects_without_reusing_work(self):
        await self.positional_models()
        self.notify("pre-fork", True, bridge.MAINNET_COMBINED_FROM - 1, weights="ab"*32, slots=0)
        with self.assertRaisesRegex(bridge.Reconnect, "predates combined activation"):
            await self.task
        self.assertTrue(self.to_pool.sent.empty())
        self.assertTrue(self.to_worker.sent.empty())

    async def test_positional_combined_job_after_activation_hands_the_worker_both_models(self):
        await self.positional_models()
        height = bridge.MAINNET_COMBINED_FROM + 1
        self.notify("combined", True, height, weights=["ab"*32, "cd"*32], slots=[0, 1])
        chunks = self.split_frames(await asyncio.wait_for(self.to_worker.sent.get(), 1))
        self.assertEqual([c[0] for c in chunks], [7, 7, 2], "both models precede one job frame")
        for index, digest in enumerate(("ab"*32, "cd"*32)):
            self.assertEqual(chunks[index][:34], bytes([7, index]) + bytes.fromhex(digest))
            self.assertEqual(len(chunks[index]), 34 + 13000)
        self.assertEqual(chunks[2][-8:-4], struct.pack("<I", height), "the job names the fork height")
        self.assertEqual([r["slot"] for e, r in self.events.events if e == "job"], [bridge.COMBINED_SLOT])
        self.assertTrue(self.hints.sent.empty(), "a combined job needs no separate TESS prime")
        self.hit(1, 9)
        share = await self.recv_pool()
        self.assertEqual(share["params"][1], "combined")
        self.send(id=share["id"], result=True)
        self.assertEqual([r["slot"] for e, r in self.events.events if e == "submitted"], [bridge.COMBINED_SLOT])

    async def test_positional_combined_job_with_reversed_slots_reconnects(self):
        # The ticket hashes one digest per slot in this order, so an unnormalised pair is refused.
        await self.positional_models()
        self.notify("reversed", True, bridge.MAINNET_COMBINED_FROM + 1, weights=["cd"*32, "ab"*32], slots=[1, 0])
        with self.assertRaisesRegex(bridge.Reconnect, "required combined model set"):
            await self.task
        self.assertTrue(self.to_worker.sent.empty())

    async def test_unknown_weights_cannot_fill_a_combined_job(self):
        await self.official_subscribe()
        self.object_models()
        self.send(method="mining.notify", params=[self.object_fields("missing", weights_hashes=["ef"*32, "ab"*32])])
        with self.assertRaisesRegex(bridge.Reconnect, "invalid protocol"):
            await self.task
        self.assertTrue(self.to_worker.sent.empty())

    async def test_single_model_announcement_can_supply_both_dataset_slots(self):
        await self.official_subscribe()
        self.send(method="mining.set_model", params=[1, "cd"*32, "11"*13000])
        job = self.object_fields("shared-weights", weights_hashes=["cd"*32, "cd"*32])
        self.send(method="mining.notify", params=[job])
        await self.recv_combined(1, True, job["expiry"], digests=("cd", "cd"), payloads=("11", "11"))

    async def test_clean_reorg_to_lower_height_reuses_previous_models_and_retires_old_work(self):
        await self.official_subscribe()
        self.object_models()
        first = self.object_fields("first", height=bridge.MAINNET_COMBINED_FROM + 2)
        self.send(method="mining.notify", params=[first])
        await self.recv_combined(1, True, first["expiry"])
        advanced = self.object_fields("advanced", parent="03"*32, height=first["height"] + 1,
                                      weights_hashes=["ef"*32, "cd"*32])
        self.send(method="mining.set_model", params=[0, "ef"*32, "33"*13000])
        self.send(method="mining.notify", params=[advanced])
        await self.recv_combined(2, True, advanced["expiry"], digests=("ef", "cd"), payloads=("33", "11"))
        reorg = self.object_fields("reorg", parent="04"*32, height=first["height"] - 1)
        self.send(method="mining.notify", params=[reorg])
        self.hit(2, 21)
        await self.recv_combined(3, True, reorg["expiry"])
        self.hit(3, 22)
        share = await self.recv_pool()
        self.assertEqual(share["params"][1::3], ["reorg", 22])
        self.assertIn(("stale_local_hit", {"sequence": 2}), self.events.events)

    async def test_nonclean_job_for_an_old_parent_cannot_resume_stale_work(self):
        await self.official_subscribe()
        self.object_models()
        first = self.object_fields("first")
        self.send(method="mining.notify", params=[first])
        await self.recv_combined(1, True, first["expiry"])
        next_job = self.object_fields("new-parent", parent="03"*32, height=first["height"] + 1)
        self.send(method="mining.notify", params=[next_job])
        await self.recv_combined(2, True, next_job["expiry"])
        self.send(method="mining.notify", params=[dict(first, job_id="stale", clean=False)])
        with self.assertRaisesRegex(bridge.Reconnect, "invalid protocol"):
            await self.task
        self.assertTrue(self.to_worker.sent.empty())

    async def test_old_weights_survive_many_subset_model_updates_for_reorg(self):
        await self.official_subscribe()
        self.object_models()
        first = self.object_fields("first")
        self.send(method="mining.notify", params=[first])
        await self.recv_combined(1, True, first["expiry"])
        advanced = self.object_fields("advanced", parent="03"*32, height=first["height"] + 1,
                                      weights_hashes=["ef"*32, "cd"*32])
        self.send(method="mining.set_model", params=[0, "ef"*32, "33"*13000])
        self.send(method="mining.notify", params=[advanced])
        await self.recv_combined(2, True, advanced["expiry"], digests=("ef", "cd"), payloads=("33", "11"))
        for index in range(10):
            digest = f"{index:02x}"
            self.send(method="mining.set_model", params=[0, digest*32, digest*13000])
        next_job = self.object_fields("new-model", parent="04"*32, height=advanced["height"] + 1,
                                      weights_hashes=["09"*32, "cd"*32])
        self.send(method="mining.notify", params=[next_job])
        await self.recv_combined(3, True, next_job["expiry"], digests=("09", "cd"), payloads=("09", "11"))
        reorg = dict(first, job_id="reorg", parent="05"*32)
        self.send(method="mining.notify", params=[reorg])
        await self.recv_combined(4, True, reorg["expiry"])

    async def test_model_cache_limit_renews_subscription_before_forgetting_a_hash(self):
        with patch.object(bridge, "MAX_OFFICIAL_MODELS", 2):
            await self.official_subscribe()
            self.object_models()
            first = self.object_fields("first")
            self.send(method="mining.notify", params=[first])
            await self.recv_combined(1, True, first["expiry"])
            self.send(method="mining.set_model", params=[1, "ab"*32, "22"*13000])
            refresh = dict(first, job_id="refresh", clean=False)
            self.send(method="mining.notify", params=[refresh])
            await self.recv_combined(2, False, refresh["expiry"])
            self.send(method="mining.set_model", params=[0, "ef"*32, "33"*13000])
            with self.assertRaisesRegex(bridge.RenewSubscription, "model cache reached capacity"):
                await self.task
            self.assertTrue(self.to_worker.sent.empty())

    async def test_expired_old_job_drops_late_hit_after_nonclean_refresh(self):
        await self.official_subscribe()
        self.object_models()
        old = self.object_fields("old")
        self.send(method="mining.notify", params=[old])
        await self.recv_combined(1, True, old["expiry"])
        refresh = dict(old, job_id="fresh", clean=False, expiry=old["expiry"] + 200)
        self.send(method="mining.notify", params=[refresh])
        await self.recv_combined(2, False, refresh["expiry"])
        with patch.object(bridge.time, "time", return_value=old["expiry"]):
            self.hit(1, 12)
            self.hit(2, 13)
            share = await self.recv_pool()
        self.assertEqual(share["params"][1::3], ["fresh", 13])
        self.assertIn(("stale_local_hit", {"sequence": 1}), self.events.events)

    def test_official_decoder_rejects_mixed_duplicate_slots_reversed_incomplete_and_expired_jobs(self):
        failures = (dict(slot=0), dict(weights_hash="ab"*32), dict(slots=[0, 0]),
                    dict(slots=[1, 0]), dict(slots=[False, 1]), dict(weights_hashes=["ab"*32]),
                    dict(expiry=0), dict(share_target=self.target(1)), dict(time_window=-1))
        for changes in failures:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bridge.object_job([self.object_fields("malformed", **changes)], int.from_bytes(
                    bytes.fromhex(self.target(40)), "little"))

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

    async def test_silent_pool_releases_unacknowledged_share(self):
        with patch.object(bridge,"ACK_TIMEOUT_S",0.02):
            await self.job()
            self.hit(1, 2)
            await self.recv_pool()
            with self.assertRaisesRegex(bridge.Reconnect,"acknowledgement timeout"):
                await asyncio.wait_for(self.task, 1)
        self.assertEqual(sum(e=="unconfirmed" for e,_ in self.events.events),1)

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
        self.assertEqual(self.events.slots[bridge.COMBINED_SLOT], 1)
        self.assertEqual([d["code"] for e,d in self.events.events if e=="rejected"], [21])
        self.assertIn("stale_local_hit", [e for e,_ in self.events.events])

    async def test_mode_change_waits_for_submitted_share_and_blocks_new_work(self):
        await self.job()
        self.hit(1, 10)
        share = await self.recv_pool()
        self.control.path.touch()
        async with asyncio.timeout(3):
            while not any(event == "pool_mode_switch" for event, _ in self.events.events):
                await asyncio.sleep(0.02)
        self.assertIn(("pool_mode_switch", {"target": "SOLO", "awaiting": 1}), self.events.events)
        self.hit(1, 11)
        self.notify("second", True)
        self.send(id=share["id"], result=True)
        self.assertEqual(await asyncio.wait_for(self.task, 1), self.control)
        self.assertEqual(self.events.slots[2], 1)
        self.assertTrue(self.to_pool.sent.empty())
        self.assertTrue(self.to_worker.sent.empty())
        self.assertNotIn("unconfirmed", [name for name, _ in self.events.events])

    @patch.object(bridge, "JOB_TIMEOUT_S", 0.2)
    async def test_health_probes_run_alongside_mining_and_switch_drains_pool_replies(self):
        checking, release = asyncio.Event(), asyncio.Event()
        target = "stratum+tcp://second.example:7804"
        async def check(_event):
            checking.set()
            await release.wait()
            return target, 83.5
        self.health.due.side_effect = lambda now: self.health.note_rejection.called and not checking.is_set()
        self.health.check = check
        self.health.selector.selected = "stratum+tcp://first.example:7804"
        await self.job()
        self.hit(1, 10)
        a = await self.recv_pool()
        self.send(id=a["id"], result=False, error=[21, "stale", None])
        await asyncio.wait_for(checking.wait(), 1)
        self.assertEqual(self.health.note_rejection.call_args.args[:2], (21, "first"))
        self.notify("second", True)
        await asyncio.wait_for(self.to_worker.sent.get(), 1)
        self.hit(2, 11)
        b = await self.recv_pool()
        release.set()
        self.hit(2, 12)
        await asyncio.sleep(0.25)
        self.assertFalse(self.task.done())
        self.assertTrue(self.to_pool.sent.empty())
        self.send(id=b["id"], result=True)
        self.assertEqual(await asyncio.wait_for(self.task, 1), (target, 83.5))
        self.health.note_accepted.assert_called_once()
        events = [name for name, _ in self.events.events]
        self.assertLess(events.index("accepted"), events.index("pool_health_switch"))
        self.assertNotIn("unconfirmed", events)

    async def test_disconnect_cancels_an_unfinished_health_round(self):
        checking, cancelled = asyncio.Event(), asyncio.Event()
        async def check(_event):
            checking.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
        self.health.due.side_effect = lambda now: self.health.note_rejection.called
        self.health.check = check
        await self.job()
        self.hit(1, 9)
        a = await self.recv_pool()
        self.send(id=a["id"], result=False, error=[21, "stale", None])
        await asyncio.wait_for(checking.wait(), 1)
        self.pool.feed_eof()
        with self.assertRaises(ConnectionError):
            await asyncio.wait_for(self.task, 1)
        self.assertTrue(cancelled.is_set())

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
        self.assertEqual(self.events.slots[bridge.COMBINED_SLOT], 1)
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
        self.health.note_rejection.assert_not_called()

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
        self.assertEqual(self.events.slots[bridge.COMBINED_SLOT], 2)
        rejected = [r for name, r in self.events.events if name == "rejected"]
        self.assertEqual([(r["code"], r["difficulty"], r["current_job_difficulty"]) for r in rejected],
                         [(23, "1000000", "2000000")])
        self.assertEqual(self.health.note_rejection.call_args.args[:2], (23, "first"))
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
        self.assertEqual(self.events.slots[bridge.COMBINED_SLOT], 1)
        self.assertNotIn("unconfirmed", [e for e,_ in self.events.events])


if __name__ == "__main__":
    unittest.main()
