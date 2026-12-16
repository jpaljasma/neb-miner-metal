"""Exercise pool selection and probe I/O with in-memory transports."""

import asyncio
import json
import ssl
import unittest
from unittest.mock import AsyncMock, Mock, patch

import metal_pool_endpoints as pools


FIRST = "stratum+tcp://first.example:7804"
SECOND = "stratum+tcp://second.example:7804"
THIRD = "stratum+tcp://third.example:7804"
TLS = "stratum+ssl://first.example:7806"
SUBSCRIBED = b'{"id":1,"result":[[],"1212121212121212",8],"error":null}\n'


def socket(*replies):
    reader = asyncio.StreamReader()
    for reply in replies:
        reader.feed_data(reply)
    writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
    return reader, writer


class Endpoints(unittest.TestCase):
    def test_payout_switch_only_changes_official_ports(self):
        for scheme, initial, other in (("tcp", 7804, 7805), ("tcp", 7805, 7804),
                                       ("ssl", 7806, 7807), ("ssl", 7807, 7806),
                                       ("tcp", 7801, 7805), ("tcp", 7802, 7805), ("tcp", 7803, 7805)):
            endpoints = pools.pool_endpoints(template=f"stratum+{scheme}://neb.suprnova.cc:{initial}")
            modes = pools.payout_pools(endpoints)
            current = "SOLO" if initial in (7805, 7807) else "PPLNS"
            self.assertEqual(modes[current], endpoints)
            self.assertEqual(modes[pools.OTHER_MODE[current]],
                             tuple(f"stratum+{scheme}://{host}:{other}" for host in pools.SUPRNOVA_HOSTS))
        self.assertFalse(pools.payout_pools((FIRST,)))
        self.assertFalse(pools.payout_pools((endpoints[0], FIRST)))

    def test_mainnet_object_subscription_checks_both_pins_and_extranonce_range(self):
        result = dict(session="abcd", extranonce1="12"*4, extranonce2_size=12,
                      chain_id=pools.MAINNET_CHAIN_ID, dataset_hash=pools.MAINNET_DATASET_HASH)
        self.assertEqual(pools.subscription(dict(result=result)), (b"\x12"*4, 12, True))
        for wrong in (dict(chain_id="00"*32), dict(dataset_hash="00"*32), dict(extranonce1="12"*8),
                      dict(extranonce2_size=3), dict(extranonce2_size=29), dict(session="")):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                pools.subscription(dict(result=dict(result, **wrong)))

    def test_default_and_template_cover_the_same_regional_hosts(self):
        defaults = pools.pool_endpoints()
        self.assertEqual(defaults, tuple(f"stratum+tcp://{host}:7804" for host in pools.SUPRNOVA_HOSTS))
        self.assertEqual(len(defaults), 8)
        expanded = pools.pool_endpoints(template="stratum+ssl://stratum-ca.suprnova.cc:7807")
        self.assertEqual(expanded, tuple(f"stratum+ssl://{host}:7807" for host in pools.SUPRNOVA_HOSTS))
        self.assertEqual(pools.pool_endpoints([FIRST, FIRST]), (FIRST,))
        self.assertEqual(pools.pool_endpoints(["stratum+tcp://[::1]:7804"]), ("stratum+tcp://[::1]:7804",))

    def test_rejects_invalid_urls_and_an_implicit_transport_downgrade(self):
        for invalid in ("stratum+tcp://worker@first.example:7804", "stratum+tcp://first.example:0",
                        "stratum+tcp://first.example:65536", "stratum+tcp://first.example:7804/extra"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                pools.pool_endpoints([invalid])
        with self.assertRaisesRegex(ValueError, "same transport"):
            pools.pool_endpoints([FIRST, TLS])
        with self.assertRaisesRegex(ValueError, "official Suprnova"):
            pools.pool_endpoints(template=FIRST)

    def test_rejects_official_port_mismatches_and_payout_changes(self):
        for scheme, pplns, solo in (("stratum+tcp", 7804, 7805), ("stratum+ssl", 7806, 7807)):
            with self.subTest(scheme=scheme), self.assertRaisesRegex(ValueError, "PPLNS or SOLO"):
                pools.pool_endpoints([f"{scheme}://neb.suprnova.cc:{pplns}",
                                      f"{scheme}://stratum-us.suprnova.cc:{solo}"])
        for invalid in ("stratum+tcp://neb.suprnova.cc:7806", "stratum+ssl://stratum-ca.suprnova.cc:7805",
                        "stratum+tcp://neb.suprnova.cc.:7806", "stratum+tcp://neb.suprnova.cc:9000"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "official Suprnova NEB ports"):
                    pools.pool_endpoints([invalid])
                with self.assertRaisesRegex(ValueError, "official Suprnova NEB ports"):
                    pools.pool_endpoints(template=invalid)


class Probe(unittest.IsolatedAsyncioTestCase):
    async def test_tcp_probe_writes_no_protocol_and_closes(self):
        conn = socket()
        with patch.object(pools.asyncio, "open_connection", return_value=conn) as dial:
            measurement = await pools.probe_endpoint(TLS, "LowestTCPLatency")
        dial.assert_awaited_once_with("first.example", 7806, limit=pools.STREAM_LIMIT)
        self.assertIsNotNone(measurement.tcp_ms)
        self.assertIsNone(measurement.stratum_ms)
        conn[1].write.assert_not_called()
        conn[1].close.assert_called_once()

    async def test_verified_tls_stratum_probe_sends_only_subscribe(self):
        conn = socket(b'{"id":null,"method":"mining.set_difficulty","params":[1]}\n', SUBSCRIBED)
        with patch.object(pools.asyncio, "open_connection", return_value=conn) as dial:
            measurement = await pools.probe_endpoint(TLS, "LowestStratumLatency")
        options = dial.await_args.kwargs
        self.assertEqual(options["server_hostname"], "first.example")
        self.assertTrue(options["ssl"].check_hostname)
        self.assertEqual(options["ssl"].verify_mode, ssl.CERT_REQUIRED)
        self.assertIsNotNone(measurement.stratum_ms)
        conn[1].write.assert_called_once()
        payload = json.loads(conn[1].write.call_args.args[0])
        self.assertEqual(payload, {"id": 1, "method": "mining.subscribe", "params": list(pools.SUBSCRIBE_PARAMS)})
        conn[1].close.assert_called_once()

    async def test_invalid_reply_and_cancelled_read_close_probe(self):
        invalid = socket(b'{"id":1,"result":[[],"bad",8]}\n')
        with patch.object(pools, "open_pool", return_value=invalid), self.assertRaises(ValueError):
            await pools.probe_endpoint(FIRST, "LowestStratumLatency")
        invalid[1].close.assert_called_once()

        silent = socket()
        with patch.object(pools, "open_pool", return_value=silent), self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(pools.probe_endpoint(FIRST, "LowestStratumLatency"), 0.01)
        silent[1].close.assert_called_once()

    async def test_unauthenticated_read_stops_at_message_cap(self):
        noise = b'{"id":null,"method":"mining.set_difficulty","params":[1]}\n'
        conn = socket(*(noise for _ in range(pools.PROBE_MAX_LINES)), SUBSCRIBED)
        with patch.object(pools, "open_pool", return_value=conn), self.assertRaisesRegex(ValueError, "missing"):
            await pools.probe_endpoint(FIRST, "LowestStratumLatency")
        conn[1].close.assert_called_once()


class Selection(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_pin_avoids_probes(self):
        event, dial = Mock(), AsyncMock(return_value=socket())
        selector = pools.PoolSelector((FIRST,), "LeastBusy")
        with patch.object(pools, "probe_endpoint") as probe:
            self.assertIs(await selector.connect(event, dial), dial.return_value)
        probe.assert_not_called()
        dial.assert_awaited_once_with(FIRST)
        event.assert_called_once_with("pool_selected", endpoint=FIRST, strategy="LeastBusy", metric="pinned")

    async def test_latency_choices_and_proxy_have_distinct_scores(self):
        candidates = (FIRST, SECOND, "stratum+tcp://third.example:7804")
        measurements = dict(zip(candidates, (pools.Measurement(10, 30), pools.Measurement(15, 20),
                                              pools.Measurement(40, 41))))

        async def measure(endpoint, _strategy):
            return measurements[endpoint]

        with patch.object(pools, "probe_endpoint", side_effect=measure):
            for strategy, expected in zip(pools.STRATEGIES, candidates):
                event, dial = Mock(), AsyncMock(return_value=socket())
                selector = pools.PoolSelector(candidates, strategy)
                await selector.connect(event, dial)
                dial.assert_awaited_once_with(expected)
                self.assertEqual(event.call_args.kwargs["metric"], pools.METRICS[strategy])
                if strategy == "LeastBusy":
                    self.assertEqual(event.call_args.kwargs["application_responsiveness_proxy_ms"], 1)
                    selector.failed()
                    await selector.connect(event, dial)
                    self.assertEqual(dial.await_args.args, (SECOND,))

    async def test_ties_use_configured_order_then_retry_failed_mining_dial(self):
        event, dial = Mock(), AsyncMock(side_effect=[ssl.SSLCertVerificationError(), socket()])
        endpoints = (TLS, "stratum+ssl://second.example:7806")
        selector = pools.PoolSelector(endpoints, pools.DEFAULT_STRATEGY)
        with patch.object(pools, "probe_endpoint", return_value=pools.Measurement(tcp_ms=10)):
            await selector.connect(event, dial)
        self.assertEqual([call.args[0] for call in dial.await_args_list], list(endpoints))
        self.assertEqual(selector.selected, endpoints[1])

    async def test_no_successful_probe_does_not_guess(self):
        event, dial = Mock(), AsyncMock()
        selector = pools.PoolSelector((FIRST, SECOND), pools.DEFAULT_STRATEGY)
        with patch.object(pools, "probe_endpoint", side_effect=OSError), self.assertRaises(ConnectionError):
            await selector.connect(event, dial)
        dial.assert_not_called()
        self.assertEqual(event.call_args.args, ("pool_selection_failed",))

    async def test_reconnect_prefers_untried_endpoint_over_two_faster_failures(self):
        endpoints = (FIRST, SECOND, "stratum+tcp://third.example:7804")
        measurements = [pools.Measurement(ms, 2*ms) for ms in (3, 7, 10)]
        for strategy in pools.STRATEGIES:
            with self.subTest(strategy=strategy):
                event, dial = Mock(), AsyncMock(return_value=socket())
                selector = pools.PoolSelector(endpoints, strategy)
                with patch.object(pools, "probe_endpoint", side_effect=measurements * 3):
                    for endpoint in endpoints:
                        await selector.connect(event, dial)
                        self.assertEqual(selector.selected, endpoint)
                        selector.failed()
                self.assertEqual([call.args[0] for call in dial.await_args_list], list(endpoints))

    async def test_probes_run_in_parallel_up_to_the_limit(self):
        event = Mock()
        running, peak = 0, 0

        async def measure(_endpoint, _strategy):
            nonlocal running, peak
            running += 1
            peak = max(running, peak)
            await asyncio.sleep(0)
            running -= 1
            return pools.Measurement(tcp_ms=1)

        selector = pools.PoolSelector(pools.pool_endpoints(), pools.DEFAULT_STRATEGY)
        with patch.object(pools, "PROBE_CONCURRENCY", 2), patch.object(pools, "probe_endpoint", side_effect=measure):
            ranked = await selector.ranked(event)
        self.assertEqual(peak, 2)
        self.assertEqual([endpoint for endpoint, _ in ranked], list(selector.endpoints))

    async def test_health_preference_is_consumed_and_reports_subscription_metric(self):
        endpoints = (TLS, "stratum+ssl://second.example:7806")
        selector = pools.PoolSelector(endpoints, "LeastBusy")
        selector.selected = TLS
        event, dial = Mock(), AsyncMock(return_value=socket())
        clock = Mock(monotonic=Mock(return_value=100))
        with patch.object(pools, "time", clock), patch.object(pools, "probe_endpoint") as probe:
            self.assertTrue(selector.prefer_health_target(endpoints[1], 20.1256))
            await selector.connect(event, dial)
            probe.assert_not_called()
            dial.assert_awaited_once_with(endpoints[1])
            event.assert_called_once_with("pool_selected", strategy=pools.STRATUM_STRATEGY, endpoint=endpoints[1],
                                          metric="stratum_subscribe_ms", reason="rejection_health",
                                          stratum_subscribe_ms=20.126, consecutive_failures=0)

            clock.monotonic.return_value = 699
            self.assertFalse(selector.prefer_health_target(TLS, 15))
            probe.side_effect = [pools.Measurement(10, 20), pools.Measurement(10, 40)]
            await selector.connect(event, dial)
            self.assertEqual(selector.selected, TLS)
            self.assertEqual(event.call_args.kwargs["strategy"], "LeastBusy")

            clock.monotonic.return_value = 700
            self.assertFalse(selector.prefer_health_target(FIRST, 10))
            self.assertTrue(selector.prefer_health_target(endpoints[1], 15))

    async def test_failed_health_dial_uses_normal_ranking_without_retrying_target(self):
        selector = pools.PoolSelector((FIRST, SECOND, THIRD), pools.DEFAULT_STRATEGY)
        selector.selected = FIRST
        self.assertTrue(selector.prefer_health_target(SECOND, 30))
        event = Mock()
        dial = AsyncMock(side_effect=[OSError, socket()])
        probe = AsyncMock(side_effect=[pools.Measurement(tcp_ms=8), pools.Measurement(tcp_ms=3)])
        with patch.object(pools, "probe_endpoint", probe):
            await selector.connect(event, dial)
        self.assertEqual([call.args[0] for call in dial.await_args_list], [SECOND, THIRD])
        self.assertEqual([call.args for call in probe.await_args_list],
                         [(FIRST, pools.DEFAULT_STRATEGY), (THIRD, pools.DEFAULT_STRATEGY)])
        self.assertEqual(event.call_args.kwargs["strategy"], pools.DEFAULT_STRATEGY)
        self.assertEqual(selector.failures[SECOND], 1)


class HealthPolicy(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.selector = pools.PoolSelector((FIRST, SECOND, THIRD), "LeastBusy")
        self.selector.selected = FIRST
        self.health = pools.PoolHealth(self.selector)
        self.clock = Mock(monotonic=Mock())
        self.event = Mock()

    async def round(self, now, *times):
        self.assertTrue(self.health.due(now))
        self.clock.monotonic.return_value = now
        measurements = [pools.Measurement(stratum_ms=ms) if isinstance(ms, (int, float)) else ms for ms in times]
        probe = AsyncMock(side_effect=measurements)
        with patch.object(pools, "time", self.clock), patch.object(pools, "probe_endpoint", probe):
            result = await self.health.check(self.event)
        self.assertEqual([call.args for call in probe.await_args_list],
                         [(endpoint, pools.STRATUM_STRATEGY) for endpoint in self.selector.eligible_endpoints()])
        return result

    def stale_replies_across_jobs(self):
        self.health.note_rejection(21, "job-a", 10)
        self.health.note_rejection(21, "job-a", 11)
        self.health.note_rejection(21, "job-b", 12)

    async def test_periodic_switch_without_rejections_and_cooldown(self):
        self.selector.strategy = pools.STRATUM_STRATEGY
        self.assertFalse(self.health.due(0))
        self.assertFalse(self.health.due(59))
        self.assertIsNone(await self.round(60, 100, 90, 140))
        self.assertEqual(self.event.call_args.kwargs["trigger"], "periodic_latency")
        self.assertEqual(self.event.call_args.kwargs["wins_required"], 3)
        self.assertIsNone(await self.round(120, 110, 96, 130))
        self.assertEqual(await self.round(180, 120, 104, 160), (SECOND, 104))
        with patch.object(pools, "time", self.clock):
            self.assertTrue(self.selector.prefer_health_target(SECOND, 104))
        await self.selector.connect(self.event, AsyncMock(return_value=socket()))
        self.assertEqual(self.event.call_args.kwargs["reason"], "latency_health")
        self.health = pools.PoolHealth(self.selector)
        self.assertFalse(self.health.due(180))
        for now in range(240, 780, 60):
            self.assertIsNone(await self.round(now, 70, 100, 140))
            self.assertEqual(self.event.call_args.kwargs["cooldown_s"], 780 - now)
        self.assertEqual(await self.round(780, 70, 100, 140), (FIRST, 70))

    async def test_periodic_switch_needs_both_margins_and_same_unique_winner(self):
        self.selector.strategy = pools.STRATUM_STRATEGY
        self.assertFalse(self.health.due(0))
        for now, times, streak in [
                (60, (70, 61, 100), 0), (120, (200, 181, 230), 0),
                (180, (100, 70, 110), 1), (240, (100, 70, 60), 1),
                (300, (100, 60, 60), 0), (360, (100, 70, 80), 1),
                (420, (RuntimeError, 70, 80), 0), (480, (100, 70, 80), 1),
                (660, (100, 70, 80), 1), (720, (60, 70, 80), 0)]:
            self.assertIsNone(await self.round(now, *times))
            self.assertEqual(self.event.call_args.kwargs["consecutive_better"], streak)

    def test_no_periodic_probes_with_only_one_eligible_region(self):
        for endpoints in [(FIRST,), (FIRST, SECOND)]:
            selector = pools.PoolSelector(endpoints, pools.STRATUM_STRATEGY)
            selector.selected = FIRST
            selector.authorization_refusals.add(SECOND)
            health = pools.PoolHealth(selector)
            self.assertFalse(health.due(0))
            self.assertFalse(health.due(60))

    async def test_stratum_latency_detects_sparse_stales_across_probe_windows(self):
        self.selector.strategy = pools.STRATUM_STRATEGY
        self.health.note_rejection(21, "a", 0)
        self.assertIsNone(await self.round(1, 150, 80, 200))
        self.assertIsNone(await self.round(301, 100, 125, 200))
        for n in range(98):
            self.health.note_accepted(n + 400)
        self.health.note_rejection(21, "b", 900)
        self.assertIsNone(await self.round(900, 150, 80, 200))
        self.assertEqual(await self.round(960, 150, 80, 200), (SECOND, 80))
        self.health.note_accepted(961)
        self.assertFalse(self.health.stale_pressure(961))

    async def test_two_win_switch_needs_recent_stales_on_distinct_jobs(self):
        self.selector.strategy = pools.STRATUM_STRATEGY
        self.health.note_rejection(21, "a", 0)
        self.health.note_rejection(21, "a", 60)
        self.health.note_rejection(23, "b", 61)
        self.assertIsNone(await self.round(61, 150, 80, 200))
        self.assertIsNone(await self.round(121, 150, 80, 200))
        self.assertIsNone(await self.round(400, 100, 125, 200))
        self.health.note_rejection(21, "b", 1800)
        self.assertIsNone(await self.round(1800, 150, 80, 200))
        self.assertIsNone(await self.round(1860, 150, 80, 200))

    async def test_health_probes_are_immediate_periodic_and_stop_after_quiet(self):
        self.assertFalse(self.health.due(0))
        self.health.note_rejection(22, "job-a", 1)
        self.assertFalse(self.health.due(1))
        self.health.note_rejection(23, "job-a", 10)
        self.assertIsNone(await self.round(10, 100, 40, 120))
        self.assertFalse(self.health.due(10))
        self.assertFalse(self.health.due(69))
        self.assertIsNone(await self.round(70, 100, 40, 120))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 2)
        self.assertFalse(self.health.due(310))
        self.health.note_rejection(23, "job-b", 310)
        self.assertIsNone(await self.round(310, 100, 40, 120))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 1)

    async def test_migration_needs_three_recent_stale_replies_across_upstream_jobs(self):
        self.health.note_rejection(21, "job-a", 10)
        self.health.note_rejection(21, "job-a", 11)
        self.health.note_rejection(21, "job-a", 12)
        self.health.note_rejection(23, "job-b", 13)
        self.assertIsNone(await self.round(13, 100, 40, 120))
        self.assertIsNone(await self.round(73, 100, 40, 120))
        self.assertEqual(self.event.call_args.kwargs["stale_count"], 3)
        self.health.note_rejection(23, "job-c", 309)
        self.health.note_rejection(21, "job-b", 310)
        self.assertIsNone(await self.round(311, 100, 40, 120))
        self.assertEqual(self.event.call_args.kwargs["stale_count"], 2)
        self.health.note_rejection(21, "job-c", 372)
        self.health.note_rejection(21, "job-b", 373)
        self.assertEqual(await self.round(373, 100, 40, 120), (SECOND, 40))
        self.assertEqual(self.event.call_args.kwargs["stale_count"], 3)

    async def test_both_latency_margins_and_one_repeated_challenger_are_required(self):
        self.stale_replies_across_jobs()
        self.assertIsNone(await self.round(12, 200, 165, 300))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 0)
        self.assertIsNone(await self.round(72, 40, 25, 50))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 0)
        self.assertIsNone(await self.round(132, 100, 80, 150))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 1)
        self.assertIsNone(await self.round(192, 100, 80, 60))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 1)
        self.assertEqual(await self.round(252, 100, 80, 60), (THIRD, 60))
        self.event.assert_called_with("pool_health_check", current=FIRST, best=THIRD, current_ms=100,
                                      best_ms=60, healthy=3, total=3, consecutive_better=2, stale_count=3,
                                      metric="stratum_subscribe_ms", trigger="share_rejection")
        self.assertEqual(self.selector.selected, FIRST)
        self.assertEqual(self.selector.failures, {})

    async def test_missing_active_probe_resets_streak_and_cooldown_blocks_switch(self):
        self.stale_replies_across_jobs()
        self.assertIsNone(await self.round(12, 100, 40, 120))
        self.assertIsNone(await self.round(72, RuntimeError, 40, 120))
        self.assertIsNone(self.event.call_args.kwargs["current_ms"])
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 0)
        self.event.assert_any_call("pool_health_probe", endpoint=FIRST, strategy=pools.STRATUM_STRATEGY,
                                   outcome="failed", reason="RuntimeError", metric="stratum_subscribe_ms",
                                   trigger="share_rejection")
        self.assertIsNone(await self.round(132, 100, 40, 120))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 1)
        self.selector.health_switch_after = 250
        self.assertIsNone(await self.round(192, 100, 40, 120))
        self.assertEqual(await self.round(252, 100, 40, 120), (SECOND, 40))

    async def test_refused_endpoints_are_excluded_and_pins_still_get_diagnostics(self):
        self.selector.authorization_refusals.add(THIRD)
        self.stale_replies_across_jobs()
        self.assertIsNone(await self.round(12, 100, 40))
        self.assertEqual(self.event.call_args.kwargs["total"], 2)

        self.selector = pools.PoolSelector((FIRST,), pools.DEFAULT_STRATEGY)
        self.selector.selected = FIRST
        self.health = pools.PoolHealth(self.selector)
        self.stale_replies_across_jobs()
        self.assertIsNone(await self.round(12, 100))
        self.assertIsNone(await self.round(72, 100))
        self.assertEqual(self.event.call_args.kwargs["best"], FIRST)
        self.assertEqual(self.event.call_args.kwargs["total"], 1)
        self.assertFalse(self.selector.prefer_health_target(SECOND, 10))

    async def test_nonfinite_latencies_fail_the_probe(self):
        self.stale_replies_across_jobs()
        self.assertIsNone(await self.round(12, float("nan"), 40, float("inf")))
        self.assertEqual(self.event.call_args.kwargs["healthy"], 1)
        self.assertIsNone(self.event.call_args.kwargs["current_ms"])
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 0)

    async def test_tied_challengers_reset_streak(self):
        self.stale_replies_across_jobs()
        self.assertIsNone(await self.round(12, 100, 40, 50))
        self.assertIsNone(await self.round(72, 100, 40, 40))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 0)
        self.assertIsNone(await self.round(132, 100, 40, 50))
        self.assertEqual(self.event.call_args.kwargs["consecutive_better"], 1)
