"""Exercise pool selection and probe I/O with in-memory transports."""

import asyncio
import json
import ssl
import unittest
from unittest.mock import AsyncMock, Mock, patch

import metal_pool_endpoints as pools


FIRST = "stratum+tcp://first.example:7804"
SECOND = "stratum+tcp://second.example:7804"
TLS = "stratum+ssl://first.example:7806"
SUBSCRIBED = b'{"id":1,"result":[[],"1212121212121212",8],"error":null}\n'


def socket(*replies):
    reader = asyncio.StreamReader()
    for reply in replies:
        reader.feed_data(reply)
    writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
    return reader, writer


class Endpoints(unittest.TestCase):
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
