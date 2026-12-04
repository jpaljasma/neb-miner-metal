"""Choose a Suprnova Stratum endpoint before the adapter starts mining."""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
import json
from pathlib import Path
import ssl
import time
from urllib.parse import urlsplit

from suprnova_stats import API_HOST, STRATUM_HOSTS


# https://neb.suprnova.cc/StartMining.html, Stratum Servers
SUPRNOVA_HOSTS = tuple(sorted(STRATUM_HOSTS))
SUPRNOVA_PORTS = {
    "stratum+tcp": {7801: "PPLNS", 7802: "PPLNS", 7803: "PPLNS", 7804: "PPLNS", 7805: "SOLO"},
    "stratum+ssl": {7806: "PPLNS", 7807: "SOLO"},
}
DEFAULT_STRATEGY = "LowestTCPLatency"
STRATEGIES = (DEFAULT_STRATEGY, "LowestStratumLatency", "LeastBusy")
METRICS = {
    DEFAULT_STRATEGY: "tcp_connect_ms",
    "LowestStratumLatency": "stratum_subscribe_ms",
    "LeastBusy": "application_responsiveness_proxy",
}
MINER_AGENT = "neb-miner-metal/1.0.9+combined30420"
SUBSCRIBE_PARAMS = (MINER_AGENT, "neb-pool/1")
MAINNET_CHAIN_ID = "da2f5af7bb4c5e2bcc8d558b2f4f01d4c88557a943e6cff9cd035638fe9439ae"
# The native Metal worker independently pins the dataset file it opens.
MAINNET_DATASET_HASH = "790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72"
PROBE_TIMEOUT_S = 4
PROBE_CONCURRENCY = 8
PROBE_MAX_LINES = 16
STREAM_LIMIT = 262144


def endpoint_url(endpoint):
    try:
        url = urlsplit(endpoint)
        valid = (url.scheme in SUPRNOVA_PORTS and url.hostname and url.port
                 and url.username is None and url.password is None and not (url.path or url.query or url.fragment)
                 and not any(char.isspace() for char in endpoint))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("expected stratum+tcp://host:port or stratum+ssl://host:port")
    if url.hostname.rstrip(".") in STRATUM_HOSTS and url.port not in SUPRNOVA_PORTS[url.scheme]:
        raise ValueError("official Suprnova NEB ports are 7804 (PPLNS) or 7805 (SOLO) over TCP, "
                         "and 7806 (PPLNS) or 7807 (SOLO) over TLS")
    return url


def pool_endpoints(explicit=None, template=None):
    """Normalize an explicit candidate list or expand one official regional template."""
    if explicit and template is not None:
        raise ValueError("choose explicit pool URLs or an official pool template")
    if explicit:
        urls = [endpoint_url(endpoint) for endpoint in ([explicit] if isinstance(explicit, str) else explicit)]
        if len({url.scheme for url in urls}) != 1:
            raise ValueError("pool endpoints must use the same transport")
        reward_schemes = {SUPRNOVA_PORTS[url.scheme][url.port] for url in urls if url.hostname.rstrip(".") in STRATUM_HOSTS}
        if len(reward_schemes) > 1:
            raise ValueError("choose either official Suprnova PPLNS or SOLO pool endpoints")
        endpoints = []
        for url in urls:
            host = url.hostname
            if host.rstrip(".") in STRATUM_HOSTS:
                host = host.rstrip(".")
            elif ":" in host:
                host = f"[{host}]"
            endpoints.append(f"{url.scheme}://{host}:{url.port}")
        return tuple(dict.fromkeys(endpoints))
    url = endpoint_url(template if template is not None else f"stratum+tcp://{API_HOST}:7804")
    if url.hostname.rstrip(".") not in STRATUM_HOSTS:
        raise ValueError("pool template must use an official Suprnova NEB host")
    return tuple(f"{url.scheme}://{host}:{url.port}" for host in SUPRNOVA_HOSTS)


async def open_pool(endpoint):
    url = endpoint_url(endpoint)
    options = {}
    if url.scheme == "stratum+ssl":
        ctx = ssl.create_default_context()
        ca_file = Path("/etc/ssl/cert.pem")
        if not ctx.get_ca_certs() and ca_file.is_file():
            ctx.load_verify_locations(cafile=str(ca_file))
        options = dict(ssl=ctx, server_hostname=url.hostname)
    return await asyncio.wait_for(asyncio.open_connection(url.hostname, url.port, limit=STREAM_LIMIT, **options), 12)


def write_request(writer, number, method, params):
    writer.write((json.dumps(dict(id=number, method=method, params=params)) + "\n").encode())


def subscription(message):
    result = message.get("result")
    if isinstance(result, dict) and not message.get("error"):
        size = result.get("extranonce2_size")
        if (result.get("chain_id") != MAINNET_CHAIN_ID or result.get("dataset_hash") != MAINNET_DATASET_HASH
                or type(size) is not int or not 4 <= size <= 28
                or not isinstance(result.get("session"), str) or not bytes.fromhex(result["session"])
                or not isinstance(result.get("extranonce1"), str) or len(result["extranonce1"]) != 8):
            raise ValueError("invalid mainnet neb-pool/1 subscription")
        extra = bytes.fromhex(result["extranonce1"])
        if len(extra) != 4:
            raise ValueError("unexpected neb-pool/1 extranonce size")
        return extra, size, True
    if (message.get("error") or not isinstance(result, list) or len(result) != 3
            or not isinstance(result[1], str)
            or type(result[2]) is not int or result[2] != 8):
        raise ValueError("invalid NEB subscription response")
    extra = bytes.fromhex(result[1])
    if len(extra) != 8:
        raise ValueError("unexpected NEB extranonce size")
    return extra, result[2], False


async def read_probe_subscription(reader, writer):
    write_request(writer, 1, "mining.subscribe", SUBSCRIBE_PARAMS)
    await writer.drain()
    for _ in range(PROBE_MAX_LINES):
        line = await reader.readline()
        if not line.endswith(b"\n"):
            raise ConnectionError("pool closed during subscription probe")
        message = json.loads(line)
        if not isinstance(message, dict):
            raise ValueError("invalid subscription probe message")
        if type(message.get("id")) is int and message["id"] == 1 and not message.get("method"):
            subscription(message)
            return
    raise ValueError("subscription response missing from probe messages")


async def close_probe(writer):
    writer.close()
    try:
        await asyncio.wait_for(writer.wait_closed(), 0.25)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        writer.transport.abort()
        # The probe can be cancelled by the supervisor's watchdog.
        raise


@dataclass(frozen=True)
class Measurement:
    tcp_ms: float | None = None
    stratum_ms: float | None = None

    def proxy_ms(self):
        # Subtraction estimates the extra subscription round trip and processing
        # above a TCP baseline. The result is a responsiveness proxy.
        return max(0, self.stratum_ms - self.tcp_ms)


async def probe_endpoint(endpoint, strategy):
    url = endpoint_url(endpoint)
    writer = None
    tcp_ms = None
    try:
        if strategy != "LowestStratumLatency":
            start = time.monotonic()
            reader, writer = await asyncio.open_connection(url.hostname, url.port, limit=STREAM_LIMIT)
            tcp_ms = (time.monotonic() - start) * 1000
            if strategy == DEFAULT_STRATEGY:
                return Measurement(tcp_ms=tcp_ms)
        if writer is not None and url.scheme == "stratum+ssl":
            # The TCP baseline sends no data. The Stratum request uses verified TLS.
            baseline, writer = writer, None
            with suppress(OSError, asyncio.TimeoutError):
                await close_probe(baseline)
        if writer is None:
            reader, writer = await open_pool(endpoint)
        start = time.monotonic()
        await read_probe_subscription(reader, writer)
        return Measurement(tcp_ms=tcp_ms, stratum_ms=(time.monotonic() - start) * 1000)
    finally:
        if writer is not None:
            with suppress(OSError, asyncio.TimeoutError):
                await close_probe(writer)


class PoolSelector:
    def __init__(self, endpoints, strategy):
        self.endpoints = endpoints
        self.strategy = strategy
        self.failures = Counter()
        self.selected = None
        self.authorization_refusals = set()

    @property
    def can_failover(self):
        return len(self.endpoints) > 1

    def failed(self, accepted=False):
        if self.selected is not None:
            self.failures[self.selected] = 1 if accepted else self.failures[self.selected] + 1

    def accepted(self):
        self.failures.pop(self.selected, None)

    def authorization_refused(self):
        if self.selected is None or not self.can_failover:
            return False
        self.authorization_refusals.add(self.selected)
        return len(self.authorization_refusals) < len(self.endpoints)

    def score(self, measurement):
        if self.strategy == "LeastBusy":
            return (measurement.proxy_ms(), measurement.stratum_ms)
        if self.strategy == "LowestStratumLatency":
            return (measurement.stratum_ms,)
        return (measurement.tcp_ms,)

    def diagnostics(self, endpoint, measurement):
        fields = dict(strategy=self.strategy, endpoint=endpoint, metric=METRICS[self.strategy],
                      consecutive_failures=self.failures[endpoint])
        if measurement.tcp_ms is not None:
            fields["tcp_connect_ms"] = round(measurement.tcp_ms, 3)
        if measurement.stratum_ms is not None:
            fields["stratum_subscribe_ms"] = round(measurement.stratum_ms, 3)
        if self.strategy == "LeastBusy":
            fields["application_responsiveness_proxy_ms"] = round(measurement.proxy_ms(), 3)
        return fields

    async def ranked(self, event):
        parallel = asyncio.Semaphore(PROBE_CONCURRENCY)

        async def measure(endpoint):
            async with parallel:
                try:
                    return await asyncio.wait_for(probe_endpoint(endpoint, self.strategy), PROBE_TIMEOUT_S), None
                except (OSError, asyncio.TimeoutError, ValueError, RecursionError) as error:
                    return None, type(error).__name__

        endpoints = [endpoint for endpoint in self.endpoints if endpoint not in self.authorization_refusals]
        results = await asyncio.gather(*(measure(endpoint) for endpoint in endpoints))
        passed = []
        for endpoint, (measurement, failure) in zip(endpoints, results):
            if measurement is None:
                event("pool_probe", strategy=self.strategy, endpoint=endpoint, outcome="failed", reason=failure)
            else:
                event("pool_probe", outcome="passed", **self.diagnostics(endpoint, measurement))
                passed.append((endpoint, measurement))
        # Stable sorting retains the configured endpoint order for equal scores.
        return sorted(passed, key=lambda item: (self.failures[item[0]], *self.score(item[1])))

    async def connect(self, event, dial=open_pool):
        self.selected = None
        if not self.can_failover:
            endpoint, = self.endpoints
            pool = await dial(endpoint)
            return self.record_selection(pool, event, endpoint=endpoint, strategy=self.strategy, metric="pinned")

        for endpoint, measurement in await self.ranked(event):
            try:
                pool = await asyncio.wait_for(dial(endpoint), PROBE_TIMEOUT_S)
            except (OSError, asyncio.TimeoutError) as error:
                self.failures[endpoint] += 1
                event("pool_connect_failed", strategy=self.strategy, endpoint=endpoint, reason=type(error).__name__)
                continue
            return self.record_selection(pool, event, **self.diagnostics(endpoint, measurement))
        event("pool_selection_failed", strategy=self.strategy, metric=METRICS[self.strategy], candidates=len(self.endpoints))
        raise ConnectionError(f"no usable pool endpoint for {self.strategy}")

    def record_selection(self, pool, event, **fields):
        try:
            event("pool_selected", **fields)
        except BaseException:
            pool[1].close()
            raise
        self.selected = fields["endpoint"]
        return pool
