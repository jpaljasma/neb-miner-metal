"""Select and measure Suprnova Stratum endpoints."""

from __future__ import annotations

import asyncio
from collections import Counter, deque
from contextlib import suppress
from dataclasses import dataclass
import json
import math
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
OTHER_MODE = {"PPLNS": "SOLO", "SOLO": "PPLNS"}
DEFAULT_STRATEGY = "LowestTCPLatency"
STRATUM_STRATEGY = "LowestStratumLatency"
STRATEGIES = (DEFAULT_STRATEGY, STRATUM_STRATEGY, "LeastBusy")
METRICS = {
    DEFAULT_STRATEGY: "tcp_connect_ms",
    STRATUM_STRATEGY: "stratum_subscribe_ms",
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
HEALTH_CHECK_INTERVAL_S = 60
HEALTH_REJECTION_WINDOW_S = 300
HEALTH_SWITCH_COOLDOWN_S = 600
STALE_REPLY_LIMIT = 100
STALE_HISTORY_S = 1800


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


def payout_mode(endpoint):
    """The connected port determines the mode, even before the first pool report."""
    try:
        url = endpoint_url(endpoint)
    except ValueError:
        return None
    if url.hostname.rstrip(".") in STRATUM_HOSTS:
        return SUPRNOVA_PORTS[url.scheme][url.port]


def payout_pools(endpoints):
    """Keep the original PPLNS difficulty ports for the return trip."""
    mode = payout_mode(endpoints[0])
    if not mode or any(payout_mode(endpoint) != mode for endpoint in endpoints):
        return {}
    other = OTHER_MODE[mode]
    scheme = endpoint_url(endpoints[0]).scheme
    port = {"stratum+tcp": {"PPLNS": 7804, "SOLO": 7805},
            "stratum+ssl": {"PPLNS": 7806, "SOLO": 7807}}[scheme][other]
    return {mode: endpoints, other: pool_endpoints([f"{ep.rsplit(':', 1)[0]}:{port}" for ep in endpoints])}


def mode_request_path(log, token):
    # A fresh token per connection keeps old viewers from switching a later login.
    if not isinstance(token, str) or len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("invalid pool switch token")
    return log.with_name(f".neb-switch-{token}")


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
        if strategy != STRATUM_STRATEGY:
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


async def measure_endpoints(endpoints, strategy):
    parallel = asyncio.Semaphore(PROBE_CONCURRENCY)

    async def measure(endpoint):
        async with parallel:
            try:
                return await asyncio.wait_for(probe_endpoint(endpoint, strategy), PROBE_TIMEOUT_S), None
            except Exception as error:
                # A candidate failure must stay isolated. Task cancellation propagates.
                return None, type(error).__name__

    results = await asyncio.gather(*(measure(endpoint) for endpoint in endpoints))
    return zip(endpoints, results)


class PoolSelector:
    def __init__(self, endpoints, strategy, *, preferred_host=None):
        self.endpoints = endpoints
        self.strategy = strategy
        self.preferred_host = preferred_host
        self.failures = Counter()
        self.selected = None
        self.authorization_refusals = set()
        self.health_switch_after = float("-inf")
        self.health_preference = None

    @property
    def can_failover(self):
        return len(self.endpoints) > 1

    def eligible_endpoints(self):
        return tuple(endpoint for endpoint in self.endpoints if endpoint not in self.authorization_refusals)

    def prefer_health_target(self, endpoint, ms):
        now = time.monotonic()
        if (not self.can_failover or endpoint == self.selected or endpoint not in self.eligible_endpoints()
                or now < self.health_switch_after):
            return False
        self.health_preference = endpoint, ms
        self.health_switch_after = now + HEALTH_SWITCH_COOLDOWN_S
        return True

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
        if self.strategy == STRATUM_STRATEGY:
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

    async def ranked(self, event, skip=None):
        endpoints = tuple(endpoint for endpoint in self.eligible_endpoints() if endpoint != skip)
        passed = []
        for endpoint, (measurement, failure) in await measure_endpoints(endpoints, self.strategy):
            if measurement is None:
                event("pool_probe", strategy=self.strategy, endpoint=endpoint, outcome="failed", reason=failure)
            else:
                event("pool_probe", outcome="passed", **self.diagnostics(endpoint, measurement))
                passed.append((endpoint, measurement))
        # Stable sorting retains the configured endpoint order for equal scores.
        return sorted(passed, key=lambda item: (self.failures[item[0]], *self.score(item[1])))

    async def connect(self, event, dial=open_pool):
        self.selected = None
        preferred, self.health_preference = self.health_preference, None
        if not self.can_failover:
            endpoint, = self.endpoints
            pool = await dial(endpoint)
            return self.record_selection(pool, event, endpoint=endpoint, strategy=self.strategy, metric="pinned")

        skip = None
        if self.preferred_host is not None:
            host, self.preferred_host = self.preferred_host, None
            endpoint = next((ep for ep in self.eligible_endpoints() if endpoint_url(ep).hostname == host), None)
            if endpoint is not None:
                pool = await self.try_dial(endpoint, self.strategy, event, dial)
                if pool is not None:
                    return self.record_selection(pool, event, endpoint=endpoint, strategy=self.strategy,
                                                 metric="pinned", reason="payout_switch")
                skip = endpoint
        if preferred is not None:
            endpoint, ms = preferred
            if endpoint in self.eligible_endpoints():
                pool = await self.try_dial(endpoint, STRATUM_STRATEGY, event, dial)
                if pool is not None:
                    return self.record_selection(pool, event, strategy=STRATUM_STRATEGY, endpoint=endpoint,
                                                 metric=METRICS[STRATUM_STRATEGY],
                                                 reason="latency_health" if self.strategy == STRATUM_STRATEGY else "rejection_health",
                                                 stratum_subscribe_ms=round(ms, 3),
                                                 consecutive_failures=self.failures[endpoint])
                skip = endpoint
        for endpoint, measurement in await self.ranked(event, skip=skip):
            pool = await self.try_dial(endpoint, self.strategy, event, dial)
            if pool is not None:
                return self.record_selection(pool, event, **self.diagnostics(endpoint, measurement))
        event("pool_selection_failed", strategy=self.strategy, metric=METRICS[self.strategy], candidates=len(self.endpoints))
        raise ConnectionError(f"no usable pool endpoint for {self.strategy}")

    async def try_dial(self, endpoint, strategy, event, dial):
        try:
            return await asyncio.wait_for(dial(endpoint), PROBE_TIMEOUT_S)
        except (OSError, asyncio.TimeoutError) as error:
            self.failures[endpoint] += 1
            event("pool_connect_failed", strategy=strategy, endpoint=endpoint, reason=type(error).__name__)
            return None

    def record_selection(self, pool, event, **fields):
        try:
            event("pool_selected", **fields)
        except BaseException:
            pool[1].close()
            raise
        self.selected = fields["endpoint"]
        return pool


class PoolHealth:
    """Track subscription latency on a single mining connection."""

    def __init__(self, selector):
        self.selector = selector
        self.last_rejection = None
        self.next_check = None
        self.stale_replies = deque()
        self.replies = deque(maxlen=STALE_REPLY_LIMIT)
        self.challenger = None
        self.consecutive_better = 0

    def recent_rejection(self, now):
        while self.stale_replies and now - self.stale_replies[0][0] >= HEALTH_REJECTION_WINDOW_S:
            self.stale_replies.popleft()
        if self.last_rejection is not None and now - self.last_rejection < HEALTH_REJECTION_WINDOW_S:
            return True
        self.last_rejection = None
        return False

    def note_accepted(self, now):
        self.replies.append((now, None))

    def stale_pressure(self, now):
        # A burst can affect even a busy worker. On a low share rate the
        # same problem may span several five-minute probe windows.
        if len(self.stale_replies) >= 3 and len({job for _, job in self.stale_replies}) >= 2:
            return True
        if self.selector.strategy != STRATUM_STRATEGY or not self.stale_replies:
            return False
        stale_jobs = {job for at, job in self.replies if job is not None and now - at < STALE_HISTORY_S}
        return len(stale_jobs) >= 2

    def note_rejection(self, code, job_id, now):
        # The session calls this for recoverable replies. Difficulty races trigger measurement only.
        if code not in (21, 23):
            return
        self.recent_rejection(now)
        self.last_rejection = now
        stale_job = job_id if code == 21 and type(job_id) in (str, int) else None
        self.replies.append((now, stale_job))
        if stale_job is not None:
            self.stale_replies.append((now, stale_job))

    def due(self, now):
        recent = self.recent_rejection(now)
        if self.next_check is not None and now < self.next_check:
            return False
        endpoints = self.selector.eligible_endpoints()
        if self.selector.selected not in endpoints:
            return False
        if not recent:
            if self.selector.strategy != STRATUM_STRATEGY or len(endpoints) < 2:
                self.update_challenger(None)
                self.next_check = None
                return False
            if self.next_check is None:
                # Connection selection already probed the regions at startup.
                self.next_check = now + HEALTH_CHECK_INTERVAL_S
                return False
        if self.next_check is not None and now >= self.next_check + HEALTH_CHECK_INTERVAL_S:
            self.update_challenger(None)
        self.next_check = now + HEALTH_CHECK_INTERVAL_S
        return True

    def update_challenger(self, endpoint):
        if endpoint is None:
            self.consecutive_better = 0
        elif endpoint == self.challenger:
            self.consecutive_better += 1
        else:
            self.consecutive_better = 1
        self.challenger = endpoint

    async def check(self, event):
        current = self.selector.selected
        endpoints = self.selector.eligible_endpoints()
        if current not in endpoints:
            self.update_challenger(None)
            return None
        metric = METRICS[STRATUM_STRATEGY]
        proactive = self.selector.strategy == STRATUM_STRATEGY and len(endpoints) > 1
        trigger = "periodic_latency" if proactive and self.last_rejection is None else "share_rejection"
        latencies = {}
        for endpoint, (measurement, failure) in await measure_endpoints(endpoints, STRATUM_STRATEGY):
            fields = dict(endpoint=endpoint, metric=metric, trigger=trigger, strategy=STRATUM_STRATEGY)
            ms = None if measurement is None else measurement.stratum_ms
            if ms is None or not math.isfinite(ms) or ms < 0:
                event("pool_health_probe", outcome="failed", reason=failure or "invalid_measurement", **fields)
            else:
                latencies[endpoint] = ms
                event("pool_health_probe", outcome="passed", stratum_subscribe_ms=round(ms, 3), **fields)
        best = min(latencies, key=latencies.get, default=None)
        current_ms, best_ms = latencies.get(current), latencies.get(best)
        now = time.monotonic()
        recent = self.recent_rejection(now)
        margin_ms, fraction = (10, 0.90) if proactive else (20, 0.80)
        if ((proactive or recent) and current == self.selector.selected
                and current_ms is not None and best_ms is not None and best != current
                and current_ms - best_ms >= margin_ms and best_ms <= current_ms * fraction
                and sum(ms == best_ms for ms in latencies.values()) == 1):
            self.update_challenger(best)
        else:
            self.update_challenger(None)
        pressure = self.stale_pressure(now)
        required = 2 if pressure else 3
        cooldown = max(0, self.selector.health_switch_after - now)
        progress = dict(wins_required=required, cooldown_s=math.ceil(cooldown)) if proactive else {}
        event("pool_health_check", current=current, best=best, current_ms=current_ms, best_ms=best_ms,
              healthy=len(latencies), total=len(endpoints), consecutive_better=self.consecutive_better,
              stale_count=len(self.stale_replies), metric=metric, trigger=trigger, **progress)
        if (proactive or pressure) and self.consecutive_better >= required and not cooldown:
            return best, best_ms
        return None
