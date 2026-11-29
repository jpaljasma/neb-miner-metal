"""Read Suprnova's pool-reported reward flags for one exact wallet/worker."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import http.client
import json
from pathlib import Path
import re
import ssl
import threading
import time
from urllib.parse import urlsplit


API_HOST = "neb.suprnova.cc"
STRATUM_HOSTS = {API_HOST, *(f"stratum-{region}.suprnova.cc" for region in ("ca", "us", "uk", "apac", "eu2", "pl", "ru"))}
POLL_SECONDS = 60
SHARE_MAX_AGE = 300
FUTURE_GRACE = 30
RESPONSE_LIMIT = 1024 * 1024


def official_pool(endpoint):
    try:
        url = urlsplit(endpoint)
        return (url.scheme in ("stratum+ssl", "stratum+tcp") and url.hostname in STRATUM_HOSTS
                and 1 <= (url.port or 0) <= 65535 and url.username is None and url.password is None
                and not (url.path or url.query or url.fragment))
    except ValueError:
        return False


@dataclass(frozen=True)
class PoolLogin:
    worker: str
    connection: int
    authorized_at: float


@dataclass(frozen=True)
class PoolReport:
    scheme: str
    last_share: float

    def fresh(self, login, now):
        # The pool's timestamp may only carry whole seconds.
        return int(login.authorized_at) <= self.last_share and -FUTURE_GRACE <= now - self.last_share <= SHARE_MAX_AGE


def parse_pool_report(payload, login, now):
    try:
        worker = payload["performance"]["workers"][login.worker]
        solo, pplns, stamp = worker["solo"], worker["pplns"], worker["lastShare"]
        if type(solo) is not bool or type(pplns) is not bool or not (solo or pplns):
            return None
        dt = datetime.fromisoformat(stamp)
        if dt.utcoffset() != timedelta(0):
            return None
        report = PoolReport("SOLO + PPLNS" if solo and pplns else "SOLO" if solo else "PPLNS", dt.timestamp())
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None
    return report if report.fresh(login, now) else None


def fetch_pool_report(address_file, login):
    try:
        if not address_file.is_file():
            return None
        with address_file.open(encoding="ascii") as stream:
            contents = stream.read(129)
        address = contents.strip()
        if len(contents) > 128 or not re.fullmatch(r"neb1[a-z0-9]{58}", address):
            return None
        context = ssl.create_default_context()
        ca_file = Path("/etc/ssl/cert.pem")
        if not context.get_ca_certs() and ca_file.is_file():
            context.load_verify_locations(cafile=str(ca_file))
        # Use a direct HTTPS connection so redirects cannot forward the address.
        connection = http.client.HTTPSConnection(API_HOST, timeout=5, context=context)
        try:
            connection.request("GET", f"/api/pools/neb/miners/{address}", headers={"Accept": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    return None
                raw = response.read(RESPONSE_LIMIT + 1)
        finally:
            connection.close()
        if len(raw) <= RESPONSE_LIMIT:
            return parse_pool_report(json.loads(raw), login, time.time())
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        # A transport error may contain the request URL. Keep diagnostics local to the lookup.
        pass
    return None


class PoolPoller:
    def __init__(self, address_file):
        self.address_file = address_file
        self._target = None
        self._generation = 0
        self._next_poll = 0
        self._thread = None
        self._result = None

    def _poll(self, login, generation):
        self._result = (generation, fetch_pool_report(self.address_file, login))

    def read(self, login, now):
        if login != self._target:
            self._target = login
            self._generation += 1
        if login is None:
            return None
        monotonic = time.monotonic()
        if monotonic >= self._next_poll and (self._thread is None or not self._thread.is_alive()):
            self._next_poll = monotonic + POLL_SECONDS
            self._thread = threading.Thread(target=self._poll, args=(login, self._generation),
                                            name="dashboard-pool-stats", daemon=True)
            self._thread.start()
        result = self._result
        if result is not None:
            generation, report = result
            if generation == self._generation and report is not None and report.fresh(login, now):
                return report.scheme
        return None
