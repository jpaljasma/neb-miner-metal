"""Read Suprnova's pool-reported reward flags for one exact wallet/worker."""

from __future__ import annotations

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
# Region labels from Suprnova's NEB StartMining server list.
STRATUM_REGIONS = {
    API_HOST: "Germany",
    "stratum-apac.suprnova.cc": "Singapore",
    "stratum-ca.suprnova.cc": "Canada",
    "stratum-us.suprnova.cc": "US-East / Florida",
    "stratum-uk.suprnova.cc": "London",
    "stratum-eu2.suprnova.cc": "Ukraine",
    "stratum-pl.suprnova.cc": "Poland",
    "stratum-ru.suprnova.cc": "Russia",
}
STRATUM_HOSTS = STRATUM_REGIONS.keys()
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

    def recent(self, now):
        return -FUTURE_GRACE <= now - self.last_share < SHARE_MAX_AGE

    def fresh(self, login, now):
        return login.authorized_at <= self.last_share and self.recent(now)


@dataclass(frozen=True)
class PoolStatus:
    scheme: str | None = None
    historical_age: int | None = None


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


def read_payout_address(address_file):
    try:
        if not address_file.is_file():
            return None
        with address_file.open(encoding="ascii") as stream:
            contents = stream.read(129)
        address = contents.strip()
        if len(contents) <= 128 and re.fullmatch(r"neb1[a-z0-9]{58}", address):
            return address
    except (OSError, ValueError):
        pass
    return None


def fetch_pool_json(path, response_limit=RESPONSE_LIMIT):
    try:
        context = ssl.create_default_context()
        ca_file = Path("/etc/ssl/cert.pem")
        if not context.get_ca_certs() and ca_file.is_file():
            context.load_verify_locations(cafile=str(ca_file))
        # Use a direct HTTPS connection so redirects cannot forward the address.
        connection = http.client.HTTPSConnection(API_HOST, timeout=5, context=context)
        try:
            connection.request("GET", path, headers={"Accept": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    return None
                raw = response.read(response_limit + 1)
        finally:
            connection.close()
        if len(raw) <= response_limit:
            return json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        # A transport error may contain the request URL. Keep diagnostics local to the lookup.
        pass
    return None


def fetch_pool_report(address, login):
    payload = fetch_pool_json(f"/api/pools/neb/miners/{address}")
    return parse_pool_report(payload, login, time.time()) if payload is not None else None


class PoolPoller:
    def __init__(self, address_file):
        self.address_file = address_file
        self._address = None
        self._worker = None
        self._history = None
        self._target = None
        self._generation = 0
        self._next_poll = 0
        self._thread = None
        self._verified = None
        self._result = None

    def _check_wallet(self, login, generation, poll):
        address = read_payout_address(self.address_file)
        if self._address is None:
            self._address = address
        # The supervisor reads the payout file per connection. The log omits
        # the address, so this viewer keeps its original wallet binding.
        matches = address is not None and address == self._address
        if not matches:
            self._result = (generation, None)
        self._verified = (generation, matches)
        if poll:
            self._next_poll = time.monotonic() + POLL_SECONDS
            if matches:
                self._result = (generation, fetch_pool_report(address, login))

    def read(self, login, now):
        if login != self._target:
            self._target = login
            self._generation += 1
        if login is None:
            return None
        if login.worker != self._worker:
            self._worker = login.worker
            self._history = None

        idle = self._thread is None or not self._thread.is_alive()
        monotonic = time.monotonic()
        poll = monotonic >= self._next_poll
        verified = self._verified
        checked = verified is not None and verified[0] == self._generation
        if checked and not verified[1]:
            self._history = None
        if idle and (poll or not checked):
            self._verified = None
            self._thread = threading.Thread(target=self._check_wallet, args=(login, self._generation, poll),
                                            name="dashboard-pool-stats", daemon=True)
            self._thread.start()
            return PoolStatus()
        if not checked or not verified[1]:
            return PoolStatus()

        result = self._result
        if result is not None:
            generation, report = result
            if generation == self._generation and report is not None and report.fresh(login, now):
                self._history = report
                return PoolStatus(report.scheme)
        if self._history is not None and self._history.recent(now):
            return PoolStatus(self._history.scheme, max(0, int(now - self._history.last_share)))
        return PoolStatus()
