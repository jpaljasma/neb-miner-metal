"""Read Suprnova's public SafeTrade NEB price without blocking the dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import math
import threading
import time

from suprnova_stats import fetch_pool_json


PRICE_PATH = "/api/pools/neb/price"
PRICE_RESPONSE_LIMIT = 4096
POLL_SECONDS = 60
STALE_SECONDS = 600
SOURCE = "SafeTrade"
MARKET = "NEB/USDT"


@dataclass(frozen=True)
class PriceQuote:
    price: float
    change: float | None
    fetched_at: datetime
    stale: bool
    source: str = SOURCE
    market: str = MARKET
    _expires_at: float = field(default=math.inf, repr=False, compare=False)

    def current(self, monotonic):
        return replace(self, stale=True) if not self.stale and monotonic >= self._expires_at else self


def finite_number(value):
    if type(value) not in (int, float):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def parse_quote(payload, *, now=None, monotonic=None):
    if not isinstance(payload, dict) or payload.get("source") != SOURCE or payload.get("market") != MARKET:
        return None
    price = finite_number(payload.get("usd"))
    stamp = payload.get("fetchedAt")
    if price is None or price <= 0 or not isinstance(stamp, str):
        return None
    try:
        if stamp.endswith("Z"):
            stamp = stamp[:-1] + "+00:00"
        fetched_at = datetime.fromisoformat(stamp)
        if fetched_at.utcoffset() is None:
            return None
        fetched_at = fetched_at.astimezone(timezone.utc)
        fetched_epoch = fetched_at.timestamp()
    except (ValueError, OverflowError, OSError):
        return None
    now = time.time() if now is None else now
    if fetched_epoch > now + 30:
        return None
    monotonic = time.monotonic() if monotonic is None else monotonic
    # Use the larger of the API's cache age and the local wall-clock estimate.
    # Once cached, the quote ages using the monotonic clock.
    age = max(0, finite_number(payload.get("ageSeconds")) or 0, now - fetched_epoch)
    stale = payload.get("stale") is True or age >= STALE_SECONDS
    return PriceQuote(price, finite_number(payload.get("change24hPct")), fetched_at, stale,
                      _expires_at=monotonic + max(0, STALE_SECONDS - age))


def fetch_quote():
    return parse_quote(fetch_pool_json(PRICE_PATH, response_limit=PRICE_RESPONSE_LIMIT))


class PricePoller:
    def __init__(self):
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._quote = None

    def read(self):
        """Return the cached quote, and start polling on the first read."""
        with self._lock:
            if self._stop.is_set():
                return None
            if self._thread is None:
                self._thread = threading.Thread(target=self._poll, daemon=True, name="dashboard-neb-price")
                self._thread.start()
            quote = self._quote
        return quote.current(time.monotonic()) if quote is not None else None

    def _poll(self):
        while not self._stop.is_set():
            quote = fetch_quote()
            if quote is not None:
                with self._lock:
                    if self._quote is None or quote.fetched_at >= self._quote.fetched_at:
                        self._quote = quote
            if self._stop.wait(POLL_SECONDS):
                return

    def close(self):
        """Wake the worker and stop future polls without waiting for HTTPS."""
        self._stop.set()
