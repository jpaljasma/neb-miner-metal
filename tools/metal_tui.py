#!/usr/bin/env python3
"""Watch a Metal miner JSONL session in a separate terminal."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal, InvalidOperation
import curses
import json
import math
from pathlib import Path
import plistlib
import subprocess
import sys
import threading
import time
import unicodedata

from mac_thermals import (Thermals, gpu_energy_reader, gpu_throttle_reader,
                          gpu_throttle_status, read_thermals)
from metal_pool_endpoints import OTHER_MODE, endpoint_url, mode_request_path, payout_mode
from neb_price import PricePoller, STALE_SECONDS
from solo_odds import chance_of_block, decode_target
from suprnova_stats import PoolLogin, PoolPoller, STRATUM_REGIONS, official_pool

ROOT = Path(__file__).resolve().parents[1]
LOGO = ("            █", "            █", "█▀▀▄ ▄▀▀█▀▀ █▀▀█", "█  █ █▀▀▀▀▀ █  █", "▀  ▀ ▀▀▀▀▀▀ ▀▀▀▀")
SLOTS = ("Kepler", "TESS", "Combined")
COMBINED_SLOT = 2
SCANNER_MODES = {"0": ("selective", "exhaustive"), "1": ("selective", "exhaustive"), "2": ("combined",)}
SOLO_MIN_WALL_S = 120
SOLO_MIN_SLOT_NS = 10_000_000_000


def mh(rate):
    return "—" if rate is None else f"{rate / 1e6:,.2f} MH/s"


def compact_difficulty(value):
    try:
        n = Decimal(str(value))
    except InvalidOperation:
        return "—"
    if not n.is_finite() or n <= 0:
        return "—"
    for suffix in ("", "K", "M", "G", "T", "P", "E"):
        if n < Decimal("999.995"):
            if suffix:
                return f"{n:.2f}{suffix}"
            return format(n, "f")
        n /= 1000
    return f"{Decimal(str(value)):.2E}"


def work_time(ns):
    seconds = ns // 1_000_000_000
    if seconds < 60:
        tenth = ns // 100_000_000 % 10
        return f"{seconds}.{tenth}s" if tenth else f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d {hours:02}h {minutes:02}m {seconds:02}s"
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    return f"{minutes}m {seconds:02}s"


def pool_host(endpoint):
    try:
        return endpoint_url(endpoint).netloc if isinstance(endpoint, str) else None
    except ValueError:
        return None


@dataclass
class ModelStats:
    tickets: int = 0
    work_ns: int = 0
    last_rate: float | None = None
    screen_rate: float | None = None
    eligible_pct: float | None = None
    peak: float | None = None
    height: int | None = None
    difficulty: str = "—"
    engine: str = "—"
    submitted: int = 0
    accepted: int = 0
    rejected: int = 0
    stale: int = 0
    unconfirmed: int = 0
    candidates: int = 0
    ack_ms: float | None = None

    @property
    def average(self):
        return self.tickets * 1e9 / self.work_ns if self.work_ns else None

    @property
    def screening(self):
        if self.screen_rate is None:
            return "—"
        return f"{self.screen_rate / 1e9:.3f} GN/s · {self.eligible_pct:.2f}% eligible"

    def add_work(self, tickets, work_ns, screens=None):
        self.tickets += tickets
        self.work_ns += work_ns
        if work_ns > 0:
            self.last_rate = tickets * 1e9 / work_ns
            self.peak = max(self.peak or 0, self.last_rate)
            self.screen_rate = self.eligible_pct = None
            if screens is not None and screens > 0 and screens >= tickets:
                self.screen_rate = screens * 1e9 / work_ns
                self.eligible_pct = 100 * tickets / screens


class Session:
    def __init__(self):
        self.status = "Waiting"
        self.worker = self.transport = self.difficulty = "—"
        self.pool_server = None
        self.mode = self.mode_token = self.switching = None
        self.slot = None
        self.last = 0
        self.models = [ModelStats() for _ in SLOTS]
        self.previous = {}
        self.ticket_samples = deque(maxlen=3)
        self.sent_at = {}
        self.conn = 0
        self.pool_worker = self.authorized_at = self.last_work = None
        self.pid = self.sky_threads = self.sky_sample = self.sky_activity = None
        self.helper_limit = None
        self.sky_events = False
        self.recent = deque(maxlen=12)
        self.solo_started = self.solo_sample_at = self.block_target = None
        self.solo_combined = False
        self.solo_initial = [(0, 0) for _ in SLOTS]

    def update(self, r):
        name = r["event"]
        dt = datetime.fromisoformat(r["utc"])
        self.last = dt.timestamp()
        conn = r.get("connection", 0)
        if conn != self.conn or name in ("start", "miner_started", "miner_reaped", "paused", "reconnect",
                                         "error", "mining_deadline", "summary"):
            self.ticket_samples.clear()
            self.helper_limit = None
        if conn != self.conn:
            self.authorized_at = self.last_work = None
            self.pool_server = None
            self.mode = self.mode_token = self.switching = None
            self.transport = "—"
            self.slot = None
            self.previous.clear()
            self.sent_at.clear()
            self.difficulty = "—"
            self.conn = conn
            self.pid = self.sky_sample = self.sky_activity = None
            self.sky_events = False
            self.solo_sample_at = self.block_target = None
        slot = r.get("slot")
        model = self.models[slot] if type(slot) is int and 0 <= slot < len(SLOTS) else None
        label = SLOTS[slot] if model else "Unknown model"
        message = None
        if name == "start":
            self.pool_server = None
            self.pool_worker = r.get("worker")
            self.authorized_at = self.last_work = None
            self.worker = self.pool_worker or "unnamed"
            self.sky_threads = r.get("sky_threads", 0)
        elif name == "pool_selected":
            # The adapter emits this only after opening the mining socket.
            self.pool_server = pool_host(r.get("endpoint"))
            self.mode = payout_mode(r.get("endpoint")) if self.pool_server else None
        elif name == "pool_mode_control":
            self.mode_token = r.get("token")
        elif name == "pool_mode_switch":
            self.switching = r["target"]
            message = f"Switching to {self.switching} · {r['awaiting']} pending"
        elif name == "pool_health_check":
            message = f"Pool check · {r['healthy']}/{r['total']} healthy"
            current, best = pool_host(r.get("current")), pool_host(r.get("best"))
            current_ms, best_ms = r.get("current_ms"), r.get("best_ms")
            if best is None or best_ms is None:
                message += " · no candidate"
            elif best == current:
                message += f" · subscribe RTT {best_ms:.0f} ms · current fastest"
            else:
                if current_ms is None:
                    message += f" · subscribe RTT {best_ms:.0f} ms · current missed"
                else:
                    message += f" · subscribe RTT {current_ms:.0f}→{best_ms:.0f} ms"
                streak = r.get("consecutive_better")
                if r.get("cooldown_s"):
                    message += f" · cooldown {r['cooldown_s']}s"
                elif r.get("wins_required"):
                    message += f" · auto {streak}/{r['wins_required']}"
                elif streak:
                    message += f" · {streak} better in a row"
                message += f" · {best}"
        elif name == "pool_health_switch":
            target = pool_host(r.get("target"))
            message = f"Pool switch requested → {target or 'unknown endpoint'}"
        elif name in ("pool_authorization_refused", "pool_selection_failed"):
            self.pool_server = None
        elif name == "miner_started":
            self.pid = r.get("pid")
            self.helper_limit = 6 if r.get("thermal_helpers") else None
            self.sky_sample = self.sky_activity = None
            self.sky_events = False
        elif name == "miner_reaped":
            self.pool_server = None
            self.pid = self.sky_activity = None
            self.slot = None
            self.authorized_at = self.last_work = None
        elif name == "sky_activity":
            self.sky_activity = r
        elif name in ("sky_batch_received", "sky_result"):
            self.sky_events = True
            # A batch or successful post can arrive between five-second activity samples.
            if name == "sky_batch_received":
                self.sky_activity = {"phase": "search", "utc": r["utc"]}
            elif r["outcome"] in ("accepted", "already_settled"):
                self.sky_activity = {"phase": "fetch", "utc": r["utc"]}
            action = "batch received" if name == "sky_batch_received" else "result " + r["outcome"].replace("_", " ")
            message = f"Sky {action} · {r['curves']:,} curves"
            if r.get("outcome") in ("refused", "unconfirmed"):
                name = "sky_result_warning"
        elif name == "sky_sample":
            # Older miners only report cumulative accepted results.
            if not self.sky_events:
                previous = self.sky_sample or {}
                batches = r["batches"] - previous.get("batches", 0)
                if batches > 0:
                    curves = r["curves"] - previous.get("curves", 0)
                    noun = "batch" if batches == 1 else "batches"
                    message = f"Sky {batches} {noun} accepted · {curves:,} curves"
                    name = "sky_result"
            self.sky_sample = r
        elif name == "tcp_connected":
            self.status, self.transport = "Connected", "TCP"
        elif name == "tls_connected":
            self.status, self.transport = "Connected", r.get("tls", "TLS")
        elif name == "authorized":
            self.status, message = "Authorized", "Pool login accepted"
            self.authorized_at, self.last_work = self.last, None
        elif name == "job" and model:
            if self.slot != slot or model.height != r["height"]:
                message = f"{label} job  #{r['height']:,}"
            self.slot, model.height, self.status = slot, r["height"], "Mining"
            self.last_work = self.last
            combined = slot == COMBINED_SLOT
            if self.solo_started is None or self.solo_combined != combined:
                self.solo_started = self.last
                self.solo_sample_at = None
                self.solo_combined = combined
                self.solo_initial = [(m.tickets, m.work_ns) for m in self.models]
            self.block_target = decode_target(r.get("nbits"))
            if not r.get("rolled") or "difficulty" in r:
                model.difficulty = r.get("difficulty", self.difficulty)
        elif name == "difficulty":
            self.difficulty = r["value"]
        elif name in ("slot_sample", "slot_final") and model:
            current = (r.get("evaluated"), r.get("work_ns"))
            prev = self.previous.get(slot, (0, 0, 0))
            valid = all(type(value) is int and prior <= value < 1 << 64 for prior, value in zip(prev[:2], current))
            if slot == COMBINED_SLOT:
                if name != "slot_sample" or not valid:
                    self.ticket_samples.clear()
                else:
                    if (current[0] == prev[0] or current[1] == prev[1]
                            or (self.ticket_samples and self.last <= self.ticket_samples[-1][0])):
                        self.ticket_samples.clear()
                    self.ticket_samples.append((self.last, current[0]))
            if valid:
                # Older logs can lack screened. Never span two intervals to fill a gap.
                screened = r.get("screened")
                if type(screened) is not int or not current[0] <= screened < 1 << 64:
                    screened = None
                screens = screened - prev[2] if screened is not None and prev[2] is not None else None
                model.add_work(current[0] - prev[0], current[1] - prev[1], screens)
                self.previous[slot] = (*current, screened)
                if self.solo_started is not None and (slot == COMBINED_SLOT) == self.solo_combined:
                    self.solo_sample_at = max(self.solo_sample_at or self.solo_started, self.last)
                    if name == "slot_sample" and current[0] > prev[0] and current[1] > prev[1]:
                        self.last_work = self.last
        elif name == "submitted" and model:
            model.submitted += 1
            self.sent_at[r["request"]] = self.last
        elif name == "unconfirmed" and model:
            model.unconfirmed += 1
            self.sent_at.pop(r.get("request"), None)
        elif name in ("accepted", "rejected") and model:
            sent = self.sent_at.pop(r.get("request"), None)
            model.ack_ms = r.get("latency_ms")
            if model.ack_ms is None and sent is not None:
                model.ack_ms = max(0, (self.last - sent) * 1000)
            message = f"{label} share {name}"
            if name == "accepted":
                model.accepted += 1
            else:
                model.rejected += 1
                model.stale += r.get("code") == 21
                message += f" · code {r.get('code')}"
        elif name == "block_candidate":
            if model:
                model.candidates += 1
            message = f"{label} block candidate"
        elif name == "miner_message":
            msg = r.get("message", "")
            if self.helper_limit is not None and msg in {f"Metal CPU helper limit {n}" for n in (0, 2, 4, 6)}:
                self.helper_limit = int(msg[-1])
            if msg.startswith("active scanner slot "):
                fields = msg.split()
                if len(fields) == 5 and fields[4] in SCANNER_MODES.get(fields[3], ()):
                    self.models[int(fields[3])].engine = fields[4]
                    message = f"{SLOTS[int(fields[3])]} · {fields[4]}"
        elif name in ("paused", "reconnect", "error", "mining_deadline", "summary"):
            self.pool_server = None
            self.switching = self.mode_token = None
            self.authorized_at = self.last_work = None
            self.status = str(r.get("outcome", name)).capitalize()
            message = self.status
        if message:
            if name in ("sky_batch_received", "sky_result", "sky_result_warning"):
                sky_rows = [row for row in self.recent if row[1].startswith("sky_")]
                if len(sky_rows) >= 4:
                    self.recent.remove(sky_rows[0])
            elif name in ("pool_health_check", "pool_health_switch"):
                previous = next((row for row in self.recent if row[1] == name), None)
                if previous is not None:
                    self.recent.remove(previous)
            self.recent.append((dt.astimezone().strftime("%H:%M:%S"), name, message))

    def can_switch(self, now):
        return (self.mode_token is not None and self.mode in OTHER_MODE and self.pool_server is not None
                and not self.switching and self.status == "Mining" and 0 <= now - self.last < 20)

    def request_switch(self, log, now):
        if not self.can_switch(now):
            return
        try:
            mode_request_path(log, self.mode_token).touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            pass  # Another viewer already requested this switch.
        except (OSError, ValueError):
            self.recent.append((time.strftime("%H:%M:%S"), "error", "Could not request pool mode switch"))
            return
        self.switching = OTHER_MODE[self.mode]

    def solo_advisory(self, now, width=58):
        if self.status != "Mining" or self.slot is None or not 0 <= now - self.last < 20:
            return "Solo odds · awaiting live job" if width >= 29 else "Solo odds · offline"
        if self.block_target is None:
            return "Solo odds · awaiting block target" if width >= 33 else "Solo odds · no target"
        slots = (COMBINED_SLOT,) if self.solo_combined else (0, 1)
        work = [(self.models[i].tickets - self.solo_initial[i][0],
                 self.models[i].work_ns - self.solo_initial[i][1]) for i in slots]
        if (self.solo_sample_at is None
                or not 0 <= now - self.solo_sample_at < 20
                or self.solo_sample_at - self.solo_started < SOLO_MIN_WALL_S
                or any(tickets <= 0 or ns < SOLO_MIN_SLOT_NS for tickets, ns in work)):
            label = "combined tickets" if self.solo_combined else "Kepler + TESS"
            return f"Solo odds · collecting {label}" if width >= 36 else "Solo odds · collecting"
        seconds = self.solo_sample_at - self.solo_started
        rate = sum(tickets for tickets, _ in work) / seconds
        chance = chance_of_block(self.block_target, rate)
        percent = ">99.9%" if chance > .999 else f"{100 * chance:.3g}%"
        recommendation = "PPLNS advised" if chance < .5 else "solo lottery viable"
        label = f"Solo 24h est. {percent} · {recommendation}"
        detailed = label + " · current target and measured rate"
        if len(detailed) <= width:
            return detailed
        if len(label) <= width:
            return label
        mode = "PPLNS" if chance < .5 else "solo viable"
        return f"24h {percent} · {mode}"

    def pool_login(self, now, opened_at):
        if (self.status == "Mining" and self.pid and isinstance(self.pool_worker, str) and self.pool_worker
                and self.authorized_at is not None and self.last_work is not None
                and self.last_work >= max(self.authorized_at, opened_at) and 0 <= now - self.last_work < 20):
            return PoolLogin(self.pool_worker, self.conn, self.authorized_at)


def read_events(stream, state):
    # The miner may still be writing the last line when the viewer reads it.
    for _ in range(4096):
        pos = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(pos)
            return True
        state.update(json.loads(line))
    return False


def latest_log(directory):
    for path in sorted(directory.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.name == "gpu.jsonl":
            continue
        with path.open("rb") as stream:
            try:
                first = json.loads(stream.readline(8192))
            except ValueError:
                continue
        if isinstance(first, dict) and first.get("event") == "start":
            return path
    return None


def device_usage():
    try:
        data = subprocess.check_output(["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-a"],
                                       stderr=subprocess.DEVNULL, timeout=1)
        stats = plistlib.loads(data)[0]["PerformanceStatistics"]
        return f"{stats['Device Utilization %']}%   {stats['In use system memory']/2**30:.2f} GiB"
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError, plistlib.InvalidFileException):
        return "unavailable"


class MinerCPU:
    """One core is 100%. Include helpers that exited between sensor polls."""

    def __init__(self):
        self.previous = None

    def read(self, pid):
        previous, self.previous = self.previous, None
        if type(pid) is not int or pid <= 0:
            return "—"
        try:
            result = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "time=,comm="],
                                    capture_output=True, text=True, timeout=1, check=True)
            stamp = time.monotonic()
            value, command = result.stdout.strip().split(None, 1)
            if Path(command).name != "neb-miner-metal":
                return "—"
            # macOS ps reports accumulated process CPU time as minutes:seconds.hundredths.
            minutes, seconds = value.split(":")
            total = int(minutes) * 60 + float(seconds)
            if not math.isfinite(total) or total < 0:
                return "—"
        except (OSError, ValueError, OverflowError, subprocess.SubprocessError):
            return "—"
        self.previous = pid, stamp, total
        if previous is None:
            return "—"
        old_pid, before, used = previous
        elapsed = stamp - before
        if pid != old_pid or total < used or not 0 < elapsed <= 10:
            return "—"
        return f"{100 * (total - used) / elapsed:.1f}%"


def gpu_efficiency(tickets, energy, now):
    """Interpolate cumulative joules at two consecutive combined sample timestamps."""
    if len(tickets) < 2 or len(energy) < 2 or not 0 <= now - energy[-1][0] <= 2.5:
        return "—"
    # Keep the last complete interval until the sampler brackets the newest event.
    end = len(tickets) - 1
    if tickets[end][0] > energy[-1][0]:
        end -= 1
    if end < 1:
        return "—"
    start, before = tickets[end - 1]
    finish, after = tickets[end]
    if not (0 < finish - start <= 10 and 0 <= now - finish <= 10 and after > before):
        return "—"
    joules = 0.0
    if energy[0][0] > start or energy[-1][0] < finish:
        return "—"
    for (a, x), (b, y) in zip(energy, energy[1:]):
        if not (0 < b - a <= 2.5 and 0 <= x <= y and math.isfinite(y)):
            return "—"
        overlap = max(0, min(b, finish) - max(a, start))
        if overlap and y == x:
            return "—"
        joules += (y - x) * overlap / (b - a)
    if joules <= 0:
        return "—"
    return f"{(after - before) / 1e6 / joules:.2f} MH/W · {joules / (finish - start):.1f} W"


def efficiency_label(efficiency, throttle, width):
    status = throttle or "Throttle —"
    short = "Throttle none" if status == "No throttle reported" else status.replace("Throttled · ", "Limit ")
    for reading in (efficiency, efficiency.split(" · ")[0]):
        for label in (status, short):
            combined = f"{reading} · {label}"
            if len(combined) <= width:
                return combined
    return short if throttle and throttle != "No throttle reported" else efficiency


class HardwareSampler:
    """One background reader for the viewer. Curses only reads completed samples."""
    def __init__(self):
        self._target = (False, None)
        self.energy = ()
        self._sample = None
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        next_sensors = 0
        miner_cpu = MinerCPU()
        previous = None
        with gpu_energy_reader() as read_energy, gpu_throttle_reader() as read_throttle:
            while not self._stop.is_set():
                started = time.monotonic()
                active, pid = self._target
                if not active or not pid or (self._sample and self._sample[1] != pid):
                    previous = None
                try:
                    joules = read_energy() if active and read_energy else None
                except (OSError, ValueError, AttributeError):
                    joules = None
                stamp = time.time()
                history = self.energy
                if history and (not 0 < stamp - history[-1][0] <= 2.5
                                or (joules is not None and joules < history[-1][1])):
                    history = ()
                self.energy = () if joules is None else (*history[-15:], (stamp, joules))
                if started >= next_sensors:
                    try:
                        current = read_throttle() if active and pid and read_throttle else None
                    except (OSError, ValueError, AttributeError):
                        current = None
                    if self._sample and started - self._sample[0] > 10:
                        previous = None
                    throttle = gpu_throttle_status(previous, current)
                    previous = current
                    gpu = device_usage() if active else "—"
                    cpu = miner_cpu.read(pid if active else None)
                    self._sample = (started, pid, gpu, cpu, replace(read_thermals(), throttle=throttle))
                    next_sensors = started + 5
                interval = 1 if active and read_energy else 5
                self._stop.wait(max(0, interval - (time.monotonic() - started)))

    def read(self, active, pid):
        self._target = (active, pid)
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="dashboard-sensors", daemon=True)
            self._thread.start()
        sample = self._sample
        if sample is None or time.monotonic() - sample[0] > 10:
            return "—", "—", Thermals()
        _, sampled_pid, gpu, cpu, thermals = sample
        if not active or pid != sampled_pid:
            thermals = replace(thermals, throttle=None)
        return gpu if active else "—", cpu if active and pid == sampled_pid else "—", thermals

    def close(self):
        self._stop.set()


def cell_width(text):
    # Terminal.app renders the gamepad and spiral as two cells each.
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in text)


def pool_labels(pool_status):
    if pool_status.scheme is None:
        return ("Awaiting pool report", "Pool report pending", "Pool pending")
    scheme = pool_status.scheme
    if pool_status.historical_age is None:
        return (f"Pool reports {scheme}", f"Pool: {scheme}")
    age = pool_status.historical_age
    return (f"Last pool report {scheme} · share {age}s ago", f"Last pool: {scheme} ({age}s)",
            f"Last pool: {scheme}", f"Last: {scheme}", "Last pool report")


def footer_labels(thermals, gpu, cpu, available, pool_status=None, mode=None, switching=None):
    def value(number, unit):
        return "—" if number is None else f"{number:.0f}{unit}"

    gpu_percent = gpu.partition(" ")[0]
    if not gpu_percent.endswith("%"):
        gpu_percent = "—"
    groups = [f"▦ {value(thermals.cpu_c, '°C')} {cpu}",
              f"🎮 {value(thermals.gpu_c, '°C')} {gpu_percent}",
              f"🌀 {value(thermals.fan_percent, '%')}"]
    hints = ("q  close viewer   ·   miner runs independently", "q close viewer", "q")
    status = ""
    if pool_status is not None:
        status = next((label for label in pool_labels(pool_status) if len(label) <= available), "")
        if status:
            hints = tuple(f"{status}   ·   {h}" for h in hints) + (status,)
    reserved = len(status) + 2 if status else 0
    if mode or switching:
        target = OTHER_MODE.get(mode)
        action = f"Switching to {switching}…" if switching else f"{mode} · s switch to {target}"
        short = f"→ {switching}…" if switching else f"{mode} · s→{target}"
        hints = (f"{action} · q close viewer", f"{action} · q", f"{short} · q", short)
        if status and not switching:
            if pool_status.scheme == mode and pool_status.historical_age is None:
                hints = (f"{status} · s switch to {target} · q close viewer",) + hints
            else:
                hints = (f"{status} · Port {action} · q close viewer",) + hints
        reserved = len(short) + 2
    # Keep complete groups on narrow terminals by reducing the gap first.
    while groups:
        for gap in ("    ", "  ", " "):
            metrics = gap.join(groups)
            cells = cell_width(metrics)
            if cells + reserved <= available:
                hint = next((h for h in hints if len(h) + 2 + cells <= available), "")
                return hint, metrics
        groups.pop()
    return next((h for h in hints if len(h) <= available), ""), ""


def price_label(quote, width, now):
    if quote is None:
        labels = ("NEB/USDT —",)
    else:
        amount = f"{quote.price:.4f}" if quote.price >= 0.001 else f"{quote.price:.4g}"
        pair = f"NEB/USDT {amount}"
        if quote.stale:
            minutes = max(0, int((now - quote.fetched_at.timestamp()) / 60))
            age = f" {minutes}m" if minutes >= STALE_SECONDS // 60 else ""
            labels = (f"{pair} · stale{age}", f"{amount} USDT · stale", "Quote stale")
        elif quote.change is not None:
            labels = (f"{pair}  {quote.change:+.2f}% 24h", pair, f"{amount} USDT")
        else:
            labels = (pair, f"{amount} USDT")
    return next((label for label in labels if len(label) <= width), "")


def server_label(server, width):
    host, _, port = server.rpartition(":")
    region = STRATUM_REGIONS.get(host)
    if region and len(server) + len(region) + 3 <= width:
        return f"{server} ({region})"
    if len(server) <= width:
        return server
    # Preserve the port at the right edge even for long DNS names or IPv6.
    keep = width - len(port) - 2
    if keep < 1:
        return ""
    return f"{host[:keep]}…:{port}"


def draw(screen, s, gpu, colors, now, cpu="—", thermals=Thermals(), pool_status=None, quote=None, energy=()):
    height, width = screen.getmaxyx()
    screen.erase()
    def put(y, x, value, style=0, length=None, *, footer_row=False):
        limit = height if footer_row else height - 1
        if 0 <= y < limit and 0 <= x < width-1:
            text = "".join(c if c.isprintable() else " " for c in str(value))
            screen.addnstr(y, x, text, max(0, min(width-x-1, length if length is not None else width)), style)
    green, dim, alert = colors
    cpu_row = f"CPU   {cpu}"
    if s.helper_limit is not None:
        cpu_row += f" · helper cap {s.helper_limit}"
    def footer():
        mode = s.mode if s.can_switch(now) else None
        hint, metrics = footer_labels(thermals, gpu, cpu, width - 2, pool_status, mode, s.switching)
        if hint:
            put(height - 1, 1, hint, dim, footer_row=True)
        if metrics:
            put(height - 1, width - 1 - cell_width(metrics), metrics, dim, footer_row=True)

    stale = s.status == "Mining" and now - s.last > 20
    status = "No recent data" if stale else s.status
    active_slot = s.slot if status == "Mining" else None
    combined = s.slot == COMBINED_SLOT or (s.slot is None and s.models[COMBINED_SLOT].height is not None)
    slots = (COMBINED_SLOT,) if combined else (0, 1)
    compact = width < 58 or height < 18
    panel_width = min(width - 2, 140)
    efficiency = "—"
    if active_slot == COMBINED_SLOT:
        efficiency = efficiency_label(gpu_efficiency(s.ticket_samples, energy, now), thermals.throttle,
                                      width - 9 if compact else panel_width - 16)
    server = s.pool_server if not stale else None
    sky = None
    sky_style = dim
    if s.sky_threads:
        unit = "thread" if s.sky_threads == 1 else "threads"
        phase = s.sky_activity["phase"].upper() if s.sky_activity and s.pid and not stale else "ON"
        sky = f"SKY SEARCH  {phase} · {s.sky_threads} {unit}"
        sky_style = alert if phase == "BACKOFF" else green
    elif s.sky_threads == 0:
        sky = "SKY SEARCH  OFF"
    if compact:
        status_text = f"NEB · {status}"
        put(0, 0, status_text, alert if stale else green)
        label = price_label(quote, width - len(status_text) - 3, now)
        if label:
            put(0, width - 1 - len(label), label, alert if quote and quote.stale else dim)
        for line, slot in enumerate(slots, start=1):
            model = s.models[slot]
            active = slot == active_slot
            marker = "*" if active else " "
            title = f"{marker}{SLOTS[slot]:6}"
            put(line, 0, title, green if active else dim)
            put(line, len(title), f" {mh(model.last_rate):>12}  {model.accepted} ok  {model.rejected} rej")
        hardware_y = len(slots) + 1
        if combined and height >= 10:
            put(hardware_y, 0, "Screen  " + s.models[COMBINED_SLOT].screening, dim)
            hardware_y += 1
            if height >= 11:
                put(hardware_y, 0, "GPU EFF " + efficiency, dim)
                hardware_y += 1
        if server:
            put(hardware_y, 0, server_label(server, width-1), dim)
            hardware_y += 1
        put(hardware_y, 0, f"GPU   {gpu}", dim)
        put(hardware_y+1, 0, cpu_row, dim)
        if sky:
            put(hardware_y+2, 0, sky, sky_style)
        put(hardware_y+3, 0, s.solo_advisory(now, width - 1), dim)
        footer()
        screen.refresh()
        return
    for y, line in enumerate(LOGO):
        put(y, 1, line, green)
    telemetry_x = max(38, width-32)
    title_space = telemetry_x-23-1
    put(0, telemetry_x, price_label(quote, width - telemetry_x - 1, now), alert if quote and quote.stale else dim)
    put(1, 23, "METAL  /  NEB", curses.A_BOLD, title_space)
    put(2, 23, s.worker, dim, title_space)
    connection = f"● {status}  ·  {s.transport}"
    panel_y = 5
    if server:
        remaining = title_space - cell_width(connection) - 3
        if cell_width(server) <= remaining:
            connection += " · " + server_label(server, remaining)
        else:
            put(panel_y, 2, "Server  " + server_label(server, width-11), dim)
            panel_y += 1
    put(3, 23, connection, alert if stale else green, title_space)
    if s.last:
        stamp = datetime.fromtimestamp(s.last).strftime("%H:%M:%S")
        prefix = "Last event " if title_space >= 32 else ""
        put(4, 23, f"{prefix}{stamp} · {max(0, int(now-s.last))}s ago", dim, title_space)
    def panel(x, w, title, rows, *, active):
        put(panel_y, x, "╭─ "+title+" "+"─"*max(0,w-len(title)-5)+"╮", green if active else dim, w)
        for y, (k,v) in enumerate(rows, panel_y + 1):
            put(y,x,"│",dim)
            put(y,x+2,k,dim,11)
            put(y,x+14,v,curses.A_BOLD,w-16)
            put(y,x+w-1,"│",dim)
        put(panel_y+1+len(rows), x, "╰"+"─"*(w-2)+"╯", dim,w)
    if s.sky_activity and s.sky_activity["phase"] in ("idle", "backoff") and s.pid and status == "Mining":
        elapsed = max(0, now - datetime.fromisoformat(s.sky_activity["utc"]).timestamp())
        remaining = max(0, s.sky_activity["wait_s"] - int(elapsed))
        countdown = f"Retry in {remaining}s" if s.sky_activity["phase"] == "backoff" else f"Next poll {remaining}s"
        detail = countdown
        if s.sky_activity["last_threads"]:
            detail += f" · last {s.sky_activity['last_threads']}T/{s.sky_activity['search_ms']}ms"
        if len(detail) > title_space:
            detail = countdown
        put(0, 23, detail, dim, title_space)
    put(1, telemetry_x, f"GPU   {gpu}", dim)
    put(2, telemetry_x, cpu_row, dim)
    if sky:
        put(3, telemetry_x, sky, sky_style)
    if s.sky_sample is not None:
        sample = s.sky_sample
        unit = "batch" if sample["batches"] == 1 else "batches"
        put(4, telemetry_x, f"{sample['curves']:,} curves · {sample['batches']:,} {unit}", dim)
    left = (panel_width - 1) // 2
    for i in slots:
        model = s.models[i]
        active = i == active_slot
        state = "ACTIVE" if active else "LAST" if model.height is not None else "WAITING"
        decided = model.accepted + model.rejected
        rejected = f"{model.rejected} ({100 * model.rejected / decided:.1f}%)" if decided else "0"
        rows = [
            ("LAST RATE", mh(model.last_rate)),
            ("AVG ACTIVE", mh(model.average)),
            ("PEAK", mh(model.peak)),
            ("TICKETS", f"{model.tickets:,}"),
            ("WORK TIME", work_time(model.work_ns)),
            ("ACCEPTED", model.accepted),
            ("REJECTED", rejected),
            ("STALE", model.stale),
            ("PENDING", model.submitted - decided - model.unconfirmed),
            ("LAST ACK", "—" if model.ack_ms is None else f"{model.ack_ms:.0f} ms"),
            ("DIFFICULTY", compact_difficulty(model.difficulty)),
            ("JOB HEIGHT", f"#{model.height:,}" if model.height is not None else "—"),
            ("LAST ENGINE", model.engine),
            ("CANDIDATES", model.candidates),
            ("UNCONFIRMED", model.unconfirmed),
        ]
        if combined:
            rows.insert(1, ("SCREENING", model.screening))
            rows.insert(2, ("GPU EFF", efficiency))
        rows = rows[:height - panel_y - 4]
        x, w = (0, panel_width) if combined else ((0, left) if i == 0 else (left + 1, panel_width - left - 1))
        panel(x, w,
              f"{SLOTS[i].upper()}  {state}", rows, active=active)
    put(panel_y + 2 + len(rows), 2, s.solo_advisory(now, width - 3), dim)
    activity=panel_y+4+len(rows)
    if height>=activity+3:
        put(activity,2,"RECENT ACTIVITY",green)
        for j,(ts,name,msg) in enumerate(reversed(s.recent)):
            if activity+1+j >= height-1: break
            put(activity+1+j,2,f"{ts}   {msg}",alert if name in ("error","reconnect","rejected","sky_result_warning") else 0)
    footer()
    screen.refresh()


def watch(screen, stream, pool_stats=None):
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    screen.timeout(500)
    colors = (curses.A_BOLD,curses.A_DIM,curses.A_REVERSE)
    if curses.has_colors():
        curses.start_color()
        curses.init_pair(1,120 if curses.COLORS >= 256 else curses.COLOR_GREEN,curses.COLOR_BLACK)
        curses.init_pair(2,curses.COLOR_YELLOW,curses.COLOR_BLACK)
        curses.init_pair(3,250 if curses.COLORS >= 256 else curses.COLOR_WHITE,curses.COLOR_BLACK)
        colors=(curses.color_pair(1)|curses.A_BOLD,curses.color_pair(3),curses.color_pair(2))
    state=Session()
    sampler = HardwareSampler()
    prices = PricePoller()
    opened_at = time.time()
    last_switch_key = float("-inf")
    try:
        while True:
            at_tail = read_events(stream, state)
            now = time.time()
            active = state.status == "Mining" and now - state.last < 20
            gpu, cpu, thermals = sampler.read(active, state.pid)
            login = state.pool_login(now, opened_at) if at_tail else None
            pool_status = pool_stats.read(login, now) if pool_stats else None
            draw(screen, state, gpu, colors, now, cpu, thermals, pool_status, prices.read(),
                 energy=sampler.energy if at_tail and active else ())
            key = screen.getch()
            if key in (ord("q"), ord("Q"), 27):
                return
            if key in (ord("s"), ord("S")) and at_tail:
                # Ignore keyboard repeat even if the next login is already mining.
                pressed = time.monotonic()
                if pressed - last_switch_key > 1:
                    state.request_switch(Path(stream.name), time.time())
                last_switch_key = pressed
    finally:
        prices.close()
        sampler.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log",nargs="?",type=Path,help="default: most recently modified mining log under build/")
    parser.add_argument("--suprnova-stats", metavar="POOL_URL",
                        help="enable official pool reports for this live log's actual Suprnova endpoint")
    parser.add_argument("--address-file", type=Path, default=ROOT / ".neb-payout-address",
                        help="use the same local payout file as the supervisor when querying pool reports")
    args = parser.parse_args()
    path = args.log
    pool_stats = None
    if args.suprnova_stats is not None:
        if path is None or not official_pool(args.suprnova_stats):
            parser.error("--suprnova-stats requires an explicit live log and an official Suprnova Stratum URL")
        pool_stats = PoolPoller(args.address_file)
    if path is None:
        path=latest_log(ROOT/"build")
    if path is None: parser.exit(1,"No session log found. Start the pool adapter with --log FILE.\n")
    if not sys.stdout.isatty(): parser.exit(1,"Open the dashboard in a terminal.\n")
    try:
        with path.open("rb") as stream:
            curses.wrapper(watch, stream, pool_stats)
    except KeyboardInterrupt:
        pass
    except (OSError,ValueError,curses.error) as exc:
        parser.exit(1,f"Dashboard: {exc}\n")
