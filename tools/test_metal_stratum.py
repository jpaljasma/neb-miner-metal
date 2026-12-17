#!/usr/bin/env python3
"""Mine a verified Stratum share or run a timed, reconnecting Metal session."""
import argparse
import asyncio
import base64
import contextlib
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, DecimalException
import json
import math
import os
from pathlib import Path
import re
import secrets
import ssl
import struct
import sys
from tempfile import TemporaryDirectory
import time

from metal_pool_endpoints import (DEFAULT_STRATEGY, OTHER_MODE, STRATEGIES, SUBSCRIBE_PARAMS, PoolSelector, PoolHealth,
                                  endpoint_url, mode_request_path, open_pool, payout_mode, payout_pools,
                                  pool_endpoints, subscription, write_request as request)

ROOT = Path(__file__).resolve().parents[1]
U256_MAX = (1 << 256) - 1
ACK_TIMEOUT_S = 30
WRITE_TIMEOUT_S = 10
MAX_PENDING = 16
JOB_TIMEOUT_S = 95
MAINNET_COMBINED_FROM = 30420
COMBINED_SLOT = 2
# neb-pool/1 sends a hash once per subscription. Reconnect before exceeding
# 4096 distinct KEP1 models (about 51 MiB of packed weights).
MAX_OFFICIAL_MODELS = 4096


class Reconnect(ConnectionError):
    """Transport or stale-work condition requiring a fresh subscription."""


class LocalReconnect(Reconnect):
    """A worker-side interruption or an intentionally exercised reconnect."""


class RenewSubscription(LocalReconnect):
    """Renew an official pool session before it exceeds the local model-cache limit."""


class AuthorizationRefused(RuntimeError):
    """The selected endpoint refused the payout login."""


class Pause(Exception):
    """Operator requested exclusive GPU access for a benchmark."""


@dataclass(frozen=True)
class ModeSwitch:
    target: str
    path: Path


class Monitor:
    def __init__(self, args):
        self.duration = args.duration
        self.started = None
        self.connection = 0
        self.reconnect_test = args.test_reconnect
        self.pause_file = args.pause_file
        self.paused_s = 0
        self.counts = Counter()
        self.slots = Counter()
        self.attempts = {}
        self.pool_selector = PoolSelector(pool_endpoints(getattr(args, "pool", None), getattr(args, "pool_template", None)),
                                          getattr(args, "pool_strategy", DEFAULT_STRATEGY))
        self.trace_tess_shares = getattr(args, "trace_tess_shares", False) and args.log is not None
        self.log = args.log.open("x", buffering=1) if args.log else None
        self.payout_pools = payout_pools(self.pool_selector.endpoints) if self.log and self.duration else {}

    def mode_control(self):
        if not self.payout_pools:
            return None
        current = payout_mode(self.pool_selector.selected)
        target = OTHER_MODE[current]
        token = secrets.token_hex(16)
        self.event("pool_mode_control", token=token)
        return ModeSwitch(target, mode_request_path(Path(self.log.name), token))

    def event(self, event, **fields):
        self.counts[event] += 1
        record = dict(utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                      connection=self.connection, event=event, **fields)
        if self.log:
            self.log.write(json.dumps(record, allow_nan=False) + "\n")
        if event in {"authorized", "reconnect", "error", "summary", "first_job",
                     "pool_selected", "pool_selection_failed", "pool_health_check", "pool_health_switch",
                     "rejected", "unconfirmed",
                     "unknown_method", "unexpected_response"}:
            print(json.dumps(record), flush=True)

    def remaining(self):
        if self.duration is not None and self.started is not None:
            return max(0, self.duration - (time.monotonic() - self.started - self.paused_s))
        return float("inf")

    def summary(self, outcome):
        elapsed = 0 if self.started is None else time.monotonic() - self.started - self.paused_s
        total = sum(self.attempts.values())
        self.event("summary", outcome=outcome, elapsed_s=round(elapsed, 2), attempts=total,
                   attempts_per_s=round(total / elapsed) if elapsed else 0,
                   counts=dict(self.counts), accepted_by_slot=dict(self.slots), benchmark_pause_s=round(self.paused_s, 2))


async def miner_log(proc, monitor):
    while line := await proc.stderr.readline():
        msg = line.decode(errors="replace").strip()
        if msg.startswith("tess share timing "):
            timing = re.fullmatch(r"tess share timing ([0-9]+) ([0-9]+) ([0-9]+) ([0-9]+) ([0-9]+)", msg)
            if timing and getattr(monitor, "trace_tess_shares", False):
                sequence, nonce, ready, verify_begin, verified = map(int, timing.groups())
                monitor.event("tess_share_timing", sequence=sequence, nonce=nonce,
                              ready_epoch_us=ready, verify_begin_us=verify_begin, verified_us=verified)
            continue
        sample = re.fullmatch(r"(\d+) attempts/s, shares (\d+), accepted blocks (\d+), mismatches (\d+), fallbacks (\d+), attempts (\d+)", msg)
        final = re.fullmatch(r"final attempts (\d+), mismatches (\d+), fallbacks (\d+)", msg)
        slot = re.fullmatch(r"slot (sample|final) (\d+) evaluated (\d+) screened (\d+) work_ns (\d+)", msg)
        sky = re.fullmatch(r"sky search: (\d+) light curves in (\d+) batches, (\d+) refused, (\d+) failed requests", msg)
        received = re.fullmatch(r"sky batch received (\d+) curves", msg)
        if received:
            monitor.event("sky_batch_received", curves=int(received[1]))
            continue
        result = re.fullmatch(r"sky result (accepted|already_settled|refused|unconfirmed) (\d+) curves", msg)
        if result:
            monitor.event("sky_result", outcome=result[1], curves=int(result[2]))
            continue
        activity = re.fullmatch(r"sky activity (fetch|search|post|idle|backoff) wait_s (\d+) last_threads (\d+) search_ms (\d+)", msg)
        if activity:
            phase, *values = activity.groups()
            wait, workers, elapsed = map(int, values)
            monitor.event("sky_activity", phase=phase, wait_s=wait, last_threads=workers, search_ms=elapsed)
            continue
        submission = re.fullmatch(r"submission (sample|final) attempted (\d+) written (\d+) backpressure (\d+) write_errors (\d+)", msg)
        if submission:
            kind, *values = submission.groups()
            attempted, written, pressure, errors = map(int, values)
            monitor.event("submission_" + kind, attempted=attempted, written=written,
                          backpressure=pressure, write_errors=errors)
            continue
        if sky:
            curves, batches, refused, errors = map(int, sky.groups())
            monitor.event("sky_sample", curves=curves, batches=batches, refused=refused, errors=errors)
            continue
        if slot:
            kind, i, evaluated, screened, ns = slot.groups()
            monitor.event("slot_"+kind, slot=int(i), evaluated=int(evaluated),screened=int(screened),work_ns=int(ns))
            continue
        if sample:
            rate, shares, blocks, mismatches, fallbacks, attempts = map(int, sample.groups())
            monitor.attempts[monitor.connection] = attempts
            monitor.event("sample", rate=rate, local_shares=shares, local_block_acks=blocks,
                          mismatches=mismatches, fallbacks=fallbacks, attempts=attempts)
        elif final:
            attempts, mismatches, fallbacks = map(int, final.groups())
            monitor.attempts[monitor.connection] = attempts
            monitor.event("miner_final", attempts=attempts, mismatches=mismatches, fallbacks=fallbacks)
        else:
            monitor.event("miner_message", message=re.sub(r"neb1[a-zA-Z0-9.\-_]+", "[redacted]", msg)[:300])
            if msg.startswith("ignored early TESS model:"):
                monitor.event("tess_hint_ignored")
                continue
            if "switching to the fallback scanner" in msg:
                raise RuntimeError("miner switched to CPU fallback")
            if "mismatch" in msg.lower():
                raise RuntimeError("native scanner reported a verification mismatch")
            continue
        if mismatches or fallbacks:
            raise RuntimeError("Metal verification fault")


def compact(n):
    if n < 253:
        return bytes([n])
    return b"\xfd" + struct.pack("<H", n) if n <= 65535 else b"\xfe" + struct.pack("<I", n)


def frame(kind, payload):
    return struct.pack("<IB", len(payload) + 1, kind) + payload


def hash_bytes(text):
    if not isinstance(text, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", text):
        raise ValueError("invalid hash length")
    return bytes.fromhex(text)


def u32(value):
    if type(value) is not int or not 0 <= value < 1 << 32:
        raise ValueError("invalid u32 field")
    return value


def model_ref(slot, digest):
    if type(slot) is not int or slot not in (0, 1):
        raise ValueError("unknown mainnet slot")
    return slot, hash_bytes(digest)


def target_from_bits(bits):
    shift, mantissa = bits >> 24, bits & 0xffffff
    if shift > 232 or mantissa < 0x800000:
        raise ValueError("invalid compact target")
    return mantissa << shift


@dataclass(frozen=True)
class PoolJob:
    job_id: str
    parent: bytes
    prefix: bytes
    suffix: bytes
    branch: tuple[bytes, ...]
    version: int
    bits: int
    timestamp: int
    window: int
    clean: bool
    height: int
    models: tuple[tuple[int, bytes], ...]
    count: int
    shares_root: bytes
    expiry: int
    target: int
    pool_target: int
    difficulty: Decimal
    submit_time: int | str

    @property
    def combined(self):
        return len(self.models) > 1

    @property
    def slot(self):
        return COMBINED_SLOT if self.combined else self.models[0][0]

    def encode(self, serial, extranonce_prefix, remaining):
        prefix = self.prefix + extranonce_prefix
        payload = b"".join((
            struct.pack("<QBI", serial, self.clean, self.version), self.parent,
            struct.pack("<III", self.timestamp, self.window, self.bits),
            self.target.to_bytes(32, "little"), self.pool_target.to_bytes(32, "little"),
            compact(len(prefix)), prefix, compact(len(self.suffix)), self.suffix, bytes([remaining]),
            compact(len(self.branch)), b"".join(self.branch),
            struct.pack("<I", self.count), self.shares_root, struct.pack("<II", self.height, self.expiry),
        ))
        return frame(2, payload)


def positional_job(params, difficulty, allow_pre_activation):
    if not isinstance(params, (list, tuple)) or len(params) != 15 or difficulty is None:
        raise ValueError("incomplete positional NEB job")
    job_id, parent, prefix, suffix, branch, version, bits, timestamp, clean, height, weights, slots, count, root, end = params
    if u32(height) >= MAINNET_COMBINED_FROM:
        # Since activation the same two positions hold the whole combined set: a list of weights
        # hashes and the dataset slots they belong to. The ticket takes one ChaCha8 stream per
        # slot in this order, so the pair must arrive with slot 0 first.
        if not isinstance(weights, list) or slots != [0, 1]:
            raise Reconnect("positional Suprnova job lacks the required combined model set")
        models = tuple(map(model_ref, slots, weights))
    elif allow_pre_activation:
        # Offline replays of captured work still feed single-model templates from below
        # activation; a live pool cannot send one to a chain past the hard fork.
        models = (model_ref(slots, weights),)
    else:
        raise Reconnect("positional Suprnova job predates combined activation")
    bits, start, end = (u32(int(x, 16)) for x in (bits, timestamp, end))
    target = (bits & 0xffffff) << (bits >> 24)
    scaled = round(difficulty * 1_000_000)
    if scaled < 1_000_000 or len(branch) > 4096:
        raise ValueError("invalid difficulty or branch length")
    return PoolJob(job_id, hash_bytes(parent), bytes.fromhex(prefix), bytes.fromhex(suffix),
                   tuple(map(hash_bytes, branch)), u32(int(version, 16)), bits, start, u32(end - start), bool(clean),
                   height, models, u32(int(count, 16)), hash_bytes(root), end,
                   target, U256_MAX * 1_000_000 // scaled, difficulty, timestamp)


def legacy_job(params, difficulty):
    """Parse a live positional Suprnova job: the combined model set, at or above activation."""
    return positional_job(params, difficulty, allow_pre_activation=False)


def object_job(params, pool_target):
    if (not isinstance(params, list) or len(params) != 1 or not isinstance(params[0], dict)
            or pool_target is None):
        raise ValueError("incomplete neb-pool/1 job")
    job = params[0]
    height = u32(job["height"])
    if height < MAINNET_COMBINED_FROM:
        raise Reconnect("neb-pool/1 job predates combined activation")
    if ("slot" in job or "weights_hash" in job or job.get("slots") != [0, 1]
            or not isinstance(job.get("weights_hashes"), list) or len(job["weights_hashes"]) != 2):
        raise ValueError("invalid combined model set")
    models = tuple(map(model_ref, job["slots"], job["weights_hashes"]))
    bits = u32(job["bits"])
    target = target_from_bits(bits)
    chain_target = int.from_bytes(hash_bytes(job["share_target"]), "little")
    if (int.from_bytes(hash_bytes(job["target"]), "little") != target
            or chain_target != min(U256_MAX, target * 32) or pool_target < chain_target):
        raise ValueError("inconsistent job targets")
    start, window, expiry = map(u32, (job["time_start"], job["time_window"], job["expiry"]))
    u32(start + window)
    branch = job["branch"]
    count = u32(job["tx_count"])
    if (not isinstance(job["job_id"], str) or not job["job_id"] or type(job["clean"]) is not bool
            or expiry <= time.time() or not isinstance(branch, list) or len(branch) > 4096 or count == 0):
        raise ValueError("invalid neb-pool/1 job fields")
    return PoolJob(job["job_id"], hash_bytes(job["parent"]), bytes.fromhex(job["coinbase_prefix"]),
                   bytes.fromhex(job["coinbase_suffix"]), tuple(map(hash_bytes, branch)),
                   u32(job["version"]), bits, start, window, job["clean"], height, models, count,
                   hash_bytes(job["shares_root"]), expiry, target, pool_target, Decimal(U256_MAX) / pool_target, start)


def job_frame(serial, job, extranonce1, size, difficulty):
    """Encode a positional Suprnova job for existing offline replays.

    Captured work from below activation names a single model, so the replay
    encoder keeps that template even though the live parsers refuse it.
    """
    return positional_job(job, difficulty, allow_pre_activation=True).encode(serial, extranonce1, size)


async def flush(writer, peer):
    try:
        await asyncio.wait_for(writer.drain(), WRITE_TIMEOUT_S)
    except asyncio.TimeoutError as error:
        reconnect_error = Reconnect if peer == "pool" else LocalReconnect
        raise reconnect_error(f"{peer} write timeout") from error
    except OSError as error:
        if peer == "pool":
            raise
        raise LocalReconnect("local miner write failed") from error


async def read_miner(reader):
    try:
        size, = struct.unpack("<I", await reader.readexactly(4))
        if not 1 <= size <= 4096:
            raise ValueError("invalid miner message size")
        message = await reader.readexactly(size)
    except (OSError, asyncio.IncompleteReadError, ValueError) as error:
        raise LocalReconnect("local miner read failed") from error
    return message[0], message[1:]


async def session(pool, worker, login, monitor, hint_sink=None, *, share_timing=False, health=None, mode_control=None):
    reader, writer = pool
    miner_in, miner_out = worker
    try:
        kind, hello = await asyncio.wait_for(read_miner(miner_in), timeout=10)
    except asyncio.TimeoutError as error:
        raise LocalReconnect("local miner greeting timed out") from error
    name = b"neb-miner-metal"
    if kind != 1 or hello != struct.pack("<HB", 1, len(name)) + name:
        raise RuntimeError("expected neb-miner-metal work-service greeting")
    request(writer, 1, "mining.subscribe", SUBSCRIBE_PARAMS)
    pool_flush = asyncio.create_task(flush(writer, "pool"))
    miner_flush = None
    roll_id = None
    authorized = False
    en1 = en2_size = official = difficulty = pool_target = None
    positional_models, official_models = {0: {}, 1: {}}, {}
    jobs, pending = {}, {}
    confirmed_models = {}
    nonce_prefix = secrets.randbits(56)
    serial, next_id = 0, 3
    last_model = None
    buffered_job = None
    buffered_received_utc = None
    pool_read = asyncio.create_task(reader.readline())
    miner_read = asyncio.create_task(read_miner(miner_in))
    job_deadline = time.monotonic() + 20
    draining = False
    latest_job = None
    last_notify = None
    hint_timer = None
    hint_key = None
    health_task = None
    switch_target = None
    next_mode_check = 0

    def model_cache(slot):
        # neb-pool/1 deduplicates announcements by hash. Both pinned mainnet slots use KEP1.
        return official_models if official else positional_models[slot]

    def offer_hint(digest, packed):
        nonlocal hint_key
        if (draining or not authorized or latest_job is None or latest_job.slot != 0 or
                (last_notify is not None and last_notify.combined) or
                digest in (hint_key, confirmed_models.get(1)) or
                hint_sink is None or hint_sink.is_closing() or
                hint_sink.transport.get_write_buffer_size() > 0):
            return
        try:
            hint_sink.write(digest + packed)
        except (BrokenPipeError, ConnectionResetError):
            return
        hint_key = digest
        monitor.event("tess_hint")

    def dispatch(job, rolled=False, received_utc=None):
        nonlocal serial, last_model, job_deadline, hint_key, miner_flush
        if official and job.expiry <= time.time():
            raise Reconnect("neb-pool/1 job expired")
        model_frames = [frame(7, bytes([slot]) + digest + model_cache(slot)[digest]) for slot, digest in job.models]
        confirmed_models.update(job.models)
        if job.slot != 0:
            hint_key = None
            if hint_timer is not None:
                hint_timer.cancel()
        if len(jobs) >= 16:
            del jobs[next(iter(jobs))]
            monitor.event("evicted_job")
        serial += 1
        # Reserve unique bytes in extranonce2 and let the worker fill the rest with zeros.
        tag_bytes = min(7, en2_size - 1)
        space = 1 << (8 * tag_bytes)
        if serial > space:
            raise Reconnect("session exhausted its extranonce space")
        tag = ((nonce_prefix + serial) % space).to_bytes(tag_bytes, "big")
        remaining = en2_size - tag_bytes
        jobs[serial] = (job, (tag + bytes(remaining)).hex())
        work = replace(job, clean=False) if official and rolled else job
        encoded = work.encode(serial, en1 + tag, remaining)
        if job.combined:
            miner_out.write(b"".join(model_frames) + encoded)
        else:
            if last_model != job.models:
                miner_out.write(model_frames[0])
            miner_out.write(encoded)
        last_model = job.models
        miner_flush = asyncio.create_task(flush(miner_out, "local miner"))
        if monitor.started is None:
            monitor.started = time.monotonic()
            monitor.event("first_job")
        job_deadline = time.monotonic() + JOB_TIMEOUT_S
        if official:
            job_deadline = min(job_deadline, time.monotonic() + (job.expiry - time.time()))
        monitor.event("job", slot=job.slot, height=job.height, nbits=f"{job.bits:08x}", clean=job.clean and not rolled,
                      sequence=serial, rolled=rolled, difficulty=str(job.difficulty), notify_read_utc=received_utc)

    try:
        while True:
            now = time.monotonic()
            if pool_flush is not None and pool_flush.done():
                pool_flush.result()
                pool_flush = None
            if miner_flush is not None and miner_flush.done():
                miner_flush.result()
                miner_flush = None
            if monitor.pause_file and monitor.pause_file.exists() and not pending and not draining:
                raise Pause()
            if monitor.remaining() == 0 and not draining:
                draining = True
                if miner_flush is not None:
                    miner_flush.cancel()
                    await asyncio.gather(miner_flush, return_exceptions=True)
                    miner_flush = None
                miner_out.close()
                monitor.event("mining_deadline", awaiting=len(pending))
                job_deadline = now + 4
            if draining and (not pending or now >= job_deadline):
                return
            if health_task is not None and health_task.done():
                target = health_task.result()
                if switch_target is None:
                    switch_target = target
                health_task = None
            if mode_control and authorized and not draining and now >= next_mode_check:
                next_mode_check = now + 0.25
                if mode_control.path.is_file():
                    switch_target = mode_control
                    mode_control = None
                    monitor.event("pool_mode_switch", target=switch_target.target, awaiting=len(pending))
            if not draining and switch_target is not None and not pending and pool_flush is None:
                if isinstance(switch_target, ModeSwitch):
                    return switch_target
                endpoint, latency = switch_target
                monitor.event("pool_health_switch", current=health.selector.selected, target=endpoint,
                              stratum_subscribe_ms=round(latency, 3))
                return switch_target
            if (health is not None and health_task is None and switch_target is None and not draining
                    and health.due(now)):
                health_task = asyncio.create_task(health.check(monitor.event))
            if switch_target is None and now >= job_deadline:
                raise Reconnect("no fresh job within watchdog interval")
            ack_left = min((sent + ACK_TIMEOUT_S - now for _, sent in pending.values()), default=float("inf"))
            if ack_left <= 0:
                raise Reconnect("pool share acknowledgement timeout")
            if authorized and not draining and switch_target is None and miner_flush is None:
                if buffered_job is not None:
                    latest_job = buffered_job
                    buffered_job = None
                    roll_id = None
                    dispatch(latest_job, received_utc=buffered_received_utc)
                elif roll_id is not None:
                    if latest_job and roll_id == serial and roll_id in jobs:
                        deadline = job_deadline
                        dispatch(latest_job, rolled=True)
                        job_deadline = deadline
                        monitor.event("extranonce_roll")
                    roll_id = None
            reads = [pool_read]
            if health_task is not None:
                reads.append(health_task)
            if pool_flush is not None:
                reads.append(pool_flush)
            elif len(pending) < MAX_PENDING and not draining and switch_target is None:
                reads.append(miner_read)
            if miner_flush is not None:
                reads.append(miner_flush)
            job_left = job_deadline - now if switch_target is None or draining else float("inf")
            timeout = min(job_left, ack_left, 1, float("inf") if draining else monitor.remaining())
            ready, _ = await asyncio.wait(reads, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if pool_read in ready:
                line = pool_read.result()
                if not line:
                    raise ConnectionError("pool disconnected")
                msg = json.loads(line, parse_float=Decimal)
                if not isinstance(msg, dict):
                    raise ValueError("pool message must be a JSON object")
                pool_read = asyncio.create_task(reader.readline())
                method, params, number = msg.get("method"), msg.get("params"), msg.get("id")
                if number == 1 and not method:
                    if msg.get("error"):
                        raise Reconnect("pool refused subscription")
                    if official is not None:
                        raise ValueError("duplicate subscription response")
                    en1, en2_size, official = subscription(msg)
                    request(writer, 2, "mining.authorize", [login, "x"])
                    if pool_flush is None:
                        pool_flush = asyncio.create_task(flush(writer, "pool"))
                elif number == 2 and not method:
                    if msg.get("result") is not True or msg.get("error"):
                        raise AuthorizationRefused("pool refused payout address")
                    authorized = True
                    monitor.event("authorized")
                elif number in pending and not method:
                    job, sent = pending.pop(number)
                    slot, share_diff = job.slot, job.difficulty
                    latency_ms = round((time.monotonic() - sent) * 1000, 2)
                    if msg.get("result") is True and not msg.get("error"):
                        monitor.slots[slot] += 1
                        if health is not None:
                            health.note_accepted(time.monotonic())
                        monitor.event("accepted", slot=slot, request=number, difficulty=str(share_diff),
                                      latency_ms=latency_ms)
                        if not monitor.duration:
                            return
                        if monitor.reconnect_test and not pending and time.monotonic()-monitor.started >= 60:
                            monitor.reconnect_test = False
                            raise LocalReconnect("controlled disconnect after accepted share")
                    else:
                        error = msg.get("error")
                        code = error[0] if isinstance(error, list) and error and type(error[0]) is int else None
                        active_job = buffered_job or latest_job
                        current_diff = active_job.difficulty if active_job is not None else share_diff
                        monitor.event("rejected", slot=slot, request=number, code=code, latency_ms=latency_ms,
                                      difficulty=str(share_diff), current_job_difficulty=str(current_diff))
                        if code == 21:
                            for local_id in [i for i, (j, _) in jobs.items() if j.job_id == job.job_id]:
                                del jobs[local_id]
                        elif code == 23 and active_job is not None and active_job.pool_target < job.pool_target:
                            # A harder job arrived before the reply. Retire that old target,
                            # preserve the replacement job and continue receiving pending replies.
                            for local_id in [i for i, (j, _) in jobs.items()
                                             if j.job_id == job.job_id and j.pool_target == job.pool_target]:
                                del jobs[local_id]
                        else:
                            raise RuntimeError(f"pool rejected share (code {code})")
                        if health is not None and not draining and switch_target is None:
                            health.note_rejection(code, job.job_id, time.monotonic())
                elif method == "mining.set_difficulty":
                    if official:
                        raise ValueError("unexpected positional protocol difficulty")
                    difficulty = Decimal(params[0])
                    if not difficulty.is_finite() or not 1 <= difficulty <= U256_MAX:
                        raise ValueError("invalid pool difficulty")
                    monitor.event("difficulty", value=str(difficulty))
                elif method == "mining.set_target":
                    if not official or not isinstance(params, list) or len(params) != 1:
                        raise ValueError("unexpected neb-pool/1 target")
                    pool_target = int.from_bytes(hash_bytes(params[0]), "little")
                    if pool_target == 0:
                        raise ValueError("zero pool target")
                    monitor.event("difficulty", value=str(Decimal(U256_MAX) / pool_target))
                elif method == "mining.set_model":
                    if official:
                        slot, digest, encoded = params
                        packed = bytes.fromhex(encoded)
                    else:
                        digest, slot, encoded = params
                        packed = base64.b64decode(encoded, validate=True)
                    slot, digest = model_ref(slot, digest)
                    if len(packed) != 13000:
                        raise ValueError("unexpected mainnet model")
                    # decode_model in the miner verifies this hash before accepting the model frame.
                    entries = model_cache(slot)
                    if digest in entries:
                        if entries[digest] != packed:
                            raise ValueError("conflicting model for the same hash")
                    elif official and len(entries) >= MAX_OFFICIAL_MODELS:
                        raise RenewSubscription("neb-pool/1 model cache reached capacity. Renewing subscription.")
                    elif not official and len(entries) >= 4:
                        waiting = dict(buffered_job.models) if buffered_job is not None else {}
                        pinned = {confirmed_models.get(slot), waiting.get(slot)}
                        del entries[next(k for k in entries if k not in pinned)]
                    entries[digest] = packed
                    monitor.event("model", slot=slot)
                    if (slot == 1 and hint_sink is not None and confirmed_models.get(1) != digest
                            and (last_notify is None or not last_notify.combined)):
                        if hint_timer is not None:
                            hint_timer.cancel()
                        # An ordinary Model+Job usually arrives together. Only
                        # prepare when the prior Kepler job is still active.
                        hint_timer = asyncio.get_running_loop().call_later(0.1, offer_hint, digest, packed)
                elif method == "mining.notify":
                    if en1 is None:
                        raise ValueError("job arrived before the subscription")
                    job = object_job(params, pool_target) if official else legacy_job(params, difficulty)
                    if any(digest not in model_cache(slot) for slot, digest in job.models):
                        raise ValueError("pool job references an unknown model")
                    if official and last_notify is not None:
                        current = (job.parent, job.height, job.models)
                        previous = (last_notify.parent, last_notify.height, last_notify.models)
                        if (current != previous and (not job.clean or job.parent == last_notify.parent)
                                or job.job_id == last_notify.job_id
                                or any(existing.job_id == job.job_id for existing, _ in jobs.values())
                                or any(existing.job_id == job.job_id for existing, _ in pending.values())):
                            raise ValueError("stale or inconsistent neb-pool/1 job")
                    if job.combined and hint_timer is not None:
                        hint_timer.cancel()
                    last_notify = job
                    if job.clean:
                        # Retirement follows the clean notification even while the local socket drains.
                        jobs.clear()
                    if official and buffered_job is not None and buffered_job.clean:
                        job = replace(job, clean=True)
                    buffered_job = job
                    buffered_received_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                elif method:
                    if method == "client.reconnect":
                        raise Reconnect("pool requested reconnect")
                    if method == "mining.set_extranonce":
                        raise Reconnect("pool changed extranonce")
                    monitor.event("unknown_method", method=re.sub(r"[^a-z_.]", "?", str(method)[:64]))
                else:
                    monitor.event("unexpected_response", request=number if type(number) is int else None)
            if miner_read in ready and pool_flush is None and not draining and switch_target is None:
                kind, payload = miner_read.result()
                if kind == 6:
                    # Give the already-pending pool read one event-loop turn. A clean
                    # notification can follow other buffered messages. Keep this exact
                    # miner frame until those updates have retired any invalid jobs.
                    await asyncio.sleep(0)
                    if pool_read.done() or (health_task is not None and health_task.done()):
                        continue
                miner_read = asyncio.create_task(read_miner(miner_in))
                # The miner sends a Share for every hit, including block candidates.
                # Its following Submit for a block is the same nonce.
                if kind == 6:
                    local_id, nonce = struct.unpack("<QI", payload)
                    if local_id in jobs:
                        job, en2_hex = jobs[local_id]
                        if official and job.expiry <= time.time():
                            del jobs[local_id]
                            monitor.event("stale_local_hit", sequence=local_id)
                            continue
                        slot = job.slot
                        sent = time.monotonic()
                        request(writer, next_id, "mining.submit",
                                [login, job.job_id, en2_hex, job.submit_time, nonce if official else f"{nonce:08x}"])
                        timing = (dict(nonce=nonce, queued_epoch_us=time.time_ns() // 1000)
                                  if share_timing and slot == 1 else {})
                        pending[next_id] = (job, sent)
                        monitor.event("submitted", slot=slot, request=next_id, sequence=local_id,
                                      difficulty=str(job.difficulty), in_flight=len(pending), **timing)
                        next_id += 1
                        pool_flush = asyncio.create_task(flush(writer, "pool"))
                    else:
                        monitor.event("stale_local_hit", sequence=local_id)
                elif kind == 8:
                    roll_id, = struct.unpack("<Q", payload)
                elif kind == 4:
                    candidate_id, = struct.unpack_from("<Q", payload)
                    local = jobs.get(candidate_id)
                    monitor.event("block_candidate", sequence=candidate_id, slot=local[0].slot if local else None)
                else:
                    monitor.event("unexpected_miner_frame", kind=kind)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, DecimalException, struct.error) as error:
        # A broken or truncated notification invalidates the job/target context;
        # discard it and establish a new subscription at the configured pool endpoint.
        raise Reconnect(f"invalid protocol frame ({type(error).__name__})") from error
    finally:
        if hint_timer is not None:
            hint_timer.cancel()
        for number, (job, _) in pending.items():
            monitor.event("unconfirmed", request=number, slot=job.slot)
        tasks = [t for t in (pool_read, miner_read, pool_flush, miner_flush, health_task) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def sky_flags(args):
    flags = []
    for key in ("sky", "sky_threads", "sky_address", "sky_device"):
        value = getattr(args, key)
        if value is not None:
            flags.extend(("--" + key.replace("_", "-"), str(value)))
    return flags


@contextlib.asynccontextmanager
async def thermal_helpers(event):
    """Keep the optional controller scoped to this worker, independent of the viewer."""
    from mac_thermals import ThermalHelpers, gpu_throttle_reader

    with gpu_throttle_reader() as read:
        if not read:
            event("thermal_helpers_unavailable")
            yield None
            return
        with TemporaryDirectory(prefix="neb-helpers-") as directory:
            path = Path(directory) / "limit"
            pending = path.with_suffix(".tmp")

            async def sample():
                policy = ThermalHelpers()
                try:
                    previous = read()
                    while True:
                        await asyncio.sleep(2)
                        current = read()
                        limit = policy.update(previous, current)
                        previous = current
                        if limit is not None:
                            pending.write_bytes(str(limit).encode("ascii"))
                            pending.replace(path)
                except OSError:
                    # The worker expires a missing heartbeat and uses its normal cap.
                    event("thermal_helpers_unavailable")

            task = asyncio.create_task(sample())
            try:
                yield path
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


async def run(args, monitor):
    controller = thermal_helpers(monitor.event) if getattr(args, "thermal_helpers", False) else contextlib.nullcontext()
    async with controller as helper_path:
        return await _run(args, monitor, helper_path)


async def _run(args, monitor, helper_path):
    login = args.address_file.read_text().strip()
    if not re.fullmatch(r"neb1[a-z0-9]{58}", login):
        raise RuntimeError("invalid NEB address in local file")
    if args.worker:
        login += "." + args.worker
    pool = await monitor.pool_selector.connect(monitor.event, dial=open_pool)
    connected = asyncio.get_running_loop().create_future()

    def connect(reader, writer):
        if not connected.done():
            connected.set_result((reader, writer))
        else:
            writer.close()

    proc = None
    log_reader = None
    try:
        tls = pool[1].get_extra_info("ssl_object")
        if tls is None:
            monitor.event("tcp_connected")
        else:
            monitor.event("tls_connected", tls=tls.version())
        async with await asyncio.start_server(connect, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            share_timing = monitor.trace_tess_shares
            env = os.environ.copy()
            env.pop("NEB_METAL_HELPER_LIMIT_FILE", None)
            if helper_path:
                env["NEB_METAL_HELPER_LIMIT_FILE"] = str(helper_path)
            if share_timing:
                env["NEB_TESS_SHARE_TIMING"] = "1"
            else:
                env.pop("NEB_TESS_SHARE_TIMING", None)
            proc = await asyncio.create_subprocess_exec(str(args.miner), "--dataset", str(args.dataset),
                *(["--stratum-adapter"] if args.selective else []), *(["--tess-ahead"] if args.tess_ahead else []),
                *sky_flags(args), "--node", f"127.0.0.1:{port}", stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.PIPE if args.tess_ahead else None, env=env)
            monitor.event("miner_started", pid=proc.pid, thermal_helpers=helper_path is not None)
            log_reader = asyncio.create_task(miner_log(proc, monitor))
            exited = asyncio.create_task(proc.wait())
            try:
                await asyncio.wait([connected, exited], timeout=10, return_when=asyncio.FIRST_COMPLETED)
                if exited.done():
                    raise RuntimeError(f"Metal miner exited before connecting (status {exited.result()})")
                if not connected.done():
                    raise LocalReconnect("Metal miner did not connect")
                worker = connected.result()
            finally:
                exited.cancel()
                await asyncio.gather(exited, return_exceptions=True)
        try:
            active = asyncio.create_task(session(pool, worker, login, monitor, proc.stdin, share_timing=share_timing,
                                                 health=PoolHealth(monitor.pool_selector),
                                                 mode_control=monitor.mode_control()))
            try:
                done, _ = await asyncio.wait([log_reader, active], return_when=asyncio.FIRST_COMPLETED)
                if log_reader in done and not active.done():
                    await log_reader
                    if monitor.remaining() > 0:
                        raise LocalReconnect("local miner ended")
                return await active
            finally:
                active.cancel()
                await asyncio.gather(active, return_exceptions=True)
        finally:
            worker[1].close()
    finally:
        pool[1].close()
        if proc is not None:
            try:
                await asyncio.wait_for(proc.wait(), 2)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 2)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
            monitor.event("miner_reaped", pid=proc.pid, status=proc.returncode)
            if log_reader is not None:
                await log_reader


def reconnect_delay(failures):
    # Equal jitter keeps repeated failures from producing either a hot loop or a fleet-wide retry burst.
    ceiling = 2 ** min(max(1, failures), 5)
    return ceiling / 2 + secrets.randbelow(1001) / 1000 * (ceiling / 2)


async def supervise(args, monitor):
    failures = 0
    startup_deadline = time.monotonic() + 60
    while monitor.remaining() > 0:
        if monitor.started is None and time.monotonic() >= startup_deadline:
            raise RuntimeError("no mining job within startup deadline")
        monitor.connection += 1
        accepted = monitor.counts["accepted"]
        try:
            switch_target = await run(args, monitor)
            if switch_target is None:
                return
            if isinstance(switch_target, ModeSwitch):
                previous = monitor.pool_selector
                monitor.pool_selector = PoolSelector(monitor.payout_pools[switch_target.target], previous.strategy,
                                                     preferred_host=endpoint_url(previous.selected).hostname)
                with contextlib.suppress(OSError):
                    switch_target.path.unlink()
            else:
                monitor.pool_selector.prefer_health_target(*switch_target)
            failures = 0
        except Pause:
            if monitor.counts["accepted"] > accepted:
                monitor.pool_selector.accepted()
            start = time.monotonic()
            monitor.event("paused")
            try:
                while monitor.pause_file.exists():
                    await asyncio.sleep(0.25)
            finally:
                monitor.paused_s += time.monotonic()-start
            monitor.event("resuming", paused_s=round(monitor.paused_s, 2))
        except ssl.SSLCertVerificationError:
            raise
        except AuthorizationRefused:
            retry = monitor.pool_selector.authorization_refused()
            monitor.event("pool_authorization_refused", endpoint=monitor.pool_selector.selected, retry=retry)
            if not retry:
                raise
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError) as error:
            if isinstance(error, FileNotFoundError) or (not args.duration and not monitor.pool_selector.can_failover
                                                        and not isinstance(error, RenewSubscription)):
                raise
            accepted_here = monitor.counts["accepted"] > accepted
            if not isinstance(error, LocalReconnect):
                monitor.pool_selector.failed(accepted=accepted_here)
            elif accepted_here:
                monitor.pool_selector.accepted()
            failures = 1 if accepted_here else min(failures + 1, 5)
            available = monitor.remaining()
            if monitor.started is None:
                available = min(available, max(0, startup_deadline - time.monotonic()))
            delay = min(available, reconnect_delay(failures))
            monitor.event("reconnect", reason=safe_error(error), retry_s=delay)
            await asyncio.sleep(delay)


def safe_error(error):
    return type(error).__name__ + ": " + re.sub(r"neb1[a-zA-Z0-9._-]+", "[redacted]", str(error))[:240]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    pools = parser.add_mutually_exclusive_group()
    pools.add_argument("--pool", action="append", metavar="URL", help="explicit pool URL (repeat to enable selection)")
    pools.add_argument("--pool-template", metavar="URL", help="expand an official Suprnova URL to every region")
    parser.add_argument("--pool-strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY,
                        help="endpoint ranking (default: %(default)s; LeastBusy uses a responsiveness proxy)")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--trial-baseline-log", type=Path, help="pause another local supervisor during a timed trial")
    parser.add_argument("--duration", type=float, help="mine for this many seconds from first dispatched job")
    parser.add_argument("--selective", action="store_true", help="validate and select GPU sparse screening per model")
    parser.add_argument("--thermal-helpers", action="store_true", help="reduce triple-mode CPU helpers during GPU thermal control")
    parser.add_argument("--tess-ahead", action="store_true", help="prepare early TESS weights while Kepler is active")
    parser.add_argument("--worker", help="Suprnova worker suffix")
    parser.add_argument("--log", type=Path, help="new JSONL event log")
    parser.add_argument("--trace-tess-shares", action="store_true", help="record local TESS share timings in --log")
    parser.add_argument("--test-reconnect", action="store_true", help="exercise one reconnect after a confirmed share")
    parser.add_argument("--pause-file", type=Path, help="disconnect and stop the GPU while this file exists")
    parser.add_argument("--address-file", type=Path, default=ROOT / ".neb-payout-address")
    parser.add_argument("--dataset", type=Path, default=ROOT / "build/neb-datasets.bin")
    parser.add_argument("--miner", type=Path, default=ROOT / "node/target/release/neb-miner-metal")
    parser.add_argument("--sky", help="opt in to the upstream CPU sky search at http://HOST:PORT")
    parser.add_argument("--sky-threads", type=int, help="CPU search threads (default: one)")
    parser.add_argument("--sky-address", help="optional address to send to the sky server")
    parser.add_argument("--sky-device", help="optional device label to send to the sky server")
    args = parser.parse_args()
    if args.sky_threads is not None and args.sky_threads < 1:
        parser.error("--sky-threads must be positive")
    if args.sky is not None and not args.sky.startswith("http://"):
        parser.error("--sky requires an http:// URL")
    if args.tess_ahead and not args.selective:
        parser.error("--tess-ahead requires --selective")
    if args.thermal_helpers and not (args.selective and os.getenv("NEB_COMBINED_PAIRS") == "1"
                                     and os.getenv("NEB_CACHE_EXPERIMENT") == "triples"):
        parser.error("--thermal-helpers requires selective triple mode")
    if args.trace_tess_shares and args.log is None:
        parser.error("--trace-tess-shares requires --log")
    if args.worker and not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", args.worker):
        parser.error("invalid worker name")
    if args.trial_baseline_log and args.duration != 1800:
        parser.error("a local trial requires --duration 1800")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("duration must be positive")
    try:
        monitor = Monitor(args)
    except ValueError as error:
        parser.error(str(error))
    monitor.event("start", worker=args.worker, duration_s=args.duration,
                  sky_threads=(args.sky_threads or 1) if args.sky else 0,
                  pool_endpoints=monitor.pool_selector.endpoints, pool_strategy=monitor.pool_selector.strategy,
                  trace_tess_shares=monitor.trace_tess_shares)
    outcome = "failed"
    try:
        watchdog = args.timeout if not args.duration else args.duration + 60 + (3600 if args.pause_file else 0)
        if args.trial_baseline_log:
            from metal_trial import timed_trial

            async def trial():
                finished = None
                try:
                    async with timed_trial(args.trial_baseline_log, monitor.event):
                        try:
                            await asyncio.wait_for(supervise(args, monitor), args.duration + 90)
                        finally:
                            finished = time.monotonic()
                finally:
                    # Restoring the other supervisor is outside the timed visit.
                    if finished is not None:
                        monitor.paused_s += time.monotonic() - finished

            asyncio.run(trial())
        else:
            asyncio.run(asyncio.wait_for(supervise(args, monitor), watchdog))
        outcome = "completed" if monitor.counts["accepted"] else "no_pool_acceptance"
        if outcome != "completed":
            sys.exit(1)
        if not args.duration:
            print("CPU-verified Metal share accepted by pool", flush=True)
    except KeyboardInterrupt:
        outcome = "interrupted"
        sys.exit(130)
    except Exception as error:
        monitor.event("error", reason=safe_error(error))
        sys.exit(1)
    finally:
        monitor.summary(outcome)
        if monitor.log:
            monitor.log.close()
