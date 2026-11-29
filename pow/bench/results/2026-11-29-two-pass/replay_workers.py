r"""Replay warmed Metal work over a loopback work service (Python 3.11+).

Run once per worker build with the same dataset, fixture, slot, seed, header
count, and local payout file. Use a local placeholder payout file for new
comparisons, or the same local file as the original run for exact input parity.
The worker sees only a derived job prefix. Output is one JSON record containing
timings, counts, and a SHA-256 of sorted (job serial, nonce) little-endian pairs.

Example from the repository root:
  python3 pow/bench/results/2026-11-29-two-pass/replay_workers.py \
    --worker ./neb-miner-metal --dataset ./datasets.bin --payout-file ./local-payout \
    --slot TESS --fixture B --seed 22200 --headers 7

For timed template refreshes, replace --headers with --seconds 120. Use
--private-frame-digest only for local input parity checks.
"""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


PUBLIC_FIXTURES = Path(__file__).resolve().parent.parent / "2026-11-28-m1-max"
SLOTS = ("Kepler", "TESS")
WARM_HEADERS = 2
REFRESH_SECONDS = 2
NONCES_PER_HEADER = 1 << 32
DIFFICULTY = 100_000_000
POOL_TARGET = ((1 << 256) - 1) // DIFFICULTY
HELLO = b"\x01\x00\x0fneb-miner-metal"
PAIR = struct.Struct("<QI")
FINAL_ATTEMPTS = re.compile(r"final attempts (\d+), mismatches (\d+), fallbacks (\d+)")
SUBMISSION_FINAL = re.compile(
    r"submission final attempted (\d+) written (\d+) backpressure (\d+) write_errors (\d+)"
)


class ReplayError(Exception):
    """A diagnostic safe to print without including local inputs."""


class Parser(argparse.ArgumentParser):
    def error(self, _message):
        self.exit(2, "Invalid replay arguments. See --help.\n")


def frame(kind, payload):
    return struct.pack("<IB", len(payload) + 1, kind) + payload


def job_frame(sequence, seed, height, prefix):
    # Work-service framing matches the Stratum adapter for this fixed template.
    bits, stamp, end = 0xA7800000, 1, 96
    block_target = (bits & 0xFFFFFF) << (bits >> 24)
    extranonce = struct.pack("<II", seed, sequence)
    coinbase = prefix + extranonce
    payload = b"".join((
        struct.pack("<QBI", sequence, 1, 1), b"\x01" * 32,
        struct.pack("<III", stamp, end - stamp, bits),
        block_target.to_bytes(32, "little"), POOL_TARGET.to_bytes(32, "little"),
        bytes([len(coinbase)]), coinbase, bytes([0, 8, 0]),  # empty suffix, 8-byte extranonce2, empty branch
        struct.pack("<I", 1), b"\x02" * 32, struct.pack("<II", height, end),
    ))
    return frame(2, payload)


def workload(args):
    if not args.worker.is_file() or not os.access(args.worker, os.X_OK):
        raise ReplayError("Worker must be a local executable.")
    if not args.dataset.is_file():
        raise ReplayError("Dataset must be a local file.")
    if not args.payout_file.is_file() or not args.manifest.is_file():
        raise ReplayError("Payout and fixture manifest must be local files.")
    with args.payout_file.open("rb") as stream:
        contents = stream.read(4097)
    payout = contents.strip()
    if not payout or len(contents) > 4096 or b"\n" in payout or b"\r" in payout:
        raise ReplayError("Payout file must contain one short, nonempty value.")
    with args.manifest.open(newline="", encoding="utf-8") as stream:
        matches = [row for row in csv.DictReader(stream)
                   if row.get("slot") == args.slot and row.get("fixture") == args.fixture]
    if len(matches) != 1:
        raise ReplayError("Fixture manifest must contain one matching slot and fixture.")
    row, = matches
    directory = args.fixture_dir.resolve()
    packed_path = (directory / row["file"]).resolve()
    if Path(row["file"]).name != row["file"] or packed_path.parent != directory or not packed_path.is_file():
        raise ReplayError("Fixture must be a file inside the fixture directory.")
    with packed_path.open("rb") as stream:
        packed = stream.read(13_001)
    model_hash = bytes.fromhex(row["model_hash"])
    height = int(row["height"])
    if (len(model_hash) != 32 or len(packed) != 13_000 or not 0 <= height < 1 << 32
            or hashlib.sha256(packed).hexdigest() != row["file_sha256"]):
        raise ReplayError("Fixture metadata or checksum is invalid.")
    return frame(7, bytes([SLOTS.index(args.slot)]) + model_hash + packed), height, hashlib.sha256(payout).digest()


async def read_frame(reader):
    size, = struct.unpack("<I", await reader.readexactly(4))
    if not 1 <= size <= 4096:
        raise ReplayError("Invalid worker frame size.")
    try:
        data = await reader.readexactly(size)
    except asyncio.IncompleteReadError:
        raise ReplayError("Truncated worker frame.") from None
    return data[0], data[1:]


@dataclass
class Measurement:
    warm_time: float | None = None
    started: float | None = None
    offset: tuple | None = None
    final: tuple | None = None
    attempts: tuple | None = None
    submission: tuple | None = None
    mode: str | None = None
    two_pass_verified: bool = False
    two_pass_disabled: bool = False
    offered_s: float | None = None
    frame_digest: str | None = None
    samples: list = field(default_factory=list)
    rolls: list = field(default_factory=list)
    sends: list = field(default_factory=list)
    hits: list = field(default_factory=list)


async def read_status(stderr, slot, result, warm_sample):
    pattern = re.compile(rf"slot (sample|final) {slot} evaluated (\d+) screened (\d+) work_ns (\d+)")
    while raw := await stderr.readline():
        now = time.monotonic()
        line = raw.decode("utf-8", errors="replace").strip()
        if line.startswith(f"active scanner slot {slot} "):
            result.mode = line.split()[-1]
        if "Metal two-pass pair scanner verified" in line:
            result.two_pass_verified = True
        if any(marker in line for marker in ("using direct pair scanner", "retrying with direct pair scanner",
                                              "disabling two-pass")):
            result.two_pass_disabled = True
        if match := FINAL_ATTEMPTS.fullmatch(line):
            result.attempts = tuple(map(int, match.groups()))
        if match := SUBMISSION_FINAL.fullmatch(line):
            result.submission = tuple(map(int, match.groups()))
        if match := pattern.fullmatch(line):
            counts = tuple(map(int, match.groups()[1:]))
            if match[1] == "final":
                result.final = counts
            elif result.started is not None:
                result.samples.append((now - result.started, counts))
            elif counts[1] == WARM_HEADERS * NONCES_PER_HEADER:
                result.offset = counts
                warm_sample.set()


def record_response(message, last_sent, result):
    kind, payload = message
    if kind == 8:
        return struct.unpack("<Q", payload)[0]
    if kind != 6:
        raise ReplayError("Unexpected worker frame.")
    hit = PAIR.unpack(payload)
    if not 1 <= hit[0] <= last_sent:
        raise ReplayError("Share references a job that was never sent.")
    if hit[0] > WARM_HEADERS:
        result.hits.append(hit)
    return None


async def wait_for_rollover(reader, seq, result):
    while (roll := record_response(await read_frame(reader), seq, result)) is None:
        pass
    if roll != seq:
        raise ReplayError("Unexpected worker rollover sequence.")


async def serve_timed(reader, writer, packet, seconds, result, deadline):
    count = seconds // REFRESH_SECONDS

    async def offer():
        digest = hashlib.sha256()
        for index in range(count):
            job = packet(WARM_HEADERS + 1 + index)
            await asyncio.sleep(max(0, result.started + REFRESH_SECONDS * index - time.monotonic()))
            writer.write(job)
            result.sends.append(time.monotonic() - result.started)
            digest.update(job)
            await writer.drain()
        await asyncio.sleep(max(0, result.started + seconds - time.monotonic()))
        result.offered_s = time.monotonic() - result.started
        result.frame_digest = digest.hexdigest()
        writer.close()
        deadline.reschedule(min(deadline.when(), asyncio.get_running_loop().time() + 4))

    async def receive():
        try:
            while True:
                message = await read_frame(reader)
                roll = record_response(message, WARM_HEADERS + len(result.sends), result)
                if roll is not None:
                    raise ReplayError("Worker exhausted a timed template before its refresh.")
        except (asyncio.IncompleteReadError, ConnectionError) as error:
            if result.offered_s is None or getattr(error, "partial", b""):
                raise ReplayError("Worker connection closed before its timed replay completed.") from None

    offer_task = asyncio.create_task(offer())
    receive_task = asyncio.create_task(receive())
    try:
        await asyncio.gather(offer_task, receive_task)
    finally:
        for task in (offer_task, receive_task):
            task.cancel()
        await asyncio.gather(offer_task, receive_task, return_exceptions=True)


async def serve(reader, writer, model, height, prefix, args, result, warm_sample, deadline):
    if await read_frame(reader) != (1, HELLO):
        raise ReplayError("Expected the Metal worker's version-one greeting.")

    def packet(seq):
        return job_frame(seq, args.seed, height, prefix)

    writer.write(model)
    writer.write(packet(1))
    await writer.drain()
    warm_started = time.monotonic()

    async def warm_up():
        await wait_for_rollover(reader, 1, result)
        writer.write(packet(2))
        await writer.drain()
        await wait_for_rollover(reader, 2, result)
        result.warm_time = time.monotonic() - warm_started
        await warm_sample.wait()

    await asyncio.wait_for(warm_up(), 15 if args.seconds is not None else None)
    result.started = time.monotonic()
    if args.seconds is not None:
        await serve_timed(reader, writer, packet, args.seconds, result, deadline)
    else:
        for seq in range(WARM_HEADERS + 1, WARM_HEADERS + args.headers + 1):
            writer.write(packet(seq))
            await writer.drain()
            await wait_for_rollover(reader, seq, result)
            result.rolls.append(time.monotonic() - result.started)
        writer.close()


def summarize(args, result, returncode, ended):
    if result.final is None or result.offset is None:
        raise ReplayError("Worker did not complete the warmed replay.")
    evaluated, screened, _ = (end - start for end, start in zip(result.final, result.offset))
    if not 0 < evaluated <= screened:
        raise ReplayError("Invalid measured slot counters.")
    if returncode != 1 or result.mode != "selective" or result.attempts != (result.final[0], 0, 0):
        raise ReplayError("Worker failed its selective-mode, disconnect, or validation check.")
    if result.submission is None or result.submission[0] != result.submission[1] or result.submission[3]:
        raise ReplayError("Worker did not write every submitted message.")
    verified = result.two_pass_verified and not result.two_pass_disabled
    if args.require_two_pass and not verified:
        raise ReplayError("Worker did not verify and retain the two-pass scanner.")
    extra = {}
    if args.seconds is None:
        headers = args.headers
        if len(result.rolls) != headers or screened != headers * NONCES_PER_HEADER:
            raise ReplayError("Worker did not complete the requested full headers.")
        elapsed = result.rolls[-1]
        extra["rollover_s"] = result.rolls
    else:
        headers = args.seconds // REFRESH_SECONDS
        elapsed = ended - result.started
        if len(result.sends) != headers or screened >= headers * NONCES_PER_HEADER:
            raise ReplayError("Invalid timed header or nonce count.")
        skew = max(abs(t - REFRESH_SECONDS * i) for i, t in enumerate(result.sends))
        if skew >= 0.12 or result.offered_s - args.seconds >= 0.12:
            raise ReplayError("Timed headers missed their refresh cadence.")
        if not args.seconds <= result.offered_s <= elapsed < args.seconds + 2:
            raise ReplayError("Worker exceeded the shutdown drain window.")
        if result.two_pass_disabled:
            raise ReplayError("Worker switched to the direct scanner in timed replay.")
        extra.update(offered_s=result.offered_s, max_skew_ms=skew * 1000, refresh_s=REFRESH_SECONDS)
        if args.private_frame_digest:
            extra["frame_digest"] = result.frame_digest
    samples = [(0.0, 0)] + [(t, counts[0] - result.offset[0]) for t, counts in result.samples]
    timed = args.seconds is not None
    low = 4.7 if timed else 4.8
    intervals = [(after - before) / (end - start) for (start, before), (end, after) in zip(samples, samples[1:])
                 if (low <= end - start <= 5.3 if timed else low < end - start < 5.3)
                 and end <= elapsed and 0 <= before <= after <= evaluated]
    if len(intervals) < (max(1, args.seconds // 5 - 2) if timed else 1):
        raise ReplayError("Too few complete approximately five-second measurement intervals.")
    if timed:
        extra.update(windows_5s=len(intervals), min_5s_tickets_per_s=min(intervals),
                     avg_5s_tickets_per_s=sum(intervals) / len(intervals))
    hits = sorted(result.hits)
    if len(hits) != len(set(hits)):
        raise ReplayError("Worker returned duplicate hits.")
    hit_hash = hashlib.sha256()
    for match in hits:
        hit_hash.update(PAIR.pack(*match))
    return dict(slot=args.slot, fixture=args.fixture, seed=args.seed, headers=headers, difficulty=DIFFICULTY,
                warm_headers=WARM_HEADERS, warm_s=result.warm_time, elapsed_s=elapsed,
                evaluated=evaluated, screened=screened, tickets_per_s=evaluated / elapsed,
                peak_5s_tickets_per_s=max(intervals), hits=len(hits), hits_sha256=hit_hash.hexdigest(),
                two_pass_verified=verified, mismatches=0, fallbacks=0, **extra)


async def replay(args, model, height, prefix):
    connected = asyncio.get_running_loop().create_future()
    warm_sample = asyncio.Event()
    result = Measurement()

    def accept(reader, writer):
        if connected.done():
            writer.close()
        else:
            connected.set_result((reader, writer))

    async with await asyncio.start_server(accept, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        proc = await asyncio.create_subprocess_exec(
            str(args.worker.resolve()), "--stratum-adapter", "--dataset", str(args.dataset.resolve()),
            "--node", f"127.0.0.1:{port}", stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        status = asyncio.create_task(read_status(proc.stderr, SLOTS.index(args.slot), result, warm_sample))
        protocol = None
        try:
            async with asyncio.timeout(args.timeout) as deadline:
                reader, writer = await asyncio.wait_for(asyncio.shield(connected), 10)
                server.close()
                protocol = asyncio.create_task(serve(reader, writer, model, height, prefix, args, result,
                                                     warm_sample, deadline))
                await asyncio.gather(protocol, status)
                returncode = await proc.wait()
                return summarize(args, result, returncode, time.monotonic())
        finally:
            server.close()
            if connected.done() and not connected.cancelled():
                connected.result()[1].close()
            else:
                connected.cancel()
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            tasks = [task for task in (protocol, status) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Drain buffered stderr after cancellation so asyncio can finish closing the child.
            await proc.stderr.read()
            await proc.wait()


def main():
    parser = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--payout-file", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=PUBLIC_FIXTURES / "fixtures.csv")
    parser.add_argument("--fixture-dir", type=Path, default=PUBLIC_FIXTURES / "fixtures")
    parser.add_argument("--slot", required=True, choices=SLOTS)
    parser.add_argument("--fixture", required=True, help="fixture ID from the manifest (A, B, or C by default)")
    parser.add_argument("--seed", required=True, type=int)
    schedule = parser.add_mutually_exclusive_group(required=True)
    schedule.add_argument("--headers", type=int, help="number of full measured nonce ranges")
    schedule.add_argument("--seconds", type=int, help="even measured duration with a clean job every two seconds")
    parser.add_argument("--private-frame-digest", action="store_true", help="include a private timed-input digest")
    parser.add_argument("--timeout", type=float, default=900, help="replay timeout in seconds")
    parser.add_argument("--require-two-pass", action="store_true", help="require the worker to verify two-pass mode")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Z]", args.fixture):
        parser.error("fixture ID must be an uppercase letter")
    if not 0 <= args.seed < 1 << 32:
        parser.error("seed out of range")
    max_headers = (1 << 32) - WARM_HEADERS - 1
    if args.headers is not None and (not 1 <= args.headers <= max_headers or args.private_frame_digest):
        parser.error("header count out of range or incompatible option")
    if args.seconds is not None and (not 6 <= args.seconds <= REFRESH_SECONDS * max_headers
                                     or args.seconds % REFRESH_SECONDS):
        parser.error("seconds must be even and at least six")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    try:
        print(json.dumps(asyncio.run(replay(args, *workload(args))), allow_nan=False))
    except ReplayError as error:
        parser.exit(1, f"{error}\n")
    except TimeoutError:
        parser.exit(1, "Worker replay timed out.\n")
    except KeyboardInterrupt:
        parser.exit(130, "Worker replay interrupted.\n")
    except (OSError, EOFError, ValueError, KeyError, TypeError, RuntimeError, struct.error, csv.Error):
        parser.exit(1, "Unable to read replay inputs or the worker protocol.\n")


if __name__ == "__main__":
    main()
