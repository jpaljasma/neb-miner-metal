#!/usr/bin/env python3
"""Replay four matched combined jobs per arm through a loopback work service."""

import argparse
import asyncio
import csv
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "2026-11-29-two-pass"), str(HERE.parents[2] / "oracle")]
from replay_workers import FINAL_ATTEMPTS, HELLO, PAIR, SUBMISSION_FINAL, ReplayError, frame, read_frame
from blake3_full import blake3_full

FIXTURES = ("trained-C", "rpc-23729")
REGIMES = {"easy": (256, 0xDFFFFFFF), "sparse": (65_536, 0xD7FFFFFF)}
ARMS = ("release", "prepared")
DATASET_SHA256 = "57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174"
PUBLIC_SEED = b"neb-combined-worker-public-replay-v1"
JOB_COUNT = 4
BATCH = 16_384
HEIGHT = 30_420
SOLUTION = struct.Struct("<QB8sII")
FINAL_WORK = re.compile(r"slot final 2 evaluated (\d+) screened (\d+) work_ns (\d+)")


def fixture_models(fixture):
    with (HERE / "worker-fixtures.csv").open(newline="") as source:
        rows = sorted((row for row in csv.DictReader(source) if row["fixture"] == fixture), key=lambda row: row["slot"])
    if [row["slot"] for row in rows] != ["0", "1"]:
        raise ReplayError("Expected both fixture slots.")
    slots = []
    for slot, row in enumerate(rows):
        packed = (HERE / row["file"]).read_bytes()
        digest = blake3_full(b"neb-model-weights" + packed)
        if len(packed) != 13_000 or sha256(packed).hexdigest() != row["sha256"] or digest.hex() != row["weights_hash"]:
            raise ReplayError("Fixture weights failed checksum verification.")
        slots.append((frame(7, bytes([slot]) + digest + packed), digest))
    return slots


def job_packets(fixture, regime, round_number, seed):
    slots = fixture_models(fixture)
    models = b"".join(packet for packet, _ in slots)
    state = blake3_full(b"neb-models" + b"".join(digest for _, digest in slots))
    seed_scope = b"\0".join((PUBLIC_SEED, fixture.encode(), regime.encode(), bytes([round_number]), seed))
    prefix = struct.pack("<I", HEIGHT) + state + sha256(seed_scope).digest()
    difficulty, bits = REGIMES[regime]
    block_target = ((bits & 0xFFFFFF) << (bits >> 24)).to_bytes(32, "little")
    share_target = (((1 << 256) - 1) // difficulty).to_bytes(32, "little")
    for serial in range(1, JOB_COUNT + 1):
        coinbase = prefix + struct.pack("<Q", serial)
        # Work-service Stratum job, constant previous block, timestamp window,
        # empty suffix and Merkle branch, and one extranonce2 value.
        payload = b"".join((
            struct.pack("<QBI32sIII", serial, 1, 1, b"\x01" * 32, 1, 95, bits),
            block_target, share_target, bytes([len(coinbase)]), coinbase, bytes([0, 8, 0]),
            struct.pack("<I32sII", 1, b"\x02" * 32, HEIGHT, 96),
        ))
        yield (models if serial == 1 else b"") + frame(2, payload)


async def collect_job(reader, serial):
    shares, solution = [], None
    while True:
        kind, payload = await read_frame(reader)
        if kind == 6:
            job, nonce = PAIR.unpack(payload)
            if job != serial:
                raise ReplayError("Share refers to a different job.")
            shares.append(nonce)
        elif kind == 4:
            job, extra_size, extra, stamp, nonce = SOLUTION.unpack(payload)
            if job != serial or solution is not None or extra_size != 8 or any(extra) or stamp != 1 or nonce not in shares:
                raise ReplayError("Unexpected solution frame.")
            solution = nonce
        elif kind == 8:
            if payload != struct.pack("<Q", serial) or solution is None:
                raise ReplayError("Unexpected rollover or missing solution.")
            tickets = (solution // BATCH + 1) * BATCH
            if len(shares) != len(set(shares)) or any(nonce >= tickets for nonce in shares):
                raise ReplayError("Duplicate share or share outside the completed batches.")
            return (shares, solution, tickets)
        else:
            raise ReplayError("Unexpected response frame.")


def verify_worker(log, exit_code, results, arm, regime):
    def counters(pattern):
        records = [match for line in log.splitlines() if (match := pattern.fullmatch(line))]
        if len(records) != 1:
            raise ReplayError("Missing or ambiguous worker counters.")
        return tuple(map(int, records[0].groups()))

    total = sum(tickets for _, _, tickets in results)
    submitted = sum(len(shares) + 2 for shares, _, _ in results)
    if exit_code != 1 or "active scanner slot 2 combined" not in log:
        raise ReplayError("Wrong worker mode or exit status after closing the connection.")
    if "combined ticket finisher uses Metal" not in log:
        raise ReplayError("Expected the Metal combined finisher.")
    if ("combined digest inputs use Metal" in log) != (arm == "prepared" and regime == "sparse"):
        raise ReplayError("Wrong GPU preparation path for this arm and target.")
    if ("combined digest inputs use host (job share target)" in log) != (arm == "prepared" and regime == "easy"):
        raise ReplayError("Wrong target-dependent CPU preparation path.")
    if any(marker in log for marker in (
        "using the CPU", "using CPU inputs", "using host inputs", "combined input setup failed",
        "combined input dispatch failed", "GPU inputs unavailable",
    )):
        raise ReplayError("Worker reported a fallback.")
    evaluated, screened, work_ns = counters(FINAL_WORK)
    if (evaluated, screened) != (total, total) or work_ns <= 0 or counters(FINAL_ATTEMPTS) != (total, 0, 0):
        raise ReplayError("Incomplete ticket coverage, verification mismatch or fallback.")
    if counters(SUBMISSION_FINAL) != (submitted, submitted, 0, 0):
        raise ReplayError("Incomplete outbound submissions or queue errors.")


async def replay(binary, dataset, packets, arm, regime):
    connected = asyncio.get_running_loop().create_future()

    def accept(reader, writer):
        if connected.done():
            writer.close()
        else:
            connected.set_result((reader, writer))

    async with await asyncio.start_server(accept, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        started = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            binary, "--stratum-adapter", "--dataset", dataset, "--node", f"127.0.0.1:{port}",
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        stderr = asyncio.create_task(process.stderr.read())
        results, durations = [], []
        try:
            async with asyncio.timeout(20):
                reader, writer = await asyncio.shield(connected)
                if await read_frame(reader) != (1, HELLO):
                    raise ReplayError("Unexpected worker greeting.")
                greeting = time.monotonic() - started
                for serial, packet in enumerate(packets, 1):
                    offered = time.monotonic()
                    writer.write(packet)
                    await writer.drain()
                    results.append(await collect_job(reader, serial))
                    durations.append(time.monotonic() - offered)
                writer.close()
                await writer.wait_closed()
                await process.wait()
                if await reader.read():
                    raise ReplayError("Worker sent data after the final rollover.")
        finally:
            if connected.done():
                connected.result()[1].close()
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
            log = (await stderr).decode(errors="replace")
    verify_worker(log, process.returncode, results, arm, regime)
    steady_seconds = sum(durations[1:])
    steady_tickets = sum(tickets for _, _, tickets in results[1:])
    return results, {
        "steady_tickets": steady_tickets, "steady_seconds": steady_seconds,
        "steady_tickets_per_second": steady_tickets / steady_seconds,
        "first_job_ms": durations[0] * 1000, "greeting_ms": greeting * 1000,
        "verified_shares": sum(len(shares) for shares, _, _ in results), "test_solutions": len(results),
    }


async def run_matrix(args, fixtures, regimes, seed):
    binaries = dict(zip(ARMS, (args.control.resolve(), args.candidate.resolve())))
    for fixture in fixtures:
        for regime in regimes:
            order = ARMS if (args.round + FIXTURES.index(fixture)) % 2 else ARMS[::-1]
            packets = tuple(job_packets(fixture, regime, args.round, seed))
            runs = {arm: await replay(binaries[arm], args.dataset.resolve(), packets, arm, regime) for arm in order}
            if runs["release"][0] != runs["prepared"][0]:
                raise ReplayError("Arms differ in ordered shares, solutions or completed batch counts.")
            print(json.dumps({
                "fixture": fixture, "regime": regime, "round": args.round, "first_arm": order[0],
                **{arm: runs[arm][1] for arm in ARMS},
            }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, help="stock Metal worker executable")
    parser.add_argument("--candidate", type=Path, help="difficulty-routed Metal worker executable")
    parser.add_argument("--dataset", type=Path, help="pinned NEB mainnet dataset file")
    parser.add_argument("--seed-file", type=Path, help="optional local file containing arbitrary seed bytes")
    parser.add_argument("--fixture", choices=(*FIXTURES, "both"), default="trained-C")
    parser.add_argument("--target", choices=(*REGIMES, "both"), default="sparse")
    parser.add_argument("--round", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--dry-run", action="store_true", help="validate fixtures and construct jobs without running either worker")
    args = parser.parse_args()
    fixtures = FIXTURES if args.fixture == "both" else (args.fixture,)
    regimes = tuple(REGIMES) if args.target == "both" else (args.target,)
    try:
        if args.seed_file:
            with args.seed_file.open("rb") as source:
                seed = source.read(4097)
            if not 0 < len(seed) <= 4096:
                raise ReplayError("The local seed file must contain 1–4,096 bytes.")
        else:
            seed = PUBLIC_SEED
        if args.dry_run:
            for fixture in fixtures:
                for regime in regimes:
                    packets = tuple(job_packets(fixture, regime, args.round, seed))
                    print(f"{fixture} {regime} round {args.round}: validated weights and built {len(packets)} job packets")
            return
        if not all((args.control, args.candidate, args.dataset)):
            parser.error("--control, --candidate and --dataset are required for a replay")
        if not all(binary.is_file() and os.access(binary, os.X_OK) for binary in (args.control, args.candidate)):
            raise ReplayError("Both workers must be local executables.")
        with args.dataset.open("rb") as dataset:
            if file_digest(dataset, "sha256").hexdigest() != DATASET_SHA256:
                raise ReplayError("Dataset did not match the pinned mainnet SHA-256.")
        asyncio.run(run_matrix(args, fixtures, regimes, seed))
    except ReplayError as error:
        parser.exit(1, f"{error}\n")
    except TimeoutError:
        parser.exit(1, "Worker replay timed out.\n")
    except (OSError, EOFError, struct.error, ValueError):
        parser.exit(1, "Replay failed while opening inputs or exchanging worker frames.\n")


if __name__ == "__main__":
    main()
