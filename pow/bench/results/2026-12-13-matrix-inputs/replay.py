"""Paired local Metal replay with a continuously available four-thread Sky workload."""
import argparse
import asyncio
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import struct
import tempfile

RESULTS = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("worker", RESULTS / "2026-12-04-combined-inputs/replay-worker.py")
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)
worker.JOB_COUNT = 6
VERIFY = worker.verify_worker
ORDERS = [("stock", "d", "dh", "h"), ("d", "h", "stock", "dh"),
          ("h", "dh", "d", "stock"), ("dh", "stock", "h", "d")]


def batch():
    raw = bytearray(struct.pack("<4sHHI", b"NEBS", 1, 0, 8))
    for i in range(8):
        raw.extend(struct.pack("<H", 384))
        raw.extend(176 if j % (29+i) < 3 else 3 for j in range(384))
    return bytes(raw)


BATCH = batch()


async def sky(reader, writer):
    try:
        head = await reader.readuntil(b"\r\n\r\n")
        if head.startswith(b"GET /sky/v1/batch?"):
            data = BATCH
        elif head.startswith(b"POST /sky/v1/result?"):
            size = next(int(line.split(b":")[1]) for line in head.lower().splitlines()
                        if line.startswith(b"content-length:"))
            result = await reader.readexactly(size)
            if not result.startswith(b"NEBR"):
                return
            data = b""
        else:
            return
        writer.write(f"HTTP/1.0 200 OK\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
        await writer.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


def discovery_models(fixture):
    slots = []
    folder = RESULTS / "2026-12-04-combined-finish"
    with (folder / "fixtures.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["fixture"] != fixture:
                continue
            packed = (folder / row["file"]).read_bytes()
            digest = worker.blake3_full(b"neb-model-weights" + packed)
            if len(slots) != int(row["slot"]) or digest.hex() != row["weights_hash"]:
                raise ValueError("Invalid weights")
            slots.append((worker.frame(7, bytes([len(slots)]) + digest + packed), digest))
    if len(slots) != 2:
        raise ValueError("Missing model pair")
    return slots


async def measure(binary, dataset, packets, port):
    batches = 0

    def verify(log, *params):
        nonlocal batches
        VERIFY(log, *params)
        batches = log.count("sky result accepted 8 curves")
        if batches < 1 or log.count("FP16 matrix") != 2 or "matrix unavailable" in log:
            raise worker.ReplayError(f"Missing Sky results or matrix pipeline in {binary.name}: {log[:700]}")

    worker.verify_worker = verify
    with tempfile.TemporaryDirectory() as directory:
        launcher = Path(directory) / "launch"
        launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(str(binary.resolve()))} "$@" --sky http://127.0.0.1:{port} --sky-threads 4\n')
        launcher.chmod(0o700)
        result, timing = await worker.replay(launcher, dataset, packets, "prepared", "sparse")
    timing["sky_batches"] = batches
    return result, timing


async def run(args, *, seed_prefix=b"NEB-20261213-direct-inputs-", candidate="dh", orders=ORDERS):
    with args.dataset.open("rb") as dataset:
        if hashlib.file_digest(dataset, "sha256").hexdigest() != worker.DATASET_SHA256:
            raise ValueError("Dataset checksum mismatch")
    discovery = args.stage == "discovery"
    if discovery:
        worker.fixture_models = discovery_models
    fixtures = ("hf-15899",) if discovery else worker.FIXTURES
    seed = seed_prefix + args.stage.encode()
    async with await asyncio.start_server(sky, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        with args.output.open("x") as output:
            for index in range(8 if discovery else 24):
                for fixture in fixtures[::1 if index % 2 == 0 else -1]:
                    order = orders[index % len(orders)] if discovery else ("stock", candidate)
                    if not discovery and (index + fixtures.index(fixture)) % 2:
                        order = order[::-1]
                    packets = tuple(worker.job_packets(fixture, "sparse", index + 1, seed))
                    reference = None
                    measurements = {}
                    for arm in order:
                        result, timing = await measure(args.binaries / arm, args.dataset, packets, port)
                        if reference is not None and reference != result:
                            raise worker.ReplayError("Ordered shares, solutions or ticket counts differ")
                        reference = result
                        measurements[arm] = timing
                    row = dict(fixture=fixture, block=index + 1, order=order, measurements=measurements,
                               parity_sha256=hashlib.sha256(json.dumps(reference).encode()).hexdigest())
                    print(json.dumps(row), file=output, flush=True)
                    rates = {a: round(m["steady_tickets_per_second"]) for a, m in measurements.items()}
                    print(index + 1, fixture, rates, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("discovery", "holdout"))
    parser.add_argument("binaries", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    asyncio.run(run(parser.parse_args()))
