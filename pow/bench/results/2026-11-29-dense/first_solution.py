"""Paired clean-job latency from localhost offer to CPU-verified solution.

Run with Python 3.11 and NumPy from a NEB checkout. Both local workers stay
connected. Each worker parks after its solution and Roll frames go out.
The payout file supplies a deterministic job-prefix seed and is never logged.
"""
import argparse
import asyncio
from contextlib import suppress
import csv
import hashlib
from pathlib import Path
import re
import statistics
import struct
import sys
import time

if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11 or newer is required")

import numpy as np

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pow/oracle/nebhash2_oracle.py").is_file()), None)
if ROOT is None:
    raise SystemExit("place the replay inside a NEB checkout")
FIXTURES = ROOT / "pow/bench/results/2026-11-28-m1-max"
SLOTS = ("Kepler", "TESS")
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pow/oracle")]
from test_metal_stratum import frame, job_frame, read_miner
import nebhash2_oracle as oracle


class Dataset:
    def __init__(self, raw):
        self.n = len(raw) // 785
        self.records = np.frombuffer(raw, dtype=np.uint8).reshape(self.n, 785)

    def get(self, index):
        record = self.records[index]
        return record[:-1].astype(np.int64), int(record[-1])


def datasets(path):
    raw = memoryview(path.read_bytes())
    if raw[:8] != b"NMDS\x02\x00\x00\x00":
        raise ValueError("expected two KEP1 datasets")
    start = 8
    result = []
    for _ in range(2):
        if start + 12 > len(raw) or raw[start:start + 8] != b"NMD2\x01\x00\x00\x00":
            raise ValueError("invalid KEP1 dataset header")
        count, = struct.unpack_from("<I", raw, start + 8)
        start += 12
        size = 785 * count
        if count == 0 or size > len(raw) - start:
            raise ValueError("invalid KEP1 record count")
        result.append(Dataset(raw[start:start + size]))
        start += size
    if start != len(raw):
        raise ValueError("invalid KEP1 dataset length")
    return result


class Model:
    def __init__(self, metadata, slot):
        packed = (FIXTURES / "fixtures" / metadata["file"]).read_bytes()
        announced = bytes.fromhex(metadata["model_hash"])
        if (len(packed) != 13000 or hashlib.sha256(packed).hexdigest() != metadata["file_sha256"]
                or oracle.blake3(b"neb-model-weights" + packed) != announced):
            raise ValueError("training model failed weight verification")
        self.height = int(metadata["height"])
        self.wire = frame(7, bytes([slot]) + announced + packed)
        encoded = np.frombuffer(packed, dtype=np.uint8)
        nibbles = np.empty(2 * len(encoded), dtype=np.int64)
        nibbles[::2], nibbles[1::2] = encoded & 15, encoded >> 4
        nibbles[nibbles >= 8] -= 16
        self.layers = []
        start = 0
        for layer in oracle.ARCHS[1][1]:
            self.layers.append(nibbles[start:start + layer.nw].reshape(layer.shape))
            start += layer.nw


def public_models():
    with (FIXTURES / "fixtures.csv").open(newline="") as source:
        entries = {(row["slot"], row["fixture"]): row for row in csv.DictReader(source)}
    return [{label: Model(entries[(name, label)], slot) for label in "ABC"} for slot, name in enumerate(SLOTS)]


class Job:
    def __init__(self, ident, seed, slot, model, dataset, prefix):
        self.ident, self.model, self.dataset = ident, model, dataset
        self.time = 1
        self.extranonce = bytes(8)
        exponent = (17, 20)[slot]
        self.bits = ((232 - exponent) << 24) | 0xFFFFFF
        self.bound = (self.bits & 0xFFFFFF) << (self.bits >> 24)
        parent, shares_root = b"\x01" * 32, b"\x02" * 32
        tag = hashlib.sha256(f"first-solution:{seed}:{slot}:{ident}".encode()).digest()[:8]
        template = ["replay", parent.hex(), prefix.hex(), "", [], "00000001", f"{self.bits:08x}",
                    "00000001", True, model.height, "", slot, "00000001", shares_root.hex(), "00000060"]
        wire = job_frame(ident, template, tag, len(self.extranonce), 1 << exponent)
        # Header and job fields precede the two 32-byte targets. Use the exactly
        # normalized block target for both fields.
        offset = 5 + struct.calcsize("<QBI32sIII")
        target = self.bound.to_bytes(32, "little")
        if wire[offset:offset + 32] != target:
            raise ValueError("work-service block target encoding changed")
        self.wire = model.wire + wire[:offset] + target * 2 + wire[offset + 64:]
        leaf = oracle.blake3(b"leaf" + oracle.blake3(prefix + tag + self.extranonce))
        body = oracle.blake3(b"body" + struct.pack("<I", 1) + leaf + shares_root)
        self.header = struct.pack("<I", 1) + parent + body + struct.pack("<II", self.time, self.bits)

    def verify(self, nonce):
        key = oracle.blake3(self.header + struct.pack("<I", nonce))
        ticket = oracle.share(1, self.model.layers, self.dataset, key)[2]
        if int.from_bytes(ticket, "little") > self.bound:
            raise RuntimeError("independent CPU oracle rejected a submitted ticket")


class Worker:
    def __init__(self, process):
        self.process = process
        self.reader = self.writer = None
        self.fault = self.outbox = None
        self.count = 0
        self.reasons = []
        self.logs = asyncio.create_task(self.read_logs())

    async def read_logs(self):
        while line := await self.process.stderr.readline():
            text = line.decode(errors="replace").strip()
            if "switching to the fallback scanner" in text:
                self.reasons.append("CPU fallback")
            if "disabling two-pass" in text or "retrying with direct pair scanner" in text:
                self.reasons.append("two-pass verification or dispatch failure")
            if match := re.fullmatch(r"final attempts (\d+), mismatches (\d+), fallbacks (\d+)", text):
                self.fault = tuple(map(int, match.groups()[1:]))
            if match := re.fullmatch(
                r"submission final attempted (\d+) written (\d+) backpressure (\d+) write_errors (\d+)", text
            ):
                self.outbox = tuple(map(int, match.groups()))

    @classmethod
    async def start(cls, binary, dataset, workers):
        connection = asyncio.get_running_loop().create_future()

        def accept(reader, writer):
            if connection.done():
                writer.close()
            else:
                connection.set_result((reader, writer))

        async with await asyncio.start_server(accept, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            proc = await asyncio.create_subprocess_exec(
                str(binary), "--stratum-adapter", "--dataset", str(dataset), "--node", f"127.0.0.1:{port}",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            worker = cls(proc)
            workers.append(worker)
            worker.reader, worker.writer = await asyncio.wait_for(connection, 6)
            if await asyncio.wait_for(read_miner(worker.reader), 2) != (1, b"\x01\x00\x0fneb-miner-metal"):
                raise RuntimeError("invalid worker greeting")
        return worker

    async def solve(self, job):
        hits = set()
        first_share = submit = None
        start = time.monotonic_ns()
        self.writer.write(job.wire)
        await self.writer.drain()
        async with asyncio.timeout(5):
            while True:
                kind, data = await read_miner(self.reader)
                elapsed = (time.monotonic_ns() - start) / 1_000_000
                self.count += 1
                if kind == 6:
                    ident, nonce = struct.unpack("<QI", data)
                    if ident != job.ident or nonce in hits:
                        raise RuntimeError("wrong job or duplicate share")
                    hits.add(nonce)
                    if first_share is None:
                        first_share = (nonce, elapsed)
                elif kind == 4:
                    ident, size, extra, stamp, nonce = struct.unpack("<QB8sII", data)
                    if (ident != job.ident or size != len(job.extranonce) or extra != job.extranonce
                            or stamp != job.time or submit is not None
                            or first_share is None or first_share[0] != nonce):
                        raise RuntimeError("Submit did not match the first verified share")
                    submit = (nonce, elapsed)
                elif kind == 8:
                    if struct.unpack("<Q", data) != (job.ident,) or submit is None:
                        raise RuntimeError("worker rolled without solving the current job")
                    break
                else:
                    raise RuntimeError("unexpected frame in solution replay")
        # Both miners are parked during independent CPU verification. Send the
        # accepted result only after verifying the nonce that stopped this unit.
        job.verify(submit[0])
        self.writer.write(frame(5, b"\x01\x00"))
        await self.writer.drain()
        return first_share[1], submit[1], submit[0], hits

    async def close(self, verify):
        if self.writer is not None:
            self.writer.close()
            with suppress(ConnectionError, TimeoutError):
                await asyncio.wait_for(self.writer.wait_closed(), 0.25)
        try:
            await asyncio.wait_for(self.process.wait(), 2)
        except TimeoutError:
            with suppress(ProcessLookupError):
                self.process.kill()
            await self.process.wait()
        await self.logs
        if verify:
            if (self.process.returncode != 1 or self.fault != (0, 0) or self.reasons
                    or self.outbox is None or self.outbox[:2] != (self.count, self.count) or self.outbox[-1] != 0):
                raise RuntimeError("worker reported a fallback, mismatch, or incomplete submission queue")


async def replay(args):
    seed = args.seed
    workers, rows = [], []
    completed = False
    try:
        async with asyncio.timeout(30):
            payout = args.payout_file.read_bytes().strip()
            if not payout:
                raise ValueError("the payout file is empty")
            prefix = hashlib.sha256(payout).digest()
            data = datasets(args.dataset)
            models = public_models()
            binaries = {"current": args.baseline, "candidate": args.candidate}
            peers = {name: await Worker.start(binary.resolve(), args.dataset.resolve(), workers)
                     for name, binary in binaries.items()}
            for slot in range(2):
                job = Job(slot + 1, seed, slot, models[slot]["A"], data[slot], prefix)
                for peer in peers.values():
                    await peer.solve(job)
            for visit in range(args.pairs):
                slots = (0, 1) if (visit + seed) % 2 == 0 else (1, 0)
                label = "BCA"[visit % 3] if seed % 2 == 0 else "CBA"[visit % 3]
                for slot in slots:
                    job = Job(3 + 2 * visit + slot, seed, slot, models[slot][label], data[slot], prefix)
                    order = ("current", "candidate") if (visit + slot + seed) % 2 == 0 else ("candidate", "current")
                    got = {arm: await peers[arm].solve(job) for arm in order}
                    base, candidate = got["current"], got["candidate"]
                    rows.append((seed, slot, visit + 1, label, order[0], base[0], candidate[0], base[1], candidate[1],
                                 len(base[3]), len(candidate[3]), int(base[2] == candidate[2]), int(base[3] == candidate[3])))
            completed = True
    finally:
        closing = await asyncio.gather(*(worker.close(completed) for worker in workers), return_exceptions=True)
        for result in closing:
            if isinstance(result, BaseException) and completed:
                raise result
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="baseline neb-miner-metal executable")
    parser.add_argument("--candidate", type=Path, required=True, help="candidate neb-miner-metal executable")
    parser.add_argument("--dataset", type=Path, required=True, help="pinned mainnet dataset file")
    parser.add_argument("--payout-file", type=Path, required=True, help="local deterministic job-prefix seed file")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=4, choices=range(2, 7))
    parser.add_argument("--output", type=Path, help="optional CSV file, created after a validated run")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("--output must name a new file")
    rows = asyncio.run(replay(args))
    if args.output is not None:
        with args.output.open("x", newline="") as out:
            result = csv.writer(out)
            result.writerow(["seed", "slot", "visit", "model", "first_arm", "current_first_share_ms",
                             "candidate_first_share_ms", "current_submit_ms", "candidate_submit_ms", "current_shares",
                             "candidate_shares", "first_nonce_equal", "share_set_equal"])
            result.writerows(rows)
    for slot in range(2):
        pairs = [row for row in rows if row[1] == slot]
        current = statistics.median(row[7] for row in pairs)
        candidate = statistics.median(row[8] for row in pairs)
        paired = statistics.median(row[8] / row[7] for row in pairs)
        print(f"slot={slot} pairs={len(pairs)} current_median_ms={current:.3f} candidate_median_ms={candidate:.3f} "
              f"paired_latency_change_pct={(paired - 1) * 100:.2f}", flush=True)


if __name__ == "__main__":
    main()
