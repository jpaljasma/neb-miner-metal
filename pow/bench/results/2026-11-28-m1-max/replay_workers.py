"""Time one production worker against trained model weights over a loopback work service."""
import argparse
import asyncio
import csv
import hashlib
import json
import re
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tools"))
from test_metal_stratum import frame, job_frame, read_miner


def workload(fixture, slot):
    label = ("Kepler", "TESS")[slot]
    with (HERE / "fixtures.csv").open() as stream:
        row = next(r for r in csv.DictReader(stream) if (r["fixture"], r["slot"]) == (fixture, label))
    packed = (HERE / "fixtures" / row["file"]).read_bytes()
    if hashlib.sha256(packed).hexdigest() != row["file_sha256"]:
        raise ValueError("model file checksum mismatch")
    model = frame(7, bytes([slot]) + bytes.fromhex(row["model_hash"]) + packed)
    runs = [json.loads(line) for line in (HERE / "workers.jsonl").read_text().splitlines()]
    seed = next(r["seed"] for r in runs if (r["model"], r["slot"]) == (fixture, slot))
    # New synthetic job headers for public reruns.
    prefix = hashlib.sha256(b"NEB public trained-job replay").hexdigest()
    template = ["replay", "01" * 32, prefix, "", [], "00000001", "a7800000", "00000001",
                True, int(row["height"]), row["model_hash"], slot, "00000001", "02" * 32, "00000060"]

    def job(sequence):
        return job_frame(sequence, template, struct.pack("<II", seed, sequence), 8, 100_000_000)

    return model, job


async def run(args):
    slot = ("Kepler", "TESS").index(args.slot)
    cpu = args.backend == "cpu"
    model, job = workload(args.fixture, slot)
    connected = asyncio.get_running_loop().create_future()
    samples = asyncio.Queue()
    faults = []
    modes = []
    cpu_table = False
    final_ok = False

    def accept(reader, writer):
        if connected.done():
            writer.close()
        else:
            connected.set_result((reader, writer))

    async def read_status(stream):
        nonlocal cpu_table, final_ok
        while raw := await stream.readline():
            line = raw.decode(errors="replace").strip()
            if any(s in line for s in ("switched off", "switching to the fallback scanner", "device failed")):
                faults.append(line)
            if cpu:
                cpu_table |= "10 threads, engine table" in line
                match = re.match(r"\s*\d+s\s+(\d+) attempts/s\s+shares", line)
                if match:
                    samples.put_nowait((time.monotonic(), int(match[1]), None))
            else:
                if line.startswith(f"active scanner slot {slot} "):
                    modes.append(line.split()[-1])
                match = re.fullmatch(rf"slot sample {slot} evaluated (\d+) screened (\d+) work_ns \d+", line)
                if match:
                    samples.put_nowait((time.monotonic(), int(match[1]), int(match[2])))
                if line.startswith("final attempts "):
                    final_ok = line.endswith("mismatches 0, fallbacks 0")

    async with await asyncio.start_server(accept, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        options = ["--plain", "--engine", "table", "--threads", "10"] if cpu else ["--stratum-adapter"]
        proc = await asyncio.create_subprocess_exec(str(args.miner.resolve()), *options, "--dataset",
            str(args.dataset.resolve()), "--node", f"127.0.0.1:{port}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        tasks = [asyncio.create_task(read_status(s)) for s in (proc.stdout, proc.stderr)]
        writer = None
        try:
            reader, writer = await asyncio.wait_for(connected, 10)
            kind, _ = await read_miner(reader)
            if kind != 1:
                raise ValueError("expected work-service hello")

            async def read_shares():
                while True:
                    kind, _ = await read_miner(reader)
                    if kind != 6:
                        raise ValueError(f"unexpected miner frame {kind}")

            peer = asyncio.create_task(read_shares())
            tasks.append(peer)
            writer.write(model)

            async def epoch(first):
                start = time.monotonic()
                for offset in range(5):
                    if offset:
                        await asyncio.sleep(max(0, start + offset - time.monotonic()))
                    if peer.done():
                        peer.result()
                    writer.write(job(first + offset))
                    await writer.drain()
                return await asyncio.wait_for(samples.get(), 3)

            await epoch(1)
            previous = await epoch(6)
            total = seconds = 0.0
            for first in (100, 105, 110):
                current = await epoch(first)
                elapsed = current[0] - previous[0]
                if not 4.7 < elapsed < 5.4:
                    raise RuntimeError("status interval outside the measurement window")
                completed = current[1] * elapsed if cpu else current[1] - previous[1]
                if completed <= 0 or (not cpu and completed > current[2] - previous[2]):
                    raise RuntimeError("invalid completed-ticket count")
                total += completed
                seconds += elapsed
                previous = current
            if peer.done():
                peer.result()
            writer.close()
            await asyncio.wait_for(proc.wait(), 7)
            await asyncio.gather(*tasks[:2])
            valid = cpu_table if cpu else final_ok and modes and modes[-1] == "selective"
            if proc.returncode != 1 or faults or not valid:
                raise RuntimeError("worker failed its engine, verification or disconnect check")
            print(f"{args.backend} {args.slot} {args.fixture}: {total / seconds:,.0f} tickets/s in {seconds:.3f}s")
        finally:
            if writer:
                writer.close()
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "metal"))
    parser.add_argument("miner", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("fixture", choices=("A", "B", "C"))
    parser.add_argument("slot", choices=("Kepler", "TESS"))
    asyncio.run(run(parser.parse_args()))
