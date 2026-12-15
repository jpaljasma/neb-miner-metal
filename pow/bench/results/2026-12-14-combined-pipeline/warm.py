"""Alternate complete warm headers on two idle-until-fed workers, one GPU submission stream at a time."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import struct
import sys
import time

bench = Path("pow/bench/results/2026-12-13-kepler-batches/replay.py")
replay = runpy.run_path(str(bench))["replay"]
w = replay["w"]
ARMS = ("control", "candidate")
WARMUP = 3
BLOCKS = 24


@asynccontextmanager
async def worker(path, dataset):
    connection = asyncio.get_running_loop().create_future()
    async with await asyncio.start_server(lambda r, t: connection.set_result((r, t)), "127.0.0.1", 0) as server:
        proc = await asyncio.create_subprocess_exec(
            path, "--stratum-adapter", "--dataset", dataset,
            "--node", f"127.0.0.1:{server.sockets[0].getsockname()[1]}",
            env=dict(os.environ, NEB_COMBINED_PAIRS="1", NEB_CACHE_EXPERIMENT="triples"),
            stderr=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
        )
        ready = asyncio.Event()

        async def read_log():
            data = bytearray()
            async for line in proc.stderr:
                data.extend(line)
                if b"Metal TESS triple table ready" in line:
                    ready.set()
            return data.decode()

        log = asyncio.create_task(read_log())
        try:
            reader, writer = await asyncio.wait_for(connection, 15)
            assert await w.read_frame(reader) == (1, w.HELLO)
            yield reader, writer, ready
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(proc.wait(), 5)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            text = await log
    assert ready.is_set() and text.count("Metal combined table ready") == 2
    assert "disabled:" not in text and "Metal combined pair audit passed" in text
    assert "combined digest inputs use Metal" in text
    done, screened, _ = map(int, w.FINAL_WORK.search(text).groups())
    assert screened == (WARMUP + BLOCKS) * 2**32
    assert tuple(map(int, w.FINAL_ATTEMPTS.search(text).groups())) == (done, 0, 0)
    sent, written, pressure, errors = map(int, w.SUBMISSION_FINAL.search(text).groups())
    assert sent == written and not (pressure or errors)


async def visit(connection, serial, packet):
    reader, writer, ready = connection
    assert serial <= WARMUP or ready.is_set()
    start = time.monotonic()
    writer.write(packet)
    await writer.drain()
    hits = []
    while True:
        kind, payload = await w.read_frame(reader)
        if kind == 8:
            assert payload == struct.pack("<Q", serial)
            break
        assert kind == 6
        job, nonce = w.PAIR.unpack(payload)
        assert job == serial
        hits.append(nonce)
    elapsed = time.monotonic() - start
    assert hits == sorted(set(hits))
    return elapsed, hits


async def run(control, candidate, dataset, out):
    replay["exclusive"]()
    assert replay["digest"](dataset) == w.DATASET_SHA256
    hashes = {arm: replay["digest"](exe) for arm, exe in zip(ARMS, (control, candidate))}
    assert hashes["control"] != hashes["candidate"]
    w.REGIMES["sparse"] = (1 << 31, 0xA7800000)
    jobs = replay["packets"]("recent", 197, False)
    rows = []
    async with AsyncExitStack() as stack:
        connections = {}
        for arm, path in zip(ARMS, (control, candidate)):
            con = await stack.enter_async_context(worker(path.resolve(), dataset.resolve()))
            connections[arm] = con
            for i in range(WARMUP):
                await visit(con, i + 1, jobs[i])
        for block in range(BLOCKS):
            i = WARMUP + block
            order = ARMS[::-1] if block % 2 else ARMS
            row = dict(job=i+1, order=order, packet=hashlib.sha256(jobs[i]).hexdigest(), hashes=hashes)
            for arm in order:
                elapsed, hits = await visit(connections[arm], i + 1, jobs[i])
                row[arm] = elapsed
                if "hits" in row:
                    assert row["hits"] == hits
                row["hits"] = hits
            rows.append(row)
            print(i+1, row["control"], row["candidate"], len(hits), flush=True)
    with out.open("x") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    gain = replay["interval"]([math.log(r["control"] / r["candidate"]) for r in rows])
    print("gain % and 95% CI", *(round(100*math.expm1(v), 3) for v in gain))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    asyncio.run(run(*map(Path, sys.argv[1:])))
