"""Check complete public headers with the live worker already safely paused."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import runpy
import struct
import sys

support = runpy.run_path(str(Path(__file__).with_name("replay.py")))
replay = support["replay"]
w = support["w"]


async def check(binary, dataset, jobs, recent, recovery):
    replay["exclusive"]()
    connected = asyncio.get_running_loop().create_future()
    async with await asyncio.start_server(lambda r, t: connected.set_result((r, t)), "127.0.0.1", 0) as server:
        proc = await asyncio.create_subprocess_exec(
            binary, "--stratum-adapter", "--dataset", dataset, "--node", f"127.0.0.1:{server.sockets[0].getsockname()[1]}",
            env=dict(os.environ, NEB_COMBINED_PAIRS="1", NEB_CACHE_EXPERIMENT="triples"),
            stderr=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
        )
        ready = asyncio.Event()

        async def read_log():
            log = bytearray()
            pairs = 0
            async for line in proc.stderr:
                log.extend(line)
                if b"Metal combined table ready" in line:
                    pairs += 1
                if recent:
                    if b"Metal TESS triple table ready" in line:
                        ready.set()
                elif recovery:
                    if b"Metal Kepler recovery ready" in line:
                        ready.set()
                elif pairs == 2:
                    ready.set()
            return log.decode()

        stderr = asyncio.create_task(read_log())
        completed = []
        try:
            reader, writer = await asyncio.wait_for(connected, 10)
            assert await w.read_frame(reader) == (1, w.HELLO)
            start = 4 if recent else 2
            for serial in range(1, start + 2):
                if serial >= start:
                    assert ready.is_set()
                writer.write(jobs[serial-1])
                await writer.drain()
                hits = []
                while True:
                    kind, data = await w.read_frame(reader)
                    if kind == 8:
                        assert struct.unpack("<Q", data) == (serial,)
                        break
                    assert kind == 6
                    job, nonce = w.PAIR.unpack(data)
                    assert job == serial
                    hits.append(nonce)
                if serial >= start:
                    assert hits and hits == sorted(set(hits))
                    completed.append(hits)
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(proc.wait(), 5)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            out = await stderr
    sent, written, pressure, errors = map(int, w.SUBMISSION_FINAL.search(out).groups())
    assert sent == written and not pressure and not errors
    assert tuple(map(int, w.FINAL_ATTEMPTS.search(out).groups()))[1:] == (0, 0)
    assert "disabled:" not in out and out.count("Metal combined table ready") == 2
    assert out.count("Metal Kepler recovery ready") == int(recovery)
    assert "Metal Kepler recovery unavailable" not in out
    return completed


def digests(headers):
    return [dict(count=len(h), sha256=hashlib.sha256(b"".join(struct.pack("<I", i) for i in h)).hexdigest())
            for h in headers]


async def main(control, candidate, dataset):
    assert replay["digest"](dataset) == w.DATASET_SHA256
    for name in ("trained-C", "recent", *support["fixtures"]):
        active = name in support["fixtures"]
        jobs = support["packet"](name, 71) if active else replay["packets"](name, 71, True)
        async with asyncio.timeout(120):
            a = await check(control, dataset, jobs, name == "recent", False)
            b = await check(candidate, dataset, jobs, name == "recent", active)
        if active:
            assert all(set(x) < set(y) for x, y in zip(a, b))
        else:
            assert a == b
        print(json.dumps(dict(fixture=name, active=active, control=digests(a), candidate=digests(b))), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Requires assertions")
    asyncio.run(main(*(Path(p).resolve() for p in sys.argv[1:])))
