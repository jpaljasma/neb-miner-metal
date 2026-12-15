"""Compare completed combined tickets over equal wall time, including setup and rolls."""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import struct
import sys
import time

base = Path(__file__).resolve().parents[1]
replay = runpy.run_path(str(base / "2026-12-13-matrix-inputs/replay.py"))
w = replay["worker"]
w.JOB_COUNT = 32
w.REGIMES["sparse"] = (1048576, 0xA7800000)
seconds = 6.0


async def trial(binary, dataset, packets, port, experiment=None, duration=None, timeline=None):
    paired = experiment is not None or binary.name == "pair"
    duration = seconds if duration is None else duration
    loop = asyncio.get_running_loop()
    connected = loop.create_future()
    async with await asyncio.start_server(lambda r, t: connected.set_result((r, t)), "127.0.0.1", 0) as server:
        env = dict(os.environ, NEB_COMBINED_PAIRS=str(int(paired)), NEB_CACHE_EXPERIMENT=experiment or "")
        proc = await asyncio.create_subprocess_exec(
            binary, "--stratum-adapter", "--dataset", dataset,
            "--node", f"127.0.0.1:{server.sockets[0].getsockname()[1]}",
            "--sky", f"http://127.0.0.1:{port}", "--sky-threads", "4",
            env=env, stderr=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
        )
        async def read_log():
            if timeline is None:
                return await proc.stderr.read()
            log = bytearray()
            async for line in proc.stderr:
                log.extend(line)
                if line.startswith(b"slot sample 2 evaluated "):
                    fields = line.split()
                    timeline.append(dict(at=time.monotonic(), tickets=int(fields[4]), screened=int(fields[6])))
                elif line.startswith((b"Metal TESS triple table ready", b"Metal combined table ready")):
                    timeline.append(dict(at=time.monotonic(), ready=line.decode().strip()))
                elif line.startswith((b"Metal TESS hidden refresh complete", b"Metal TESS triple cache:")):
                    timeline.append(dict(at=time.monotonic(), cache=line.decode().strip()))
            return log

        err = asyncio.create_task(read_log())
        try:
            reader, writer = await asyncio.wait_for(connected, 10)
            assert await w.read_frame(reader) == (1, w.HELLO)
            shares = set()
            serial = 1
            start = time.monotonic()
            writer.write(packets[0])
            await writer.drain()
            try:
                async with asyncio.timeout_at(loop.time() + duration):
                    while True:
                        kind, payload = await w.read_frame(reader)
                        if kind == 6:
                            job, nonce = w.PAIR.unpack(payload)
                            assert job == serial and (job, nonce) not in shares
                            shares.add((job, nonce))
                        elif kind == 8:
                            assert struct.unpack("<Q", payload) == (serial,)
                            writer.write(packets[serial])
                            await writer.drain()
                            serial += 1
                        else:
                            raise ValueError(kind)
            except TimeoutError:
                pass
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(proc.wait(), 5)
            elapsed = time.monotonic() - start
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            log = (await err).decode(errors="replace")

    if timeline is not None:
        for point in timeline:
            point["at"] -= start
    if "disabled:" in log or "final attempts" not in log:
        raise RuntimeError(log[-1500:])
    done, miss, fallback = map(int, w.FINAL_ATTEMPTS.search(log).groups())
    evaluated, screened, work = map(int, w.FINAL_WORK.search(log).groups())
    sent, written, pressure, errors = map(int, w.SUBMISSION_FINAL.search(log).groups())
    sky = log.count("sky result accepted 8 curves")
    # Closing the socket can interrupt the last dispatch. Keep that difference
    # visible and require a clean submission queue during the active visit.
    assert done == evaluated and evaluated > 0 and screened >= done
    assert not (miss or fallback or pressure or errors) and sky and 0 <= written <= sent
    assert "submission sample" not in log
    assert "combined digest inputs use Metal" in log and "active scanner slot 2 combined" in log
    if paired:
        assert "Metal combined pair audit passed" in log and screened > done
    else:
        assert screened == done
    if experiment and experiment != "control":
        assert f"Metal cache variant {experiment} enabled" in log
    return dict(
        triple_ready=log.count("Metal TESS triple table ready"),
        unsent_at_close=sent-written, tickets=done, screened=screened, work_ns=work,
        elapsed=elapsed, sky_batches=sky, shares=len(shares), rolls=serial-1,
        ready=log.count("Metal combined table ready"), audits=log.count("Metal combined pair audit passed"),
    )


async def main(binaries, dataset, out, fixture, first, count):
    with dataset.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == w.DATASET_SHA256
    if fixture == "hf-15899":
        w.fixture_models = replay["discovery_models"]
    async with await asyncio.start_server(replay["sky"], "127.0.0.1", 0) as sky:
        with out.open("x") as f:
            for i in range(first, first + count):
                packets = list(w.job_packets(fixture, "sparse", i, b"NEB-lookup-recovery-1"))
                order = ["stock", "pair"]
                if (i - 1 + (fixture == "rpc-23729")) % 2:
                    order.reverse()
                row = dict(block=i, fixture=fixture, order=order,
                           packet_sha256=hashlib.sha256(b"".join(packets)).hexdigest())
                for arm in order:
                    row[arm] = await trial(binaries / arm, dataset, packets, sky.sockets[0].getsockname()[1])
                print(json.dumps(row), file=f, flush=True)
                print(i, fixture, *(round(row[a]["tickets"] / row[a]["elapsed"]) for a in order), flush=True)


def score(paths):
    rows = [json.loads(line) for path in paths for line in Path(path).read_text().splitlines()]
    if len(rows) != 48:
        raise ValueError("Expected 48 paired blocks")
    for name in w.FIXTURES:
        group = sorted((r for r in rows if r["fixture"] == name), key=lambda r: r["block"])
        assert [r["block"] for r in group] == list(range(1, 25))
        assert len({r["packet_sha256"] for r in group}) == 24
        for i, row in enumerate(group):
            order = ["stock", "pair"]
            if (i + w.FIXTURES.index(name)) % 2:
                order.reverse()
            assert row["order"] == order
            for arm in order:
                run = row[arm]
                assert run["sky_batches"] > 0 and run["tickets"] > 0 and run["elapsed"] >= seconds
                assert run["screened"] >= run["tickets"]
                assert (run["screened"] > run["tickets"]) == (arm == "pair")
            assert row["pair"]["audits"] > 0

        control, candidate = [
            [math.log(r[arm]["tickets"] / r[arm]["elapsed"]) for r in group]
            for arm in ("stock", "pair")
        ]
        diff = [b - a for a, b in zip(control, candidate)]
        mu = statistics.mean(diff)
        margin = 2.06865761 * statistics.stdev(diff) / math.sqrt(24)
        grouped = [statistics.mean(pair) for pair in zip(diff[::2], diff[1::2])]
        lower = mu - 2.20098516 * statistics.stdev(grouped) / math.sqrt(12)
        print(name, *[round(math.exp(statistics.mean(g))) for g in (control, candidate)],
              *[round(100 * math.expm1(mu + d), 2) for d in (0, -margin, margin)])
        print("Grouped lower bound", round(100 * math.expm1(lower), 2))
        if math.expm1(mu - margin) <= 0.005:
            raise SystemExit("Holdout missed the +0.5% lower-bound gate")


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(sys.argv[2:])
    else:
        asyncio.run(main(*map(Path, sys.argv[1:4]), sys.argv[4], *map(int, sys.argv[5:7])))
