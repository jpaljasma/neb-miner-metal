"""Two successive public TESS models on one persistent combined worker."""
import asyncio
import json
import math
from pathlib import Path
import runpy
import sys

BASE = Path("pow/bench/results")
worker = runpy.run_path(str(BASE / "2026-12-13-kepler-batches/replay.py"))
r, bench = worker["replay"], worker["bench"]
w = r["w"]
ARMS = ("control", "candidate")
HOLDOUTS = (25, 43)
ROLL = 2


def packets(models, step, i, difficulty=1 << 26):
    w.PUBLIC_SEED = b"neb-cpu-shared-holdout-v1"
    w.REGIMES["sparse"] = (difficulty, 0xA7800000)
    kepler = r["recent_models"]("recent")[0]
    rolls = 3 if (step, i) == (10, 0) else ROLL  # Original pilot used three complete headers.
    jobs = []
    for offset in (0, 1):
        w.HEIGHT = 36530 + offset
        raw = (models / f"step-{step-1+offset}.bin").read_bytes()
        digest = w.blake3_full(b"neb-model-weights" + raw)
        tess = (w.frame(7, bytes([1]) + digest + raw), digest)
        w.fixture_models = lambda _: [kepler, tess]
        seq = list(w.job_packets(f"change-{step}", "sparse", i, b"delta"))
        if offset == 0:
            jobs = seq[:rolls]
        else:
            seq[rolls] = kepler[0] + tess[0] + seq[rolls]
            jobs.extend(seq[rolls:])
    return jobs


import os, struct, time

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
    assert not (miss or fallback or pressure or errors) and sky == 0 and "sky batch received" not in log and 0 <= written <= sent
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


async def measure(output, models, control, candidate, dataset, step, count, seconds):
    assert r["digest"](dataset) == w.DATASET_SHA256
    paths = dict(control=control.resolve(), candidate=candidate.resolve())
    hashes = {k: r["digest"](p) for k, p in paths.items()}
    assert hashes["control"] != hashes["candidate"]
    rows = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    assert all(row["hashes"] == hashes and row["step"] == step for row in rows)
    with output.open("a") as stream:
        for i in range(len(rows), count):
            jobs = packets(models, step, i)
            order = ARMS[::-1] if (step + i) % 2 else ARMS
            row = dict(block=i, step=step, hashes=hashes, order=order, jobs=worker["packet_hash"](jobs))
            for arm in order:
                r["exclusive"]()
                assert r["digest"](paths[arm]) == hashes[arm]
                timeline = []
                visit = await trial(paths[arm], dataset.resolve(), jobs, None,
                                             "triples", seconds, timeline)
                row[arm] = dict(**visit, timeline=timeline)
                print(step, i, arm, round(visit["tickets"]/visit["elapsed"]/1e6, 3),
                      visit["rolls"], [p for p in timeline if "tickets" not in p], flush=True)
            print(json.dumps(row), file=stream, flush=True)

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    asyncio.run(measure(*map(Path, sys.argv[1:6]), *map(int, sys.argv[6:])))
