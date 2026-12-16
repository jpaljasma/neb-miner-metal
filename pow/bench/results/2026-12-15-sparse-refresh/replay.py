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
HOLDOUTS = ((17, 34), (25, 43))
ROLL = 2


def packets(models, step, i, difficulty=1 << 26):
    w.PUBLIC_SEED = (b"neb-tess-sparse-holdout-v1" if step in HOLDOUTS[0]
                     else b"neb-tess-adaptive-holdout-v1")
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


async def measure(output, models, control, candidate, dataset, step, count, seconds):
    assert r["digest"](dataset) == w.DATASET_SHA256
    paths = dict(control=control.resolve(), candidate=candidate.resolve())
    hashes = {k: r["digest"](p) for k, p in paths.items()}
    assert hashes["control"] != hashes["candidate"]
    async with await asyncio.start_server(bench["replay"]["sky"], "127.0.0.1", 0) as sky:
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
                    visit = await bench["trial"](paths[arm], dataset.resolve(), jobs, sky.sockets[0].getsockname()[1],
                                                 "triples", seconds, timeline)
                    row[arm] = dict(**visit, timeline=timeline)
                    print(step, i, arm, round(visit["tickets"]/visit["elapsed"]/1e6, 3),
                          visit["rolls"], [p for p in timeline if "tickets" not in p], flush=True)
                print(json.dumps(row), file=stream, flush=True)

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    asyncio.run(measure(*map(Path, sys.argv[1:6]), *map(int, sys.argv[6:])))
