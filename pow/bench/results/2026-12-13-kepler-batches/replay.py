"""Compare two triple-enabled releases using public jobs and a local Sky server."""
import asyncio
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

BASE = Path(__file__).resolve().parents[1] / "2026-12-13-combined-cache"
replay = runpy.run_path(str(BASE / "replay.py"))
bench = replay["bench"]
FIXTURES = ("trained-C", "rpc-23729", "recent")
ARMS = ("control", "candidate")


def order(fixture, block):
    return ARMS[::-1] if (FIXTURES.index(fixture) + block) % 2 else ARMS


def duration(fixture):
    return 20 if fixture == "recent" else 6


def jobs_for(fixture, block):
    return replay["packets"](fixture, block + 201, False)


def packet_hash(jobs):
    return hashlib.sha256(b"".join(jobs)).hexdigest()


async def measure(output, control, candidate, dataset, fixture):
    assert fixture in FIXTURES and replay["digest"](dataset) == replay["w"].DATASET_SHA256
    paths = dict(control=control, candidate=candidate)
    hashes = {k: replay["digest"](p) for k, p in paths.items()}
    assert hashes["control"] != hashes["candidate"]
    async with await asyncio.start_server(bench["replay"]["sky"], "127.0.0.1", 0) as sky:
        with output.open("x") as stream:
            for block in range(24):
                jobs = jobs_for(fixture, block)
                row = dict(block=block, fixture=fixture, hashes=hashes, order=order(fixture, block),
                           jobs=packet_hash(jobs))
                for arm in row["order"]:
                    replay["exclusive"]()
                    assert replay["digest"](paths[arm]) == hashes[arm]
                    visit = await bench["trial"](
                        paths[arm].resolve(), dataset, jobs, sky.sockets[0].getsockname()[1],
                        "triples", duration(fixture)
                    )
                    row[arm] = visit
                    print(fixture, block, arm, round(visit["tickets"] / visit["elapsed"] / 1e6, 3), flush=True)
                print(json.dumps(row), file=stream, flush=True)


def score(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert len(rows) == 24 and len({r["jobs"] for r in rows}) == 24
    fixture = rows[0]["fixture"]
    hashes = rows[0]["hashes"]
    assert hashes["control"] != hashes["candidate"]
    for i, row in enumerate(rows):
        assert row["block"] == i and row["fixture"] == fixture and row["hashes"] == hashes
        assert tuple(row["order"]) == order(fixture, i)
        assert row["jobs"] == packet_hash(jobs_for(fixture, i))
        for name in ARMS:
            v = row[name]
            assert v["elapsed"] >= duration(fixture) and v["sky_batches"] and v["audits"]
            assert v["screened"] > v["tickets"] > 0
            assert v["ready"] == 2 and v["triple_ready"] == int(fixture == "recent")
    a, b = ([math.log(r[k]["tickets"] / r[k]["elapsed"] / 1e6) for r in rows] for k in ARMS)
    change = [100 * math.expm1(x) for x in replay["interval"]([y - x for x, y in zip(a, b)])]
    speed = [math.exp(x) for x in replay["interval"](b)]
    print(fixture, "control MH/s", round(math.exp(sum(a) / len(a)), 3),
          "candidate MH/s and 95% CI", *(round(x, 3) for x in speed),
          "gain % and 95% CI", *(round(x, 3) for x in change))
    print("Queued at shutdown", *(sum(r[k]["unsent_at_close"] for r in rows) for k in ARMS))
    return fixture, hashes, change[1] > 0.5


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Requires assertions")
    if sys.argv[1] == "score":
        results = [score(Path(path)) for path in sys.argv[2:]]
        assert results and all(h == results[0][1] for _, h, _ in results)
        if sorted(f for f, _, _ in results) != sorted(FIXTURES):
            print("Partial result")
        raise SystemExit(0 if all(ok for _, _, ok in results) else 1)
    asyncio.run(measure(*map(Path, sys.argv[1:5]), sys.argv[5]))
