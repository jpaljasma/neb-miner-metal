"""Matched public whole-worker holdouts for dense Kepler recovery on M1 Max."""
import asyncio
import inspect
import json
from pathlib import Path
import runpy
import sys

base = Path(__file__).resolve().parents[1]
worker = runpy.run_path(str(base / "2026-12-13-kepler-batches/replay.py"))
bench = worker["bench"]
replay = worker["replay"]
w = replay["w"]
w.PUBLIC_SEED = b"neb-adaptive-recovery-confirmation-v1"
fixtures = ("rpc-23729", "hf-15899")
arms = ("control", "candidate")
pairs = 24
threshold = 0.25

# Preserve the prior harness's checks. Add one field from its private log
# before returning. Neither the log nor process identifiers are persisted.
trial = bench["trial"]
source = inspect.getsource(trial)
assert source.count("triple_ready=log.count") == 1
source = source.replace("triple_ready=log.count", 'recovery=log.count("Metal Kepler recovery ready"), triple_ready=log.count')
scope = dict(trial.__globals__)
exec(source, scope)
trial = scope["trial"]


def packet(fixture, block):
    assert fixture in fixtures
    w.fixture_models = (bench["replay"]["discovery_models"] if fixture == "hf-15899"
                        else replay["original_models"])
    return list(w.job_packets(fixture, "sparse", block, b"independent-v1"))


def metadata(fixture, block, hashes):
    order = arms if (block + fixtures.index(fixture)) % 2 else arms[::-1]
    return dict(fixture=fixture, block=block, hashes=hashes, order=list(order),
                jobs=worker["packet_hash"](packet(fixture, block)))


def validate(rows, fixture, hashes):
    assert hashes["control"] != hashes["candidate"]
    assert len(rows) <= pairs and len({row["jobs"] for row in rows}) == len(rows)
    for index, row in enumerate(rows):
        for key, value in metadata(fixture, index, hashes).items():
            assert row[key] == value
        for arm in arms:
            v = row[arm]
            assert v["elapsed"] >= 6 and v["audits"] and v["sky_batches"]
            assert v["screened"] > v["tickets"] > 0 and v["ready"] == 2 and v["triple_ready"] == 0
            assert v["recovery"] == int(arm == "candidate")


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


async def measure(path, control, candidate, dataset, fixture):
    assert replay["digest"](dataset) == w.DATASET_SHA256
    binaries = dict(control=control, candidate=candidate)
    hashes = {a: replay["digest"](p) for a, p in binaries.items()}
    rows = load(path)
    validate(rows, fixture, hashes)
    async with await asyncio.start_server(bench["replay"]["sky"], "127.0.0.1", 0) as sky:
        with path.open("a") as out:
            for block in range(len(rows), pairs):
                row = metadata(fixture, block, hashes)
                jobs = packet(fixture, block)
                for arm in row["order"]:
                    replay["exclusive"]()
                    assert replay["digest"](binaries[arm]) == hashes[arm]
                    v = await trial(binaries[arm].resolve(), dataset, jobs, sky.sockets[0].getsockname()[1],
                                    "triples", 6)
                    assert v["recovery"] == int(arm == "candidate")
                    row[arm] = v
                    print(fixture, block, arm, round(v["tickets"] / v["elapsed"] / 1e6, 3), flush=True)
                print(json.dumps(row), file=out, flush=True)


def score(path):
    import math
    import statistics
    rows = load(path)
    assert len(rows) == pairs
    fixture = rows[0]["fixture"]
    validate(rows, fixture, rows[0]["hashes"])
    rates = {}
    for a in arms:
        visits = [r[a] for r in rows]
        rates[a] = [v["tickets"] / v["elapsed"] / 1e6 for v in visits]
        print(fixture, a, "MH/s", round(statistics.geometric_mean(rates[a]), 3),
              "eligibility %", round(100 * statistics.geometric_mean(v["tickets"]/v["screened"] for v in visits), 4),
              "Sky batches", sum(v["sky_batches"] for v in visits), "audits", sum(v["audits"] for v in visits),
              "queued at close", sum(v["unsent_at_close"] for v in visits))
    ratios = [math.log(y / x) for x, y in zip(rates["control"], rates["candidate"])]
    gain, lower, upper = (100 * math.expm1(x) for x in replay["interval"](ratios))
    print("wins", sum(x > 0 for x in ratios), "gain % and two-sided 95% CI", *(round(x, 3) for x in (gain, lower, upper)))
    return lower > threshold


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Requires assertions")
    if sys.argv[1] == "score":
        sys.exit(0 if score(Path(sys.argv[2])) else 8)
    try:
        asyncio.run(measure(*map(Path, sys.argv[1:5]), sys.argv[5]))
    except AssertionError as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        if tb.tb_frame.f_code is trial.__code__ and source.splitlines()[tb.tb_lineno-1].strip() == 'assert "submission sample" not in log':
            print("Incomplete pair, submission sample during visit", flush=True)
            sys.exit(21)
        raise
