"""Recreate the public jobs, run exclusive local trials or score archived samples."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import runpy
from statistics import geometric_mean, mean, stdev

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
worker = runpy.run_path(str(BASE / "2026-12-13-kepler-batches/replay.py"))
replay = worker["replay"]
w = replay["w"]
# XOR masks for the last 64 four-bit weights in the public Recent Kepler model.
MASKS = {
    "k10-6224": "0200006000603200000006000760000005000060100000500000000100001000",
    "k82-6209": "0010007013000507300000020001701100000500002000000003073020200002",
    "k27-6483": "30250000001032020000001301006321070007020000d1007300003100020002",
}
NAMES = ("control", "candidate", "gpu")
ORDERS = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1], [1, 0, 2], [0, 1, 2], [2, 1, 0]]
HOLDOUTS = ("k82-6209", "k27-6483")


def packets(fixture, block, tag):
    w.PUBLIC_SEED = b"neb-floor-55b-" + tag.encode()
    w.REGIMES["sparse"] = (1 << 24, 0xA7800000)
    models = replay["recent_models"]("recent")
    if fixture != "recent":
        packed = (BASE / "2026-12-13-combined-pairs/recent/slot-0.bin").read_bytes()
        mask = bytes.fromhex(MASKS[fixture])
        raw = packed[:-32] + bytes(x ^ y for x, y in zip(packed[-32:], mask, strict=True))
        digest = w.blake3_full(b"neb-model-weights" + raw)
        models[0] = (w.frame(7, bytes([0]) + digest + raw), digest)
    w.fixture_models = lambda _: models
    w.HEIGHT = 36530
    return list(w.job_packets(fixture, "sparse", block, b"factorial"))


def transition(fixture, block):
    first = packets("recent", block, "qualification-v1")
    later = packets(fixture, block, "qualification-v1")
    # Move both new model frames to the first roll. Preserve the serial numbers.
    later[1] = later[0][:-len(later[1])] + later[1]
    later[0] = first[0]
    return later


def grid():
    for block in range(4):
        order = [arm ^ (block // 2 * 3) for arm in (0, 7, 2, 5, 3, 4, 1, 6)]
        fixtures = ["k10-6224", "recent"]
        if block % 2:
            order.reverse()
            fixtures.reverse()
        for fixture in fixtures:
            jobs = packets(fixture, block, "discovery")
            for arm in order:
                yield fixture, block, arm, jobs


async def run(args):
    trial = runpy.run_path(str(args.replay))["trial"]
    dataset = args.dataset.resolve()
    assert replay["digest"](dataset) == w.DATASET_SHA256
    paths = [p.resolve() for p in args.binaries]
    hashes = list(map(replay["digest"], paths))
    assert len(set(hashes)) == len(paths)
    args.out.mkdir(parents=True, exist_ok=True)

    async def visit(index, jobs, seconds):
        replay["exclusive"]()
        assert replay["digest"](paths[index]) == hashes[index]
        timeline = []
        result = await trial(paths[index], dataset, jobs, None, "triples", seconds, timeline)
        return dict(**result, timeline=timeline)

    if len(paths) == 1:
        with (args.out / "factorial.jsonl").open("x") as output:
            for fixture, block, arm, jobs in grid():
                os.environ["FLOOR_ARM"] = str(arm)
                result = await visit(0, jobs, 6)
                row = dict(fixture=fixture, block=block, arm=arm, sha=hashes[0],
                           jobs=worker["packet_hash"](jobs), **result)
                print(json.dumps(row), file=output, flush=True)
    elif len(paths) == 3:
        os.environ.pop("NEB_CROSSOVER_EPOCH", None)
        for fixture in HOLDOUTS:
            with (args.out / f"gate-{fixture}.jsonl").open("x") as output:
                for block, order in enumerate(ORDERS):
                    jobs = transition(fixture, block)
                    row = dict(fixture=fixture, block=block, order=order, hashes=hashes,
                               jobs=worker["packet_hash"](jobs))
                    for index in order:
                        row[NAMES[index]] = await visit(index, jobs, 10)
                    print(json.dumps(row), file=output, flush=True)
    else:
        raise ValueError("Supply either the grid binary or control, candidate and GPU-only")


def rate(visit):
    return visit["tickets"] / visit["elapsed"] / 1e6


def interval(logs):
    critical = {4: 3.182446, 8: 2.364624252}[len(logs)]
    delta = critical * stdev(logs) / math.sqrt(len(logs))
    return tuple(100 * math.expm1(mean(logs) + d) for d in (0, -delta, delta))


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score_grid(path):
    rows = load(path)
    assert len({v["sha"] for v in rows}) == 1
    for v, (fixture, block, arm, jobs) in zip(rows, grid(), strict=True):
        assert (v["fixture"], v["block"], v["arm"]) == (fixture, block, arm)
        assert v["jobs"] == worker["packet_hash"](jobs)
        assert v["elapsed"] >= 6 and not v["sky_batches"]
        fast = fixture == "recent" or bool(arm & 1)
        assert fast == (v["screened"] > v["tickets"]) == bool(v["audits"])
        if fast and arm & 2:
            assert v["cpu_on"] + v["cpu_off"] > 0
    for fixture in ("k10-6224", "recent"):
        values = {(v["block"], v["arm"]): rate(v) for v in rows if v["fixture"] == fixture}
        for arm in range(8):
            print(fixture, arm, "%.3f MH/s" % geometric_mean(values[b, arm] for b in range(4)))
        for bit in (1, 2, 4):
            # On the dense fixture, only the expanded path reaches either other factor.
            arms = [a for a in range(8) if not a & bit and (fixture == "recent" or bit == 1 or a & 1)]
            logs = [mean(math.log(values[b, a | bit] / values[b, a]) for a in arms) for b in range(4)]
            print(fixture, "effect", bit, "%+.3f%% [%+.3f, %+.3f]" % interval(logs))


def score_holdouts(directory):
    passed = True
    hashes = set()
    for fixture in HOLDOUTS:
        rows = load(directory / f"gate-{fixture}.jsonl")
        assert len(rows) == len(ORDERS)
        for block, row in enumerate(rows):
            assert row["order"] == ORDERS[block] and row["block"] == block and row["fixture"] == fixture
            assert row["jobs"] == worker["packet_hash"](transition(fixture, block))
            hashes.add(tuple(row["hashes"]))
            assert len(set(row["hashes"])) == 3
            for arm in NAMES:
                v = row[arm]
                assert v["elapsed"] >= 10 and not v["sky_batches"] and v["audits"] > 0
                assert v["rolls"] >= 1 and v["screened"] > v["tickets"] > 0
                assert v["triple_ready"] == 1 and v["ready"] == 2 + (arm == "candidate")
        for arm in NAMES:
            visits = [row[arm] for row in rows]
            print(fixture, arm, "%.4f MH/s" % geometric_mean(map(rate, visits)),
                  "audits", sum(v["audits"] for v in visits),
                  "queued at close", sum(v["unsent_at_close"] for v in visits))
        for control in ("control", "gpu"):
            logs = [math.log(rate(row["candidate"]) / rate(row[control])) for row in rows]
            gain = interval(logs)
            print(fixture, "vs", control, "%+.3f%% [%+.3f, %+.3f]" % gain, "wins", sum(x > 0 for x in logs))
            passed &= gain[1] > 0.25
    assert len(hashes) == 1
    return passed


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("binaries", nargs="*", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.binaries:
        if not all((args.out, args.dataset, args.replay)):
            parser.error("A run needs --out, --dataset and --replay")
        asyncio.run(run(args))
    root = args.out or HERE
    if not args.binaries or len(args.binaries) == 1:
        score_grid(root / "factorial.jsonl")
    if not args.binaries or len(args.binaries) == 3:
        raise SystemExit(0 if score_holdouts(root) else 1)
