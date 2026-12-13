"""Exclusive replay for the combined cache experiment. No pool connections or pause control."""
import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import runpy
import statistics
import subprocess

BASE = Path(__file__).resolve().parents[1] / "2026-12-13-combined-pairs"
bench = runpy.run_path(str(BASE / "worker.py"))
w = bench["w"]
w.JOB_COUNT = 128
FIXTURES = (*w.FIXTURES, "recent")
ARMS = ("control", "overlap", "indirect", "both", "triples")
original_models, height = w.fixture_models, w.HEIGHT


def recent_models(fixture):
    assert fixture == "recent"
    slots = []
    for i in range(2):
        packed = (BASE / "recent" / f"slot-{i}.bin").read_bytes()
        digest = w.blake3_full(b"neb-model-weights" + packed)
        assert len(packed) == 13000 and digest.hex() == (BASE / "recent" / f"slot-{i}.hash").read_text().strip()
        slots.append((w.frame(7, bytes([i]) + digest + packed), digest))
    return slots


def packets(fixture, block, discovery):
    w.fixture_models, w.HEIGHT = original_models, height
    if fixture == "recent":
        w.fixture_models = recent_models
        w.HEIGHT = json.loads((BASE / "recent/source.json").read_text())[0]["height"] + 1
    seed = b"neb-tess-cache-discovery-v1" if discovery else b"neb-tess-cache-holdout-v1"
    return list(w.job_packets(fixture, "sparse", block, seed))


def order(fixture, block, arm):
    if arm == "discover":
        # Rotate every variant through every position, then reverse.
        i = (block - 1) % len(ARMS)
        group = ARMS[i:] + ARMS[:i]
        return list(group if block <= len(ARMS) else group[::-1])
    group = ["control", arm]
    return group[::-1] if (block - 1 + FIXTURES.index(fixture)) % 2 else group


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exclusive():
    processes = subprocess.check_output(["ps", "-axo", "comm="], text=True)
    if not processes.strip() or any(Path(p.strip()).name in {"neb-miner-metal", "metal_factorial", "combined_pairs"}
                                    for p in processes.splitlines()):
        raise RuntimeError("Exclusive GPU required. Leave any live worker undisturbed.")


async def run(a):
    exclusive()
    assert digest(a.dataset) == w.DATASET_SHA256
    binaries = [digest(a.control), digest(a.candidate)]
    assert binaries[0] != binaries[1]
    discovery = a.arm == "discover"
    fixtures = ["recent"] if discovery else ([a.fixture] if a.fixture else FIXTURES)
    async with await asyncio.start_server(bench["replay"]["sky"], "127.0.0.1", 0) as sky:
        with a.output.open("x") as out:
            port = sky.sockets[0].getsockname()[1]
            for fixture in fixtures:
                for i in range(a.first, (11 if discovery else 25) if a.last is None else a.last + 1):
                    jobs = packets(fixture, i, discovery)
                    arms = order(fixture, i, a.arm)
                    row = dict(fixture=fixture, block=i, order=arms, binaries=binaries, arm=a.arm,
                               packet_sha256=hashlib.sha256(b"".join(jobs)).hexdigest())
                    for arm in arms:
                        exclusive()
                        seconds = 45 if discovery else (120 if fixture == "recent" else 6)
                        exe = a.control if arm == "control" else a.candidate
                        visit = await bench["trial"](exe.resolve(), a.dataset, jobs, port, arm, seconds)
                        if arm == "triples" and fixture == "recent" and not discovery:
                            assert visit["triple_ready"] == 1, "did not finish the TESS cache"
                        row[arm] = visit
                        print(fixture, i, arm, round(visit["tickets"]/visit["elapsed"]/1e6, 3), flush=True)
                    print(json.dumps(row), file=out, flush=True)


def interval(samples):
    assert len(samples) == 24 and all(map(math.isfinite, samples))
    center = statistics.mean(samples)
    half = 2.06865761 * statistics.stdev(samples) / math.sqrt(24)
    return center, center - half, center + half


def score(rows, fixtures=FIXTURES):
    assert len(rows) == 24 * len(fixtures)
    arm, binaries = rows[0]["arm"], rows[0]["binaries"]
    assert arm in ARMS[1:] and len(set(binaries)) == 2
    passed = True
    for fixture in fixtures:
        group = sorted((r for r in rows if r["fixture"] == fixture), key=lambda r: r["block"])
        assert [r["block"] for r in group] == list(range(1, 25))
        assert len({r["packet_sha256"] for r in group}) == 24
        rates, diffs = [], []
        for r in group:
            assert r["binaries"] == binaries and r["arm"] == arm
            assert r["order"] == order(fixture, r["block"], arm)
            for name in r["order"]:
                v = r[name]
                assert v["elapsed"] >= (120 if fixture == "recent" else 6)
                assert v["sky_batches"] > 0 and v["screened"] > v["tickets"] > 0 and v["audits"] > 0
                assert v["triple_ready"] == int(name == "triples" and fixture == "recent")
            rate = math.log(r[arm]["tickets"] / r[arm]["elapsed"])
            rates.append(rate)
            diffs.append(rate - math.log(r["control"]["tickets"] / r["control"]["elapsed"]))
        gain = [100 * math.expm1(x) for x in interval(diffs)]
        speed = [math.exp(x) / 1e6 for x in interval(rates)]
        print(fixture, "gain % (mean, low, high)", *[round(x, 3) for x in gain],
              "MH/s (mean, low, high)", *[round(x, 3) for x in speed])
        passed &= gain[1] > 0.5
        if fixture == "recent":
            print("100 MH/s sustained target", "PASS" if speed[1] >= 100 else "UNMET")
    if tuple(fixtures) != FIXTURES:
        print("Partial result only", "PASS" if passed else "FAIL")
        return passed
    print("Improvement gate", "PASS" if passed else "FAIL")
    return passed and speed[1] >= 100


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Replay requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["score", "discover", *ARMS[1:]])
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixture", choices=FIXTURES)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int)
    for key in ("control", "candidate", "dataset"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if args.arm == "score":
        selected = [args.fixture] if args.fixture else FIXTURES
        raise SystemExit(0 if score([json.loads(s) for s in args.output.read_text().splitlines()], selected) else 1)
    if not all((args.control, args.candidate, args.dataset)):
        parser.error("Supply --control, --candidate and --dataset")
    limit = 10 if args.arm == "discover" else 24
    if not 1 <= args.first <= (args.last if args.last is not None else limit) <= limit:
        parser.error("Invalid block range")
    asyncio.run(run(args))
