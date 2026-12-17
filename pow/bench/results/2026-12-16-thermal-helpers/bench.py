"""Public, Sky-off loopback runs. Run with the patched replay module on PYTHONPATH."""
import argparse
import asyncio
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from statistics import geometric_mean, mean, stdev
from tempfile import TemporaryDirectory

from mac_thermals import gpu_energy_reader, gpu_throttle_reader, gpu_throttle_status
from replay import packets, r, trial, w, worker
from test_metal_stratum import thermal_helpers

DATASET = Path("build/neb-datasets.bin").resolve()
STEPS = (25, 43)
PAIRS = 8
SWEEP = ((6, 4, 0, 2), (4, 2, 6, 0), (2, 0, 4, 6), (0, 6, 2, 4))


def order(i, step):
    arms = ["control", "candidate"]
    return arms[::-1] if (i % 2 == 0) == (step == 43) else arms


async def observe(mark, read, energy):
    previous, joules = read(), energy()
    while True:
        await asyncio.sleep(2)
        current, now = read(), energy()
        watts = round((now - joules) / 2, 1) if None not in (joules, now) else None
        mark.append([gpu_throttle_status(previous, current), watts])
        previous, joules = current, now


async def visit(binary, jobs, read, energy, arm, cap=None):
    r["exclusive"]()
    os.environ.pop("NEB_METAL_HELPER_LIMIT_FILE", None)
    events, timeline, mark = [], [], []
    controller = thermal_helpers(events.append) if arm == "candidate" else nullcontext()
    with TemporaryDirectory() as directory:
        async with controller as path:
            if cap is not None:
                path = Path(directory) / "limit"
                path.write_text(str(cap))
            if arm == "candidate" or cap is not None:
                assert path
                os.environ["NEB_METAL_HELPER_LIMIT_FILE"] = str(path)
            sampler = asyncio.create_task(observe(mark, read, energy))
            try:
                result = await trial(binary, DATASET, jobs, None, "triples", 13 if cap is not None else 24, timeline)
            finally:
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)
    assert not events and result["audits"] and result["triple_ready"] == 2 and result["ready"] == 3
    if cap is not None:
        assert result["limits"] == ([] if cap == 6 else [cap])
    return dict(sha=r["digest"](binary), mark=mark, timeline=timeline, **result)


async def run(args):
    assert r["digest"](DATASET) == w.DATASET_SHA256
    args.output.mkdir(parents=True, exist_ok=False)
    with gpu_throttle_reader() as read, gpu_energy_reader() as energy:
        assert read and energy
        if args.sweep:
            with (args.output / "discovery.jsonl").open("x") as stream:
                for i, caps in enumerate(SWEEP):
                    jobs = packets(args.models, 10, 131 + i)
                    for cap in caps:
                        result = await visit(args.candidate, jobs, read, energy, "fixed", cap)
                        row = dict(block=i, n=cap, jobs=worker["packet_hash"](jobs), **result)
                        print(json.dumps(row), file=stream, flush=True)
            return
        for i in range(PAIRS):
            for step in (STEPS if i % 4 in (0, 3) else STEPS[::-1]):
                jobs = packets(args.models, step, 45 + i)
                row = dict(block=i, step=step, jobs=worker["packet_hash"](jobs), order=order(i, step))
                for arm in row["order"]:
                    row[arm] = await visit(getattr(args, arm), jobs, read, energy, arm)
                with (args.output / f"gate-{step}.jsonl").open("a") as stream:
                    print(json.dumps(row), file=stream)


def rate(result):
    return result["tickets"] / result["elapsed"] / 1e6


def score(folder):
    for step in STEPS:
        rows = list(map(json.loads, (folder / f"gate-{step}.jsonl").read_text().splitlines()))
        assert len(rows) == PAIRS and len({row["jobs"] for row in rows}) == PAIRS
        for i, row in enumerate(rows):
            assert row["block"] == i and row["step"] == step and row["order"] == order(i, step)
        for arm in ("control", "candidate"):
            visits = [row[arm] for row in rows]
            assert len({v["sha"] for v in visits}) == 1
            assert all(v["elapsed"] >= 24 and v["audits"] and v["ready"] == 3 and v["triple_ready"] == 2
                       and not v["sky_batches"] and v["screened"] > v["tickets"] > 0 for v in visits)
            print(step, arm, geometric_mean(map(rate, visits)), "MH/s",
                  sum(bool(v["limits"]) for v in visits), "visits with cap changes")
        ratios = [math.log(rate(row["candidate"]) / rate(row["control"])) for row in rows]
        half = 2.364624252 * stdev(ratios) / math.sqrt(PAIRS)
        gain, low, high = (100 * math.expm1(mean(ratios) + k * half) for k in (0, -1, 1))
        print(f"{gain:+.3f}% [{low:+.3f}, {high:+.3f}]", "pass" if low > 0.25 else "fail")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--sweep", action="store_true")
    options = parser.parse_args()
    if options.candidate:
        if not options.models or not (options.control or options.sweep):
            parser.error("Provide --models and either --control or --sweep")
        asyncio.run(run(options))
    if not options.sweep:
        score(options.output)
