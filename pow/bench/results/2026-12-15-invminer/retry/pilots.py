"""Reproduce four-way discovery on loopback with synthetic Sky traffic."""
import asyncio
import json
from pathlib import Path
import runpy
import statistics
import sys

HERE = Path(__file__).resolve().parent
worker = runpy.run_path(str(HERE.parents[1] / "2026-12-13-kepler-batches/replay.py"))
replay = worker["replay"]
bench = worker["bench"]


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 24
    for fixture in worker["FIXTURES"]:
        arms = {}
        for visit in rows:
            if visit["fixture"] == fixture:
                arms.setdefault(int(visit["arm"]), []).append(visit)
        assert len(arms) == 4 and 0 in arms
        for arm, visits in sorted(arms.items()):
            assert len(visits) == 2 and len({v["block"] for v in visits}) == 2
            assert len({v["binary"] for v in visits}) == 1
            speed = statistics.geometric_mean(v["tickets"] / v["elapsed"] / 1e6 for v in visits)
            ready = statistics.mean(max(e["at"] for e in v["timeline"] if "ready" in e) for v in visits)
            if not arm:
                base = speed
            print(f"{fixture} arm {arm}: {speed:.3f} MH/s {100 * (speed / base - 1):+.2f}% ready {ready:.3f}s")


async def measure(output, dataset, control, first, second, both, split):
    assert replay["digest"](dataset) == replay["w"].DATASET_SHA256
    arms = [0, 4, 8, 12] if split else [0, 1, 2, 3]
    paths = dict(zip(arms, [control, first, second, both]))
    async with await asyncio.start_server(bench["replay"]["sky"], "127.0.0.1", 0) as sky:
        with output.open("x") as stream:
            for turn in range(2):
                block = (172 if split else 170) + turn
                for fixture, order in zip(worker["FIXTURES"], [(0, 1, 2, 3), (2, 3, 0, 1), (1, 0, 3, 2)]):
                    duration = 12 if fixture == "recent" else 6
                    jobs = replay["packets"](fixture, block, True)
                    for position in reversed(order) if turn else order:
                        replay["exclusive"]()
                        arm = arms[position]
                        binary = paths[arm]
                        timeline = []
                        visit = await bench["trial"](binary.resolve(), dataset.resolve(), jobs,
                                                     sky.sockets[0].getsockname()[1], "triples", duration, timeline)
                        row = dict(fixture=fixture, block=str(block), arm=str(arm), duration=str(duration),
                                   binary=replay["digest"](binary), timeline=timeline, **visit)
                        print(json.dumps(row), file=stream, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Requires assertions")
    if sys.argv[1] == "score":
        for name in sys.argv[2:]:
            score(Path(name))
    else:
        assert sys.argv[1] in ("builder", "split") and len(sys.argv) == 8
        asyncio.run(measure(*map(Path, sys.argv[2:]), split=sys.argv[1] == "split"))
