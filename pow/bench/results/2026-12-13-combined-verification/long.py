"""Run the triple worker at a sparse share target on a public model over loopback."""
import asyncio
import json
from pathlib import Path
import runpy
import sys

base = Path('pow/bench/results/2026-12-13-kepler-batches')
replay = runpy.run_path(str(base / "replay.py"))["replay"]
bench, worker = replay["bench"], replay["w"]


async def run(binary, dataset, out):
    assert replay["digest"](dataset) == worker.DATASET_SHA256
    replay["exclusive"]()
    worker.REGIMES["sparse"] = (1 << 31, 0xA7800000)
    jobs = replay["packets"]("recent", 156, True)
    timeline = []
    async with await asyncio.start_server(bench["replay"]["sky"], "127.0.0.1", 0) as sky:
        visit = await bench["trial"](binary.resolve(), dataset.resolve(), jobs,
                                     sky.sockets[0].getsockname()[1], "triples", 180, timeline)
    assert visit["ready"] == 2 and visit["triple_ready"] == 1
    ready = max(p["at"] for p in timeline if "ready" in p)
    warm = [p for p in timeline if "tickets" in p and p["at"] >= ready]
    rate = (warm[-1]["tickets"] - warm[0]["tickets"]) / (warm[-1]["at"] - warm[0]["at"])
    print("Full MH/s", visit["tickets"] / visit["elapsed"] / 1e6, "Warm MH/s", rate / 1e6,
          "ready s", ready, "rolls", visit["rolls"], "Sky batches", visit["sky_batches"])
    with out.open("x") as f:
        print(json.dumps(dict(visit, sha256=replay["digest"](binary), timeline=timeline)), file=f)


if __name__ == "__main__":
    asyncio.run(run(*map(Path, sys.argv[1:])))
