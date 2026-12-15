"""Measure complete tickets and GPU joules on a lighter public model at sparse difficulty."""
import asyncio
import json
from pathlib import Path
import sys

from replay import measured_trial, worker

replay = worker["replay"]


async def run(output, dataset, binaries):
    assert replay["digest"](dataset) == replay["w"].DATASET_SHA256
    replay["w"].REGIMES["sparse"] = (1 << 31, 0xA7800000)
    jobs = replay["packets"]("recent", 187, True)
    async with await asyncio.start_server(worker["bench"]["replay"]["sky"], "127.0.0.1", 0) as sky:
        with output.open("x") as stream:
            for binary in binaries:
                replay["exclusive"]()
                visit = await measured_trial(binary.resolve(), dataset.resolve(), jobs,
                                             sky.sockets[0].getsockname()[1], "triples", 60)
                assert visit["ready"] == 2 and visit["triple_ready"] == 1
                ready = max(p["at"] for p in visit["timeline"] if "ready" in p)
                warm = [p for p in visit["timeline"] if "tickets" in p and p["at"] >= ready]
                assert len(warm) >= 2
                duration = warm[-1]["at"] - warm[0]["at"]
                mh = (warm[-1]["tickets"] - warm[0]["tickets"]) / 1e6
                screened = (warm[-1]["screened"] - warm[0]["screened"]) / 1e9
                print("Full MH/s", visit["tickets"] / visit["elapsed"] / 1e6, "GPU MH/W",
                      visit["tickets"] / visit["gpu_joules"] / 1e6, "GPU W",
                      visit["gpu_joules"] / visit["power_window_s"], "Warm MH/s", mh / duration,
                      "Warm GN/s", screened / duration, "Ready s", ready, flush=True)
                print(json.dumps(dict(visit, sha256=replay["digest"](binary))), file=stream, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
    asyncio.run(run(Path(sys.argv[1]), Path(sys.argv[2]), list(map(Path, sys.argv[3:]))))
