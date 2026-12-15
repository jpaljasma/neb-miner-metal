"""Replay the M1 Max rank-check experiment and score matched whole-worker visits."""
import asyncio
import json
import math
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
worker = runpy.run_path(str(HERE.parent / "2026-12-13-kepler-batches/replay.py"))
worker["replay"]["w"].PUBLIC_SEED = b"neb-supr94-ranks-holdout-v1"
trial = worker["bench"]["trial"]


async def measured_trial(*args):
    import time
    from mac_thermals import gpu_energy_reader

    timeline = []
    with gpu_energy_reader() as read:
        if not read or (start := read()) is None:
            raise RuntimeError("The GPU energy counter is unavailable")
        t = time.monotonic()
        result = await trial(*args, timeline=timeline)
        energy = read() - start
        duration = time.monotonic() - t
        assert energy > 0 and duration >= result["elapsed"]
        result.update(timeline=timeline, gpu_joules=energy, power_window_s=duration)
    return result


def score(path):
    fixture, hashes, passed = worker["score"](path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for arm in worker["ARMS"]:
        samples = [row[arm] for row in rows]
        assert all(s["gpu_joules"] > 0 and s["power_window_s"] >= s["elapsed"] for s in samples)
        joules = sum(s["gpu_joules"] for s in samples)
        seconds = sum(s["power_window_s"] for s in samples)
        tickets = sum(s["tickets"] for s in samples)
        print(f'{arm} {joules / seconds:.3f} GPU W, {tickets / joules / 1e6:.3f} MH/W')

    def change(metric):
        ratios = [math.log(metric(r["candidate"]) / metric(r["control"])) for r in rows]
        return tuple(round(100 * math.expm1(x), 3) for x in worker["replay"]["interval"](ratios))

    print("GPU efficiency change (%) with 95% CI", change(lambda s: s["tickets"] / s["gpu_joules"]))
    print("Table readiness time change (%) with 95% CI",
          change(lambda s: max(x["at"] for x in s["timeline"] if "ready" in x)))
    if fixture == "recent":
        def warm(sample):
            ready = max(x["at"] for x in sample["timeline"] if "ready" in x)
            points = [x for x in sample["timeline"] if "tickets" in x and x["at"] > ready]
            assert len(points) >= 2
            first, last = points[0], points[-1]
            dt = last["at"] - first["at"]
            return ((last["tickets"] - first["tickets"]) / dt / 1e6,
                    (last["screened"] - first["screened"]) / dt / 1e9)

        for arm in worker["ARMS"]:
            rates = [warm(row[arm]) for row in rows]
            print(arm, "warm MH/s and GN/s", *(round(math.exp(sum(map(math.log, values)) / len(values)), 4)
                                                for values in zip(*rates)))
        print("Warm rate change (%) with 95% CI", change(lambda s: warm(s)[0]))
    return fixture, hashes, passed


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    if sys.argv[1] == "score-one":
        raise SystemExit(0 if score(Path(sys.argv[2]))[2] else 1)
    if sys.argv[1] == "score":
        results = [score(Path(name)) for name in sys.argv[2:]]
        assert results and all(r[1] == results[0][1] for r in results)
        full = sorted(r[0] for r in results) == sorted(worker["FIXTURES"])
        if not full:
            print("Partial result")
        raise SystemExit(0 if full and all(r[2] for r in results) else 1)
    sys.path.insert(0, str(HERE.parents[3] / "tools"))
    worker["bench"]["trial"] = measured_trial
    asyncio.run(worker["measure"](*map(Path, sys.argv[1:5]), sys.argv[5]))
