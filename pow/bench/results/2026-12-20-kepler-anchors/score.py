"""Recompute the two preselected equal-time holdouts with Python 3."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev, geometric_mean

with Path(__file__).with_name("visits.csv").open() as f:
    data = [r for r in csv.DictReader(f) if r["stage"] == "hold"]

assert len(data) == 32
for fixture, step, first in [("rpc-23729", 25, 232), ("hf-15899", 43, 242)]:
    pairs = []
    for seed in range(first, first + 8):
        visits = [r for r in data if r["fixture"] == fixture and int(r["seed"]) == seed]
        assert len(visits) == 2 and {r["arm"] for r in visits} == {"stock", "3"}
        base, candidate = sorted(visits, key=lambda r: r["arm"] != "stock")
        assert base["job_hash"] == candidate["job_hash"]
        assert all(int(r["tess_step"]) == step and 45 <= float(r["wall_s"]) < 46.5 for r in visits)
        pairs.append(tuple(int(r["tickets"]) / float(r["wall_s"]) / 1e6 for r in (base, candidate)))
    logs = [math.log(b / a) for a, b in pairs]
    margin = 2.3646242516 * stdev(logs) / math.sqrt(len(logs))
    gain, low, high = (100 * math.expm1(mean(logs) + d) for d in (0, -margin, margin))
    production, trial = map(geometric_mean, zip(*pairs))
    print(f"{fixture}  {production:.3f} -> {trial:.3f} MH/s  {gain:+.3f}% [{low:+.3f}%, {high:+.3f}%]")
    if low <= 0.15:
        raise SystemExit(f"{fixture} missed the +0.15% gate")
