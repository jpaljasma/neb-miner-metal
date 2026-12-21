"""Recompute the two preselected Metal holdouts from the synthetic visits."""
import csv
import math
from pathlib import Path
from statistics import geometric_mean, mean, stdev


def interval(pairs):
    logs = [math.log(candidate / stock) for stock, candidate in pairs]
    margin = 2.3646242516 * stdev(logs) / math.sqrt(len(logs))  # 7 degrees of freedom
    return tuple(100 * math.expm1(mean(logs) + d) for d in (0, -margin, margin))


with Path(__file__).with_name("visits.csv").open() as f:
    data = [row for row in csv.DictReader(f) if row["stage"] == "hold"]

assert len(data) == 32
for fixture, step, first in [("light", 27, 110), ("recent", 45, 120)]:
    rates, refresh, prepared = [], [], []
    for seed in range(first, first + 8):
        visits = [r for r in data if r["fixture"] == fixture and int(r["seed"]) == seed]
        assert len(visits) == 2 and {r["arm"] for r in visits} == {"stock", "3"}
        pair = sorted(visits, key=lambda r: r["arm"] != "stock")
        assert pair[0]["job_hash"] == pair[1]["job_hash"]
        assert all(int(r["tess_step"]) == step and 20 <= float(r["wall_s"]) < 21.5 for r in pair)
        rates.append(tuple(int(r["tickets"]) / float(r["wall_s"]) / 1e6 for r in pair))
        refresh.append(tuple(float(r["refresh_s"]) for r in pair))
        prepared.append(tuple(int(r["prepared_tickets"]) / float(r["prepared_s"]) / 1e6 for r in pair))

    for metric, pairs in [("MH/s", rates), ("refresh s", refresh), ("prepared MH/s", prepared)]:
        before, after = map(geometric_mean, zip(*pairs))
        gain, low, high = interval(pairs)
        print(f"{fixture} {metric}  {before:.4f} -> {after:.4f}  {gain:+.4f}% [{low:+.4f}%, {high:+.4f}%]")
    if interval(rates)[1] <= 0.15:
        raise SystemExit(f"{fixture} missed the +0.15% gate")
