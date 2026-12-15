"""Secondary metrics on the same 24 paired worker visits as replay.py."""
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys


def interval(values):
    assert len(values) == 24
    center = mean(values)
    radius = 2.06865761 * stdev(values) / math.sqrt(24)
    return center, center - radius, center + radius


def metrics(visit):
    timeline = visit["timeline"]
    ready = max(p["at"] for p in timeline if "ready" in p)
    result = {"ready seconds": ready, "whole MH/s": visit["tickets"] / visit["elapsed"] / 1e6}
    samples = [p for p in timeline if "tickets" in p and p["at"] > ready]
    if len(samples) >= 2:
        first, last = samples[0], samples[-1]
        elapsed = last["at"] - first["at"]
        tickets = last["tickets"] - first["tickets"]
        screened = last["screened"] - first["screened"]
        result.update({"warm MH/s": tickets / elapsed / 1e6,
                       "warm GN/s": screened / elapsed / 1e9,
                       "eligible %": 100 * tickets / screened})
    return result


def report(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["block"] for r in rows] == list(range(24))
    runs = [[metrics(row[arm]) for row in rows] for arm in ("control", "candidate")]
    for label in runs[0][0]:
        if not all(label in r for arm in runs for r in arm):
            print(label, "incomplete")
            continue
        control, candidate = [[math.log(r[label]) for r in arm] for arm in runs]
        changes = interval([b - a for a, b in zip(control, candidate)])
        print(path.stem, label, *(round(math.exp(mean(a)), 4) for a in (control, candidate)),
              "change % and 95% CI", *(round(100 * math.expm1(x), 3) for x in changes))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        report(Path(name))
