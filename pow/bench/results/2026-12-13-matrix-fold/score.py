"""Score balanced full-worker blocks. Each line records one matched set of jobs."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
T95 = {8: 2.364624252, 24: 2.068657610}


def score(path, fixtures, arms, count):
    blocks = {fixture: {} for fixture in fixtures}
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        group = blocks[row["fixture"]]
        index = row["block"]
        times = row["measurements"]
        if index in group or set(times) != set(arms) or sorted(row["order"]) != sorted(arms):
            raise ValueError(f"Duplicate block or wrong arms in {path} block {index}")
        for field in ("steady_tickets", "verified_shares", "test_solutions"):
            if len({arm[field] for arm in times.values()}) != 1:
                raise ValueError(f"Unequal {field} in {path} block {index}")
        if times["stock"]["steady_tickets"] <= 0 or times["stock"]["test_solutions"] != 6:
            raise ValueError(f"Incomplete replay in {path} block {index}")
        fingerprint = bytes.fromhex(row["parity_sha256"])
        if len(fingerprint) != 32 or fingerprint in seen:
            raise ValueError(f"Invalid or repeated jobs in {path} block {index}")
        seen.add(fingerprint)
        for arm in times.values():
            seconds = arm["steady_seconds"]
            if not math.isfinite(seconds) or seconds <= 0 or arm["steady_tickets"] % 16_384:
                raise ValueError(f"Invalid timing or incomplete batches in {path} block {index}")
        if count == 24:
            first = (index - 1 + fixtures.index(row["fixture"])) % 2
            if row["order"][0] != arms[first]:
                raise ValueError(f"Unexpected paired order in {path} block {index}")
        group[index] = times
    for fixture, group in blocks.items():
        if set(group) != set(range(1, count+1)):
            raise ValueError(f"Missing or unexpected blocks for {fixture}")
        print(path.name, fixture)
        for name in arms:
            log_rates = [math.log(m[name]["steady_tickets"] / m[name]["steady_seconds"]) for m in group.values()]
            ratios = [math.log(m["stock"]["steady_seconds"] / m[name]["steady_seconds"]) for m in group.values()]
            margin = T95[count] * stdev(ratios) / math.sqrt(count)
            gain, lower, upper = [100 * math.expm1(mean(ratios) + delta) for delta in (0, -margin, margin)]
            print(f"{name} {math.exp(mean(log_rates)):,.0f} tickets/s  {gain:+.2f}% [{lower:+.2f}%, {upper:+.2f}%]"
                  f"  {sum(x > 0 for x in ratios)}/{count} faster")
            if count == 24 and name != "stock" and lower <= 0.5:
                raise SystemExit("Holdout missed the +0.5% lower-bound gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, default=HERE / "confirm.jsonl")
    args = parser.parse_args()
    score(HERE / "discovery.jsonl", ["hf-15899"], ["stock", "s", "v", "sv"], 8)
    score(HERE / "matrix.jsonl", ["hf-15899"], ["stock", "r", "p", "rp"], 8)
    score(args.holdout, ["trained-C", "rpc-23729"], ["stock", "r"], 24)
