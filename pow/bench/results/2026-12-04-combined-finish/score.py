"""Score paired wall times without treating target subsets as extra observations."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

T_CRITICAL = {4: 3.182446, 8: 2.364624, 16: 2.131450}
FIXTURES = ("A", "hf-15899", "rpc-23163")


def score(rows, stage, fixtures, target=None):
    blocks = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        if row["stage"] != stage or row["fixture"] not in fixtures:
            continue
        if target is not None and row["target"] != target:
            continue
        values = blocks[row["fixture"], row["block"]]
        for i, field in enumerate(("tickets_per_arm", "host_wall_ns", "metal_wall_ns")):
            values[i] += int(row[field])

    paired = [math.log(host / metal) for _, host, metal in blocks.values()]
    n = len(paired)
    average = statistics.mean(paired)
    margin = T_CRITICAL[n] * statistics.stdev(paired) / math.sqrt(n)
    tickets, host, metal = map(sum, zip(*blocks.values()))
    return {
        "pairs": n,
        "tickets": tickets,
        "host_seconds": host / 1e9,
        "metal_seconds": metal / 1e9,
        "host_rate": 1e9 * tickets / host,
        "metal_rate": 1e9 * tickets / metal,
        "effect": 100 * math.expm1(average),
        "low": 100 * math.expm1(average - margin),
        "high": 100 * math.expm1(average + margin),
    }


def print_score(stage, label, result):
    print(f"{stage:8} {label:12}  {result['pairs']:2} pairs  "
          f"{result['host_seconds']:6.3f}s → {result['metal_seconds']:6.3f}s  "
          f"{result['host_rate']:10,.0f} → {result['metal_rate']:10,.0f} tickets/s  "
          f"{result['effect']:+.2f}% [{result['low']:+.2f}%, {result['high']:+.2f}%]")


def read_rerun(directory):
    blocks = defaultdict(lambda: [0, 0, 0, 0])
    for mode, count in (("wall", 8), ("finish", 4)):
        for fixture in FIXTURES:
            for block in range(count):
                path = directory / f"{mode}-{fixture}-{block}.csv"
                with path.open(newline="") as source:
                    for row in csv.DictReader(source):
                        stage = "full" if row["stage"] == "wall" else row["stage"]
                        dense = stage == "finish" or int(row["window"]) % 3 == 1
                        target = "dense" if dense else "rare"
                        pair = blocks[stage, fixture, block, target]
                        arm = ("host", "gpu").index(row["arm"])
                        pair[arm] += int(row["batch"]) * int(row["repeats"])
                        pair[arm + 2] += int(row["wall_ns"])
    for (stage, fixture, block, target), (host_tickets, metal_tickets, host_ns, metal_ns) in blocks.items():
        if host_tickets != metal_tickets:
            raise ValueError(f"unequal ticket counts in {stage} {fixture} block {block}")
        yield dict(stage=stage, fixture=fixture, block=block, target=target,
                   tickets_per_arm=host_tickets, host_wall_ns=host_ns, metal_wall_ns=metal_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerun", nargs="?", type=Path, help="directory containing the example replay CSVs")
    args = parser.parse_args()
    if args.rerun:
        rows = list(read_rerun(args.rerun))
    else:
        with Path(__file__).with_name("blocks.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
    for stage in ("full", "partial", "finish"):
        for fixture in FIXTURES:
            print_score(stage, fixture, score(rows, stage, (fixture,)))
        print_score(stage, "holdouts", score(rows, stage, FIXTURES[1:]))
    for target in ("rare", "dense"):
        print_score(target, "holdouts", score(rows, "full", FIXTURES[1:], target))


if __name__ == "__main__":
    main()
