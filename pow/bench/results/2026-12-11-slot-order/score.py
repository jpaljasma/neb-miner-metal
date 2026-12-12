"""Score paired slot-launch-order wall times: tess-first gain over the kepler-first production order.

Reads wall-order-{fixture}-{block}.csv replay rows, groups mutually exclusive rare and dense
windows by block, stage and target, and reports two-sided 95% Student-t intervals on per-block
log ratios (baseline kepler-first time over treatment tess-first time; positive = tess-first
faster). Method parallels pow/bench/results/2026-12-04-combined-finish/score.py.
"""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

T_CRITICAL = {4: 3.182446, 8: 2.364624, 16: 2.131450, 24: 2.068658}
FIXTURES = ("A", "hf-15899", "rpc-23163")
STAGE_NAMES = {"order": "full", "order-partial": "partial"}


def score(rows, stage, fixtures, target=None):
    blocks = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        if row["stage"] != stage or row["fixture"] not in fixtures:
            continue
        if target is not None and row["target"] != target:
            continue
        values = blocks[row["fixture"], row["block"]]
        for i, field in enumerate(("tickets_per_arm", "kepler_wall_ns", "tess_wall_ns")):
            values[i] += int(row[field])

    paired = [math.log(kepler / tess) for _, kepler, tess in blocks.values()]
    n = len(paired)
    average = statistics.mean(paired)
    median = statistics.median(paired)
    margin = T_CRITICAL[n] * statistics.stdev(paired) / math.sqrt(n)
    tickets, kepler, tess = map(sum, zip(*blocks.values()))
    return {
        "pairs": n,
        "tickets": tickets,
        "kepler_seconds": kepler / 1e9,
        "tess_seconds": tess / 1e9,
        "kepler_rate": 1e9 * tickets / kepler,
        "tess_rate": 1e9 * tickets / tess,
        "effect": 100 * math.expm1(average),
        "median": 100 * math.expm1(median),
        "low": 100 * math.expm1(average - margin),
        "high": 100 * math.expm1(average + margin),
        "positive": sum(1 for ratio in paired if ratio > 0),
    }


def print_score(stage, label, result):
    print(f"{stage:8} {label:12}  {result['pairs']:2} pairs  "
          f"{result['kepler_seconds']:6.3f}s -> {result['tess_seconds']:6.3f}s  "
          f"{result['kepler_rate']:10,.0f} -> {result['tess_rate']:10,.0f} tickets/s  "
          f"tess-first {result['effect']:+.2f}% [{result['low']:+.2f}%, {result['high']:+.2f}%]  "
          f"median {result['median']:+.2f}%  signs {result['positive']}/{result['pairs']}")


def read_rerun(directory):
    blocks = defaultdict(lambda: [0, 0, 0, 0])
    for fixture in FIXTURES:
        for block in range(8):
            path = directory / f"wall-order-{fixture}-{block}.csv"
            with path.open(newline="") as source:
                for row in csv.DictReader(source):
                    stage = STAGE_NAMES[row["stage"]]
                    dense = int(row["window"]) % 3 == 1
                    target = "dense" if dense else "rare"
                    pair = blocks[stage, fixture, block, target]
                    arm = ("kepler-first", "tess-first").index(row["arm"])
                    pair[arm] += int(row["batch"]) * int(row["repeats"])
                    pair[arm + 2] += int(row["wall_ns"])
    for (stage, fixture, block, target), (kepler_tickets, tess_tickets, kepler_ns, tess_ns) in blocks.items():
        if kepler_tickets != tess_tickets:
            raise ValueError(f"unequal ticket counts in {stage} {fixture} block {block} {target}")
        yield dict(stage=stage, fixture=fixture, block=block, target=target,
                   tickets_per_arm=kepler_tickets, kepler_wall_ns=kepler_ns, tess_wall_ns=tess_ns)


def self_test():
    rows = [dict(stage=stage, fixture=fixture, block=block, target=target, tickets_per_arm=1_000,
                 kepler_wall_ns=2_000_000, tess_wall_ns=2_000_000)
            for stage in ("full", "partial") for fixture in FIXTURES for block in range(8)
            for target in ("rare", "dense")]
    result = score(rows, "full", FIXTURES)
    assert result["pairs"] == 24, result
    assert result["effect"] == 0.0 and result["median"] == 0.0, result
    assert result["low"] <= 0.0 <= result["high"], result
    assert result["positive"] == 0, result
    asym = [dict(stage="full", fixture=fixture, block=block, target=target, tickets_per_arm=1_000,
                 kepler_wall_ns=2_000_000 if block % 2 == 0 else 1_100_000, tess_wall_ns=1_000_000)
            for fixture in FIXTURES for block in range(8) for target in ("rare", "dense")]
    result = score(asym, "full", FIXTURES)
    assert result["pairs"] == 24, result
    assert result["effect"] > 0.0 and result["positive"] == result["pairs"], result
    mirror = [dict(stage="full", fixture=fixture, block=block, target=target, tickets_per_arm=1_000,
                   kepler_wall_ns=1_000_000, tess_wall_ns=2_000_000 if block % 2 == 0 else 1_100_000)
              for fixture in FIXTURES for block in range(8) for target in ("rare", "dense")]
    result = score(mirror, "full", FIXTURES)
    assert result["effect"] < 0.0 and result["positive"] == 0, result
    print("self-test: equal-time inputs reproduce zero gain; asymmetric inputs pin the sign direction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerun", nargs="?", type=Path, help="directory containing the wall-order replay CSVs")
    parser.add_argument("--self-test", action="store_true", help="score synthetic equal-time inputs instead")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.rerun:
        parser.error("provide the replay CSV directory, or --self-test")
    rows = list(read_rerun(args.rerun))
    for stage in ("full", "partial"):
        for fixture in FIXTURES:
            print_score(stage, fixture, score(rows, stage, (fixture,)))
        print_score(stage, "pooled", score(rows, stage, FIXTURES))
    for target in ("rare", "dense"):
        print_score("full", target, score(rows, "full", FIXTURES, target))


if __name__ == "__main__":
    main()
