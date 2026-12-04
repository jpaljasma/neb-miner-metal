#!/usr/bin/env python3
"""Score the 12 matched full-worker pairs for each regime and fixture."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

REGIMES = ("easy", "sparse")
FIXTURES = ("trained-C", "rpc-23729")
ARMS = ("release", "prepared")
ROUNDS = range(1, 13)
T_CRITICAL = 1.7958848187036691  # t(11) at the 95th percentile
COSTS = {
    "process_cpu_ns_per_ticket": "steady_process_cpu_ns",
    "retired_instructions_per_ticket": "steady_retired_instructions",
    "cpu_cycles_per_ticket": "steady_cpu_cycles",
}
COUNTS = ("steady_tickets", *COSTS.values(), "verified_shares", "test_solutions")
TIMES = ("steady_seconds", "first_job_ms", "greeting_ms")
FIELDS = ("regime", "fixture", "round", "first_arm", "arm", *COUNTS, *TIMES)


def load_pairs(path):
    records = {}
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if len(fields) != len(FIELDS) or set(fields) != set(FIELDS):
            raise ValueError("unexpected worker CSV columns")
        for raw in reader:
            try:
                regime, fixture, first, arm = (raw[field] for field in ("regime", "fixture", "first_arm", "arm"))
                round_number = int(raw["round"])
                if None in raw or not (
                    regime in REGIMES
                    and fixture in FIXTURES
                    and first in ARMS
                    and arm in ARMS
                    and round_number in ROUNDS
                ):
                    raise ValueError("invalid regime, fixture, round or arm")
                counts = {field: int(raw[field]) for field in COUNTS}
                times = {field: float(raw[field]) for field in TIMES}
                if any(counts[field] <= 0 for field in ("steady_tickets", *COSTS.values(), "test_solutions")):
                    raise ValueError("nonpositive count")
                if counts["verified_shares"] < 0 or any(not math.isfinite(value) or value < 0 for value in times.values()):
                    raise ValueError("invalid share count or duration")
                if times["steady_seconds"] == 0:
                    raise ValueError("zero steady duration")
                key = (regime, fixture, round_number, arm)
                if key in records:
                    raise ValueError(f"duplicate worker row {key}")
                records[key] = {"first_arm": first, **counts, **times}
            except (TypeError, ValueError) as error:
                raise ValueError(f"worker CSV line {reader.line_num}: {error}") from error

    groups = {}
    for regime in REGIMES:
        for fixture in FIXTURES:
            pairs = []
            for round_number in ROUNDS:
                key = (regime, fixture, round_number)
                try:
                    release, prepared = (records[(*key, arm)] for arm in ARMS)
                except KeyError as error:
                    raise ValueError(f"missing worker row {error.args[0]}") from error
                for field in ("first_arm", "steady_tickets", "verified_shares", "test_solutions"):
                    if release[field] != prepared[field]:
                        raise ValueError(f"unmatched {field} for pair {key}")
                pairs.append((release, prepared))
            if sum(release["first_arm"] == "release" for release, _ in pairs) != len(ROUNDS) // 2:
                raise ValueError(f"unbalanced order for {(regime, fixture)}")
            groups[(regime, fixture)] = pairs
    return groups


def paired_interval(pairs, metric):
    log_ratios = [math.log(metric(prepared)) - math.log(metric(release)) for release, prepared in pairs]
    center = statistics.mean(log_ratios)
    margin = T_CRITICAL * statistics.stdev(log_ratios) / math.sqrt(len(log_ratios))
    return {
        name: 100 * math.expm1(log_ratio)
        for name, log_ratio in (("change_pct", center), ("lower_90_pct", center - margin), ("upper_90_pct", center + margin))
    }


def rate(row):
    return row["steady_tickets"] / row["steady_seconds"]


def summarize(pairs):
    result = {"pairs": len(pairs), "throughput": paired_interval(pairs, rate)}
    for metric, field in COSTS.items():
        result[metric] = paired_interval(pairs, lambda row: row[field] / row["steady_tickets"])
    for arm, rows in zip(ARMS, zip(*pairs)):
        tickets = sum(row["steady_tickets"] for row in rows)
        result[arm] = {
            "steady_tickets": tickets,
            "geometric_tickets_per_second": statistics.geometric_mean(map(rate, rows)),
            **{metric: sum(row[field] for row in rows) / tickets for metric, field in COSTS.items()},
            "median_first_job_ms": statistics.median(row["first_job_ms"] for row in rows),
            "median_greeting_ms": statistics.median(row["greeting_ms"] for row in rows),
            "verified_shares": sum(row["verified_shares"] for row in rows),
            "test_solutions": sum(row["test_solutions"] for row in rows),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("worker-blocks.csv"))
    args = parser.parse_args()
    try:
        groups = load_pairs(args.csv)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    summary = {regime: {fixture: summarize(groups[(regime, fixture)]) for fixture in FIXTURES} for regime in REGIMES}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
