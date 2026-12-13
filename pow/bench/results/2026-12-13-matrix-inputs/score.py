"""Verify four-thread Sky participation and score matched worker replays."""
import argparse
import json
import math
from pathlib import Path
import runpy
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
score = runpy.run_path(str(HERE.parent / "2026-12-13-matrix-fold/score.py"))["score"]


def check(path, fixtures, arms, count):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        for timing in row["measurements"].values():
            if timing["sky_batches"] < 1:
                raise ValueError(f"Missing Sky result in block {row['block']}")
    score(path, fixtures, arms, count)
    if count != 24:
        return
    for fixture in fixtures:
        pairs = {r["block"]: r["measurements"] for r in rows if r["fixture"] == fixture}
        # Combine adjacent opposite-order pairs to check sensitivity to run order.
        ratios = [math.log(pairs[i]["stock"]["steady_seconds"] / pairs[i][arms[1]]["steady_seconds"])
                  for i in range(1, count + 1)]
        grouped = [mean(pair) for pair in zip(ratios[::2], ratios[1::2])]
        lower = mean(grouped) - 2.20098516 * stdev(grouped) / math.sqrt(len(grouped))
        print(f"{fixture} grouped lower bound {100 * math.expm1(lower):+.2f}%")
    for arm in arms:
        totals = {k: sum(row["measurements"][arm][k] for row in rows)
                  for k in ("steady_tickets", "verified_shares", "test_solutions", "sky_batches")}
        print(arm, totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=HERE / "matrix.jsonl")
    parser.add_argument("--holdout", type=Path, default=HERE / "confirm.jsonl")
    args = parser.parse_args()
    check(args.matrix, ["hf-15899"], ["stock", "d", "h", "dh"], 8)
    check(args.holdout, ["trained-C", "rpc-23729"], ["stock", "dh"], 24)
