"""Validate coverage and matching results, then summarize paired speed ratios."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent


def read(fixture, method):
    groups = {}
    with (HERE / f"{method}-{fixture}.csv").open(newline="") as stream:
        for fields in csv.reader(stream):
            if method == "screen":
                block, mask, screens, tickets, elapsed, _ = fields
                group, result = "screen", (screens, tickets)
            else:
                group, block, mask, start, count, elapsed, _, digest = fields
                result = start, count, digest
            run = groups.setdefault(group, {}).setdefault(int(block), {})
            assert int(mask) not in run and float(elapsed) > 0
            run[int(mask)] = result, float(elapsed)
    return groups


def report(fixture, method):
    groups = read(fixture, method)
    if method == "screen":
        assert set(groups) == {"screen"}
        masks = range(16)
    elif fixture == "recent":
        assert set(groups) == {"0", "3"}
        masks = (0, 1, 2, 3, 16, 17, 18, 19)
    else:
        assert set(groups) == {"0", "1"}
        masks = (0, 1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29)
    for name, blocks in groups.items():
        assert set(blocks) == set(range(11))
        for block in blocks.values():
            assert set(block) == set(masks)
            assert len({key for key, _ in block.values()}) == 1
        for mask in masks:
            deltas = [math.log(b[0][1] / b[mask][1]) for n, b in blocks.items() if n]
            avg = mean(deltas)
            half = 2.26215716 * stdev(deltas) / math.sqrt(len(deltas))
            print(fixture, name, mask, *(round(math.expm1(x) * 100, 3) for x in (avg, avg-half, avg+half)))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    for model in ("trained-C", "rpc-23729", "recent"):
        for method in ("screen", "fold"):
            report(model, method)
