"""Validate every rotated slice and report exploratory intervals vs mask zero."""
import csv
import math
from pathlib import Path
import statistics

with Path(__file__).with_suffix(".csv").open() as stream:
    entries = list(csv.reader(stream))
assert len(entries) == 2 * 13 * 16
for table in (0, 3):
    blocks = {}
    for variant, block, arm, start, count, seconds, _, digest in entries:
        if int(variant) == table:
            blocks.setdefault(int(block), {})[int(arm)] = (float(seconds), start, count, digest)
    for i in range(13):
        group = blocks[i]
        order = [(j + 5*i) % 16 for j in range(16)]
        assert list(group) == ([15-j for j in order] if i % 2 else order)
        assert len({v[1:] for v in group.values()}) == 1
    for arm in range(1, 16):
        ratios = [math.log(blocks[i][0][0] / blocks[i][arm][0]) for i in range(1, 13)]
        mean = statistics.mean(ratios)
        half = 2.200985161 * statistics.stdev(ratios) / math.sqrt(12)
        print(table, arm, *(round(100 * math.expm1(x), 3) for x in (mean, mean-half, mean+half)))
