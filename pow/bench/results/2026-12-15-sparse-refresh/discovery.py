"""Score matched discovery blocks. Only the separate worker replays qualify a change."""
import csv
import math
from pathlib import Path
import statistics as stats

root = Path(__file__).parent


def interval(ratios):
    log = [math.log(x) for x in ratios]
    assert len(log) == 12
    center = stats.mean(log)
    half = 2.200985161 * stats.stdev(log) / math.sqrt(len(log))
    return tuple(round(100 * math.expm1(x), 3) for x in (center, center - half, center + half))


def report(series, blocks, n):
    assert set(blocks) == set(range(13))
    masks = set(blocks[0])
    assert len(masks) == n and 0 in masks
    for block in blocks.values():
        assert set(block) == masks and len({v[1] for v in block.values()}) == 1
    for m in sorted(masks):
        print(series, m, *interval(blocks[b][m][0] / blocks[b][0][0] for b in range(1, 13)))
    if n == 16:
        for bit in (1, 2, 4, 8):
            factors = (stats.geometric_mean(blocks[b][m][0] / blocks[b][m ^ bit][0]
                                            for m in masks if m & bit) for b in range(1, 13))
            print(series, "factor", bit, *interval(factors))


for series, n in (("grid", 16), ("tune", 34)):
    for fixture in ("recent", "trained-C"):
        blocks = {}
        with (root / f"{series}-{fixture}.csv").open() as f:
            for i, mask, screened, tickets, seconds, _ in csv.reader(f):
                block = blocks.setdefault(int(i), {})
                assert int(mask) not in block
                block[int(mask)] = (int(tickets) / float(seconds), (screened, tickets))
        report(f"{series}-{fixture}", blocks, n)

tables = {0: {}, 3: {}}
with (root / "narrow.csv").open() as f:
    for table, i, mask, offset, length, seconds, _, digest in csv.reader(f):
        block = tables[int(table)].setdefault(int(i), {})
        assert int(mask) not in block
        block[int(mask)] = (int(length) / float(seconds), (offset, length, digest))
for table, blocks in tables.items():
    report(f"builder-{table}", blocks, 16)
