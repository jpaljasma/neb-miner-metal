"""Recompute paired discovery changes and verify all published counts and digests."""
import csv
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def report(label, blocks, arms, last):
    assert set(blocks) == set(range(last + 1))
    for block in blocks.values():
        assert set(block) == set(arms)
        assert len({value for value, _ in block.values()}) == 1
    print(label)
    for arm in arms:
        changes = [math.log(block[arm][1] / block[0][1]) for n, block in blocks.items() if n]
        print(f"  mask {arm:2}  {100 * math.expm1(mean(changes)):+.3f}%")


def read(path, builders=False):
    groups = {}
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if builders:
                group, n, arm, start, length, elapsed, rate, digest = row
                key = start, length, digest
            else:
                n, arm, screened, tickets, elapsed, rate = row
                group, key = path.stem, (screened, tickets)
            block = groups.setdefault(group, {}).setdefault(int(n), {})
            assert int(arm) not in block and float(elapsed) > 0 and float(rate) > 0
            block[int(arm)] = key, float(rate)
    return groups


if __name__ == "__main__":
    for fixture in ("recent", "trained-C", "rpc-23729"):
        for label, blocks in read(HERE / f"screen-{fixture}.csv").items():
            report(label, blocks, range(16), 10)
    builds = read(HERE / "builders.csv", builders=True)
    for variant, name in (("0", "Kepler pairs"), ("3", "TESS triples")):
        report(name, builds[variant], (0, 1, 3, 5, 7, 8, 9, 11, 13, 15), 12)
