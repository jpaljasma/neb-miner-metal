"""Verify all matched visits and score their paired log-rate changes."""
from pathlib import Path
import argparse
import json
import math
import statistics

from replay import ARMS, HOLDOUTS, ROLL, packets, worker


def elapsed(s, index=1):
    cache = [p["at"] for p in s["timeline"] if p.get("cache","").startswith("Metal TESS triple cache:")]
    ready = [p["at"] for p in s["timeline"] if "triple table ready" in p.get("ready","")]
    assert len(cache) == len(ready) == 2 and cache[0] < ready[0] < cache[1] < ready[1]
    return ready[index] - cache[index]


def score(path, models=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["block"] for row in rows] == list(range(12))
    hashes, step = rows[0]["hashes"], rows[0]["step"]
    assert hashes["candidate"] != hashes["control"] and any(step in group for group in HOLDOUTS)
    assert len({row["jobs"] for row in rows}) == 12
    for i, row in enumerate(rows):
        assert hashes == row["hashes"] and step == row["step"]
        assert tuple(row["order"]) == (ARMS[::-1] if (step+i)%2 else ARMS)
        if models:
            assert row["jobs"] == worker["packet_hash"](packets(models, step, i))
        for arm in ARMS:
            s = row[arm]
            assert s["elapsed"] >= 14 and s["screened"] > s["tickets"] > 0
            assert s["sky_batches"] > 0 and s["audits"] > 0 and s["rolls"] >= ROLL
            assert s["ready"] == 3 and s["triple_ready"] == 2 and elapsed(s) > 0
            count = sum("hidden refresh complete" in p.get("cache","") for p in s["timeline"])
            assert count == 1
            n = next(int(p["cache"].split()[-2]) for p in s["timeline"]
                     if "hidden refresh complete" in p.get("cache", ""))
            assert n == {17: 15493105, 34: 21667475, 25: 20259130, 43: 36539964}[step]
    def rate(s):
        return s["tickets"] / s["elapsed"] / 1e6
    def interval(metric):
        diffs = [math.log(metric(row["candidate"])/metric(row["control"])) for row in rows]
        mean = statistics.mean(diffs)
        half = 2.200985161 * statistics.stdev(diffs) / math.sqrt(len(diffs))
        return tuple(100 * math.expm1(x) for x in (mean, mean-half, mean+half))
    deltas = [math.log(rate(row["candidate"]) / rate(row["control"])) for row in rows]
    paired = [(a + b) / 2 for a, b in zip(deltas[::2], deltas[1::2])]
    lower = statistics.mean(paired) - 2.570582 * statistics.stdev(paired) / math.sqrt(6)
    print(step, "wins", sum(d > 0 for d in deltas), "six-block lower bound %+.3f%%" % (100 * math.expm1(lower)))
    for arm in ARMS:
        group = [row[arm] for row in rows]
        print(step, arm, "cold seconds %.4f" % statistics.geometric_mean(elapsed(v, 0) for v in group))
        print(step, arm, "MH/s %.4f, refresh %.4fs, Sky %d, audits %d, unsent at close %d" % (
            statistics.geometric_mean(map(rate, group)), statistics.geometric_mean(map(elapsed, group)),
            sum(x["sky_batches"] for x in group), sum(x["audits"] for x in group),
            sum(x["unsent_at_close"] for x in group)))
    change = interval(rate)
    print(step, "throughput %+.3f%% [%+.3f, %+.3f]" % change,
          "refresh time %+.3f%% [%+.3f, %+.3f]" % interval(elapsed))
    return step, hashes, change[1] > 0.25


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="regenerate job hashes from public training steps")
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    results = [score(path, args.models) for path in args.files]
    assert results and all(h == results[0][1] for _, h, _ in results)
    if len(results) > 1:
        assert tuple(s for s, _, _ in results) in HOLDOUTS
    raise SystemExit(0 if all(p for _, _, p in results) else 1)
