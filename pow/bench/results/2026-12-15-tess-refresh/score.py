"""Verify all matched visits and score their paired log-rate changes."""
from pathlib import Path
import json
import math
import statistics
import sys

from replay import ARMS, HOLDOUTS, ROLL, packets, worker, r


def elapsed(s):
    cache = [p["at"] for p in s["timeline"] if p.get("cache","").startswith("Metal TESS triple cache:")]
    ready = [p["at"] for p in s["timeline"] if "triple table ready" in p.get("ready","")]
    assert len(cache) == len(ready) == 2 and cache[0] < ready[0] < cache[1] < ready[1]
    return ready[1] - cache[1]


def score(path, models=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["block"] for row in rows] == list(range(24))
    hashes, step = rows[0]["hashes"], rows[0]["step"]
    assert hashes["candidate"] != hashes["control"] and step in HOLDOUTS
    assert len({row["jobs"] for row in rows}) == 24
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
            assert count == int(arm == "candidate")
    def rate(s):
        return s["tickets"] / s["elapsed"] / 1e6
    def interval(metric):
        diffs = [math.log(metric(row["candidate"])/metric(row["control"])) for row in rows]
        return tuple(100 * math.expm1(x) for x in r["interval"](diffs))
    for arm in ARMS:
        group = [row[arm] for row in rows]
        print(step, arm, "MH/s %.4f, refresh %.4fs, Sky %d, audits %d, unsent at close %d" % (
            statistics.geometric_mean(map(rate, group)), statistics.geometric_mean(map(elapsed, group)),
            sum(x["sky_batches"] for x in group), sum(x["audits"] for x in group),
            sum(x["unsent_at_close"] for x in group)))
    change = interval(rate)
    print(step, "throughput %+.3f%% [%+.3f, %+.3f]" % change,
          "refresh time %+.3f%% [%+.3f, %+.3f]" % interval(elapsed))
    return step, hashes, change[1] > 0.5


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    results = [score(Path(name)) for name in sys.argv[1:]]
    assert results and all(h == results[0][1] for _, h, _ in results)
    if len(results) > 1:
        assert tuple(s for s, _, _ in results) == HOLDOUTS
    sys.exit(0 if all(p for _, _, p in results) else 1)
