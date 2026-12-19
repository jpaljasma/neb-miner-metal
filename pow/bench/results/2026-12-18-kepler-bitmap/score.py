"""Recompute the public paired results without dependencies or a GPU."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, mean, stdev

HERE = Path(__file__).resolve().parent
T = {8: 2.364624252, 16: 2.131449546, 24: 2.06865761}


def interval(ratios):
    logs = [math.log(x) for x in ratios]
    mu = mean(logs)
    radius = T[len(logs)] * stdev(logs) / math.sqrt(len(logs))
    return tuple(100 * math.expm1(x) for x in (mu, mu - radius, mu + radius))


def compare(label, baseline, candidate):
    gain, low, high = interval(c / b for b, c in zip(baseline, candidate, strict=True))
    print(f"{label:18} {geometric_mean(baseline):7.4f} -> {geometric_mean(candidate):7.4f} MH/s "
          f"{gain:+.3f}% [{low:+.3f}, {high:+.3f}]")
    return low > 0.25


def dispatch(model, phase):
    n, masks = (16, list(range(16))) if phase == "grid" else (24, [0, 2])
    blocks = defaultdict(dict)
    with (HERE / "dispatch.csv").open() as f:
        for row in csv.DictReader(f):
            if row["model"] != model or row["phase"] != phase:
                continue
            block, mask = int(row["block"]), int(row["mask"])
            assert mask not in blocks[block]
            assert int(row["screened"]) == (2 if phase == "grid" else 6) * 2**24
            blocks[block][mask] = int(row["completed"]), float(row["seconds"])
    assert sorted(blocks) == list(range(n + 1))
    for group in blocks.values():
        assert sorted(group) == masks
        for flag in (0, 2):
            assert len({v[0] for m, v in group.items() if m & 2 == flag}) == 1
        assert group[2][0] >= group[0][0]
    # Block zero warms each pipeline.
    rates = {m: [blocks[b][m][0] / blocks[b][m][1] / 1e6 for b in range(1, n + 1)] for m in masks}
    passed = {}
    for mask in masks[1:]:
        passed[mask] = compare(f"{model} {phase} {mask}", rates[0], rates[mask])
    return passed[2]


def worker(model):
    rows = [json.loads(line) for line in (HERE / "worker.jsonl").read_text().splitlines()]
    rows = [v for v in rows if v["fixture"] == model]
    first = 101 if model == "k27" else 201
    assert len(rows) == 16
    assert len({r["job_hash"] for r in rows}) == 8
    rates = {"stock": [], "candidate": []}
    for i in range(8):
        pair = rows[2*i:2*i+2]
        assert [r["arm"] for r in pair] == (["candidate", "stock"] if i % 2 == 0 else ["stock", "candidate"])
        stock, candidate = sorted(pair, key=lambda x: x["arm"] == "candidate")
        assert stock["job_hash"] == candidate["job_hash"]
        assert set(stock["hits"][1]) <= set(candidate["hits"][1])
        for r in pair:
            assert r["n"] == first + i and r["screened"] == 2**33 and r["tickets"] > 0
            assert r["ready"] == 2 and r["triple_ready"] == 1 and r["sky_started"] > 0
            assert r["audits"] and not r["unsent_at_close"] and r["bitmap"] == (r["arm"] == "candidate")
            assert all(hits == sorted(set(hits)) for hits in r["hits"])
            assert sum(map(len, r["hits"])) == r["shares"] == len(r["times_ns"])
            rates[r["arm"]].append(r["tickets"] / r["elapsed"] / 1e6)
    for arm in rates:
        samples = [r for r in rows if r["arm"] == arm]
        assert len({r["binary"] for r in samples}) == 1
        print(model, arm, "shares / Sky batches / audits", *(sum(r[k] for r in samples)
              for k in ("shares", "sky_batches", "audits")))
    return compare(model + " full worker", rates["stock"], rates["candidate"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    tests = []
    for workload in ("k27", "k82"):
        dispatch(workload, "grid")
        tests.extend((dispatch(workload, "confirm"), worker(workload)))
    raise SystemExit(0 if all(tests) else 1)
