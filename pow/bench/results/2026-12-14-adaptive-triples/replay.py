"""Replay the partial cache experiment on independent public headers."""
import asyncio
import os
from pathlib import Path
import runpy
import sys

BASE = Path(__file__).resolve().parents[1] / "2026-12-13-kepler-batches"
worker = runpy.run_path(str(BASE / "replay.py"))
worker["replay"]["w"].PUBLIC_SEED = b"neb-adaptive-triples-holdout-v1"


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Requires assertions")
    if sys.argv[1] == "score":
        results = [worker["score"](Path(p)) for p in sys.argv[2:]]
        assert results and all(h == results[0][1] for _, h, _ in results)
        if sorted(r[0] for r in results) != sorted(worker["FIXTURES"]):
            print("Partial result")
        raise SystemExit(0 if all(ok for _, _, ok in results) else 1)
    # The control at d8d72d8 predates this experimental environment variable.
    os.environ["NEB_ADAPTIVE_TRIPLES_MIB"] = "20480"
    asyncio.run(worker["measure"](*map(Path, sys.argv[1:5]), sys.argv[5]))
