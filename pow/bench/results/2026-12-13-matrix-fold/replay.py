"""Replay the confirmation on M1 Max using two release builds and a local work service."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path

WORKER = Path(__file__).resolve().parents[1] / "2026-12-04-combined-inputs/replay-worker.py"


async def replay(args):
    spec = importlib.util.spec_from_file_location("worker", WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.JOB_COUNT = 6
    verify_worker = worker.verify_worker

    def verify_matrix(log, *params):
        verify_worker(log, *params)
        if "128-column FP16 matrix" not in log or "matrix unavailable" in log:
            raise worker.ReplayError("Missing matrix pipeline")

    worker.verify_worker = verify_matrix
    with args.dataset.open("rb") as dataset:
        if hashlib.file_digest(dataset, "sha256").hexdigest() != worker.DATASET_SHA256:
            raise worker.ReplayError("Dataset checksum mismatch")
    binaries = {"stock": args.control.resolve(), "r": args.candidate.resolve()}
    with args.output.open("x") as output:
        for index in range(24):
            fixtures = worker.FIXTURES if index % 2 == 0 else worker.FIXTURES[::-1]
            for fixture in fixtures:
                order = ("stock", "r") if (index + worker.FIXTURES.index(fixture)) % 2 == 0 else ("r", "stock")
                packets = tuple(worker.job_packets(fixture, "sparse", index + 1, b"NEB-20261213-matrix-holdout"))
                # Both workers use the existing auto-routed input path at difficulty 65,536.
                runs = {arm: await worker.replay(binaries[arm], args.dataset, packets, "prepared", "sparse")
                        for arm in order}
                if runs["stock"][0] != runs["r"][0]:
                    raise worker.ReplayError("Ordered shares, solutions or ticket counts differ")
                fingerprint = hashlib.sha256(json.dumps(runs["stock"][0]).encode()).hexdigest()
                row = dict(fixture=fixture, block=index + 1, order=order,
                           measurements={arm: runs[arm][1] for arm in order}, parity_sha256=fingerprint)
                print(json.dumps(row), file=output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "dataset", "output"):
        parser.add_argument(name, type=Path)
    asyncio.run(replay(parser.parse_args()))
