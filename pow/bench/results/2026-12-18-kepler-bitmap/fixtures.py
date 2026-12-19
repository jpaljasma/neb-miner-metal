"""Materialize dense public model pairs for the Metal factorial example."""
import argparse
from pathlib import Path
import runpy

BASE = Path(__file__).resolve().parents[1]
dense = runpy.run_path(str(BASE / "2026-12-16-dense-kepler/experiment.py"))
w = dense["w"]


def models(name):
    packed = [(BASE / "2026-12-13-combined-pairs/recent" / f"slot-{i}.bin").read_bytes() for i in (0, 1)]
    mask = bytes.fromhex(dense["MASKS"][{"k27": "k27-6483", "k82": "k82-6209"}[name]])
    packed[0] = packed[0][:-32] + bytes(x ^ y for x, y in zip(packed[0][-32:], mask, strict=True))
    return [(raw, w.blake3_full(b"neb-model-weights" + raw)) for raw in packed]


def jobs(name, block):
    pair = [(w.frame(7, bytes([i]) + digest + raw), digest)
            for i, (raw, digest) in enumerate(models(name))]
    w.fixture_models = lambda _: pair
    w.PUBLIC_SEED = b"bitmap-dense-dec18-full-v1"
    w.HEIGHT = 36530
    w.REGIMES["sparse"] = (1 << 21, 0xA7800000)
    return list(w.job_packets(name, "sparse", block, b"factorial"))[:2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for name in ("k27", "k82"):
        folder = args.destination / name
        folder.mkdir(parents=True, exist_ok=False)
        for slot, (raw, digest) in enumerate(models(name)):
            (folder / f"slot-{slot}.bin").write_bytes(raw)
            (folder / f"slot-{slot}.hash").write_text(digest.hex())
