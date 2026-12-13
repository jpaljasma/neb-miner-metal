"""Replay or score the M1 Max final-layer and convolution experiments."""
import argparse
import asyncio
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "2026-12-13-matrix-inputs"
SCREENS = {"matrix": ("e", b"NEB-20261213-register-tail-"),
           "vector": ("v", b"NEB-20261213-vector-conv-")}


def score(holdout):
    check = runpy.run_path(str(PREVIOUS / "score.py"))["check"]
    for name, (factor, _) in SCREENS.items():
        check(HERE / f"{name}.jsonl", ["hf-15899"], ["stock", "t", factor, "t" + factor], 8)
    check(holdout, ["trained-C", "rpc-23729"], ["stock", "tv"], 24)


def replay(args):
    run = runpy.run_path(str(PREVIOUS / "replay.py"))["run"]
    factor, seed = SCREENS["vector" if args.stage == "holdout" else args.stage]
    both = "t" + factor
    orders = [("stock", "t", both, factor), ("t", factor, "stock", both),
              (factor, both, "t", "stock"), (both, "stock", factor, "t")]
    if args.stage != "holdout":
        args.stage = "discovery"
    asyncio.run(run(args, seed_prefix=seed, candidate=both, orders=orders))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("score").add_argument("--holdout", type=Path, default=HERE / "confirm.jsonl")
    for stage in (*SCREENS, "holdout"):
        command = commands.add_parser(stage)
        command.add_argument("binaries", type=Path)
        command.add_argument("dataset", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "score":
        score(args.holdout)
    else:
        replay(args)
