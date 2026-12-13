"""Exploratory cache timing with diagnostic samples, excluded from confirmation."""
import argparse
import asyncio
import json
from pathlib import Path
import replay


async def measure(args):
    replay.exclusive()
    assert replay.digest(args.dataset) == replay.w.DATASET_SHA256
    jobs = replay.packets("recent", args.block, True)
    bench = replay.bench
    async with await asyncio.start_server(bench["replay"]["sky"], "127.0.0.1", 0) as sky:
        with args.output.open("x") as out:
            for arm in args.arms:
                replay.exclusive()
                binary = args.control if arm == "control" else args.candidate
                timeline = []
                visit = await bench["trial"](binary.resolve(), args.dataset, jobs,
                                             sky.sockets[0].getsockname()[1], arm, args.seconds, timeline)
                visit.update(fixture="recent", block=args.block, arm=arm, sha256=replay.digest(binary),
                             timeline=timeline, rate=visit["tickets"]/visit["elapsed"]/1e6)
                print(json.dumps(visit), file=out, flush=True)
                print(arm, "full visit MH/s", round(visit["rate"], 2), flush=True)
                ready = [p["at"] for p in timeline if "ready" in p]
                if len(ready) == (3 if arm == "triples" else 2):
                    warm = [p for p in timeline if "tickets" in p and p["at"] >= max(ready)]
                    if len(warm) >= 2:
                        speed = (warm[-1]["tickets"]-warm[0]["tickets"])/(warm[-1]["at"]-warm[0]["at"])
                        print(arm, "ready seconds", round(max(ready), 2),
                              "warm MH/s", round(speed/1e6, 2), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Replay requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate", "dataset", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("block", type=int)
    parser.add_argument("seconds", type=int)
    parser.add_argument("arms", nargs="+", choices=replay.ARMS)
    asyncio.run(measure(parser.parse_args()))
