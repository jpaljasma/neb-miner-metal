"""Replay public headers on a single exclusive Metal device. Never controls a live miner."""
import argparse
import asyncio
import json
import struct
import time

from fixtures import dense, jobs, w

bench = dense["replay"]["bench"]


async def visit(binary, dataset, packets, port):
    dense["replay"]["exclusive"]()
    original = w.read_frame
    hits = [[], []]
    rolls = []
    times = []
    start = None

    async def read(reader):
        nonlocal start
        kind, payload = await original(reader)
        if kind == 1:
            start = time.monotonic_ns()
        elif kind == 6:
            serial, nonce = w.PAIR.unpack(payload)
            assert serial == len(rolls) + 1
            hits[serial - 1].append(nonce)
            times.append(time.monotonic_ns() - start)
        elif kind == 8:
            assert payload == struct.pack("<Q", len(rolls) + 1)
            rolls.append(time.monotonic_ns() - start)
            if len(rolls) == 2:
                raise TimeoutError
        return kind, payload

    w.read_frame = read
    try:
        result = await bench["trial"](binary, dataset, packets, port, "triples", 25, [])
    finally:
        w.read_frame = original
    assert result["screened"] == 2**33 and not result["unsent_at_close"]
    assert all(row == sorted(set(row)) for row in hits)
    assert result["ready"] == 2 and result["triple_ready"] == 1
    assert result["shares"] == sum(map(len, hits))
    result.update(hits=hits, times_ns=times, roll_ns=rolls)
    return result


async def run(args):
    assert dense["replay"]["digest"](args.dataset) == w.DATASET_SHA256
    pair = jobs(args.model, args.block)
    async with await asyncio.start_server(bench["replay"]["sky"], "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        results = {}
        for arm in (("candidate", "stock") if args.block % 2 else ("stock", "candidate")):
            binary = getattr(args, arm)
            result = await visit(binary, args.dataset, pair, port)
            result.update(arm=arm, n=args.block, fixture=args.model, job_hash=dense["worker"]["packet_hash"](pair),
                          binary=dense["replay"]["digest"](binary))
            results[arm] = result
            print(json.dumps(result), flush=True)
        assert set(results["stock"]["hits"][1]) <= set(results["candidate"]["hits"][1])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", choices=("k27", "k82"))
    parser.add_argument("block", type=int)
    asyncio.run(run(parser.parse_args()))
