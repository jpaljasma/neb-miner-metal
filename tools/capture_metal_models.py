"""Capture public Suprnova weights and optionally a private job for offline Metal replay."""
import argparse
import asyncio
import base64
from contextlib import ExitStack
from decimal import Decimal, DecimalException
import json
import os
from pathlib import Path
import secrets
import struct

from test_metal_stratum import ROOT, U256_MAX, job_frame, open_pool, request


def save_capture(dest, slot, model, height, job=None):
    dest.mkdir(parents=True, exist_ok=True)
    job_path = dest / f"slot-{slot}.job"
    header_path = dest / f"slot-{slot}.header"
    if header_path.is_symlink() or header_path.exists():
        raise FileExistsError("a replay header already exists for this slot")
    outputs = {
        dest / f"slot-{slot}.bin": model[1],
        dest / f"slot-{slot}.hash": model[0].encode(),
        dest / f"slot-{slot}.height": str(height).encode(),
    }
    if job is None:
        if job_path.is_symlink() or job_path.exists():
            raise FileExistsError("a private capture already exists for this slot")
        for path, data in outputs.items():
            path.write_bytes(data)
        return

    # Reserve the job and its matching weights before writing, with no overwrite.
    outputs = {job_path: job, **outputs}
    files = {}
    try:
        with ExitStack() as stack:
            for path in outputs:
                stream = open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))
                files[path] = stack.enter_context(stream)
            for path, stream in files.items():
                stream.write(outputs[path])
    except OSError:
        for path in files:
            path.unlink(missing_ok=True)
        raise


def subscription(result):
    try:
        _, prefix, size = result
        prefix = bytes.fromhex(prefix)
        if len(prefix) == 8 and type(size) is int and size == 8:
            return prefix, size
    except (TypeError, ValueError):
        pass
    raise ValueError("invalid pool subscription for replay capture")


def captured_job(job, subscribed, difficulty):
    prefix, size = subscribed
    # The bridge reserves seven bytes of en2; Job::header uses a zero final byte.
    tag = secrets.token_bytes(size - 1)
    try:
        return job_frame(1, job, prefix + tag, 1, difficulty)
    except (ArithmeticError, struct.error, TypeError, ValueError):
        raise ValueError("invalid pool job for replay capture") from None


async def capture(args):
    reader, writer = await open_pool(args.pool)
    slots = (0, 1) if args.slot is None else (args.slot,)
    models, captured = {}, {slot: set() for slot in slots}
    subscribed, difficulty, authorized = None, None, False
    pending = None
    try:
        request(writer, 1, "mining.subscribe", ["neb-miner-metal/replay"])
        login = (ROOT / ".neb-payout-address").read_text().strip() + "." + args.worker
        request(writer, 2, "mining.authorize", [login, "x"])
        await writer.drain()
        while any(len(seen) < args.per_slot for seen in captured.values()):
            line = await reader.readline()
            if not line:
                raise ConnectionError("pool closed model capture")
            msg = json.loads(line, parse_float=Decimal)
            if msg.get("id") == 2:
                if msg.get("result") is not True:
                    raise ValueError("capture authorization failed")
                authorized = True
            method = msg.get("method")
            if args.with_job:
                if msg.get("id") == 1:
                    subscribed = subscription(msg.get("result"))
                if method == "mining.set_extranonce":
                    raise ValueError("pool changed replay subscription extranonce")
                if method == "mining.set_difficulty":
                    try:
                        difficulty = Decimal(msg["params"][0])
                        if not difficulty.is_finite() or not 1 <= difficulty <= U256_MAX:
                            raise ValueError("invalid replay difficulty")
                    except (DecimalException, TypeError, IndexError):
                        raise ValueError("invalid replay difficulty") from None
            if method == "mining.set_model":
                key, slot, data = msg["params"]
                if slot in captured:
                    raw = base64.b64decode(data, validate=True)
                    if len(raw) == 13000:
                        models[slot] = (key, raw)
            if method == "mining.notify":
                job = msg["params"]
                _, key, slot = job[9:12]
                if (slot in captured and len(captured[slot]) < args.per_slot and key not in captured[slot]
                        and models.get(slot, (None,))[0] == key):
                    # Keep one eligible notification and its matching model until ready.
                    pending = job, models[slot]
            if pending is None or (args.with_job and (not authorized or subscribed is None or difficulty is None)):
                continue
            job, model = pending
            pending = None
            height, key, slot = job[9:12]
            frame = captured_job(job, subscribed, difficulty) if args.with_job else None
            # Keep the original single-pair replay filenames.
            dest = args.directory if args.per_slot == 1 else args.directory / str(len(captured[slot]))
            save_capture(dest, slot, model, height, frame)
            captured[slot].add(key)
            print(f"captured slot {slot} at height {height}", flush=True)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--per-slot", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--slot", type=int, choices=(0, 1))
    parser.add_argument("--with-job", action="store_true", help="save an owner-only slot-N.job in a fresh directory")
    args = parser.parse_args()
    asyncio.run(asyncio.wait_for(capture(args), 240 * args.per_slot))
