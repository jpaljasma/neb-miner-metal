"""Coordinate one timed local trial with an already running supervisor."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
import secrets
import signal
import time


def events(path, offset):
    with path.open("rb") as stream:
        stream.seek(offset)
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


async def wait_until(path, offset, check, seconds):
    async with asyncio.timeout(seconds):
        while not check(events(path, offset)):
            await asyncio.sleep(0.4)


def fresh(rows):
    kinds = {r["event"] for r in rows}
    work = [r["attempts"] for r in rows if r["event"] == "sample" and not r["mismatches"] and not r["fallbacks"]]
    return {"resuming", "miner_started", "authorized", "job"} <= kinds and len(work) >= 2 and work[-1] > work[0]


@asynccontextmanager
async def timed_trial(log, event):
    if log is None:
        yield
        return
    log = log.resolve(strict=True)
    inactive = ("No running baseline found in this log. Use --trial-30m without a log if mining "
                "has stopped, or supply the active supervisor's events.jsonl.")
    if log.name != "events.jsonl" or not log.parent.name.startswith("pool-") or time.time()-log.stat().st_mtime > 30:
        raise RuntimeError(inactive)
    previous = events(log, 0)
    last = next((r for r in reversed(previous)
                 if r.get("event") in {"start", "miner_started", "miner_reaped", "summary"}), {})
    pid = last.get("pid")
    if last.get("event") != "miner_started" or type(pid) is not int or pid <= 0:
        raise RuntimeError(inactive)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        raise RuntimeError(inactive) from None
    pause = log.parent / "PAUSE"
    token = secrets.token_hex(16)
    loop = asyncio.get_running_loop()
    signals = (signal.SIGHUP, signal.SIGTERM)
    for sig in signals:
        loop.add_signal_handler(sig, asyncio.current_task().cancel)
    try:
        offset = log.stat().st_size
        with pause.open("x") as stream:
            stream.write(token)
        try:
            await wait_until(log, offset, lambda rows: any(r["event"] == "paused" for r in rows) and
                             any(r["event"] == "miner_reaped" and r["pid"] == pid for r in rows), 32)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError("Original GPU process still present")
            event("baseline_paused")
            yield
        finally:
            # Do not depend on the log still being readable to release our pause.
            if pause.exists() and pause.read_text() == token:
                try:
                    offset = log.stat().st_size
                finally:
                    pause.unlink()
                event("baseline_released")
                await wait_until(log, offset, fresh, 65)
                event("baseline_work_verified")
    finally:
        for sig in signals:
            loop.remove_signal_handler(sig)
