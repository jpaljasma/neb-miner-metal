"""Resolve and compare the pool configuration used by the macOS launcher."""

import json
from pathlib import Path
import sys

from metal_pool_endpoints import STRATEGIES, pool_endpoints
from suprnova_stats import official_pool


DEFAULT_POOL = "stratum+tcp://neb.suprnova.cc:7804"


def configured_pools(explicit, strategy, pool_file, *, strategy_explicit=False):
    if strategy not in STRATEGIES:
        raise ValueError(f"Pool strategy must be one of {', '.join(STRATEGIES)}.")
    if explicit:
        return pool_endpoints(explicit), "-"
    try:
        lines = tuple(line.strip() for line in pool_file.read_text().splitlines() if line.strip())
    except FileNotFoundError:
        lines = ()
    if lines and (len(lines) > 1 or not official_pool(lines[0])):
        return pool_endpoints(lines), "-"

    # A single official URL selects a transport and port. Keep TLS, SOLO
    # and nonstandard difficulty templates on their own port.
    template = lines[0] if lines else DEFAULT_POOL
    candidates = pool_endpoints(template=template)
    if not strategy_explicit and DEFAULT_POOL in candidates:
        candidates = (DEFAULT_POOL,)
    return candidates, pool_endpoints(lines)[0] if lines else "-"


def legacy_pool(command):
    args = command.split()
    if any(arg.split("=", 1)[0] in ("--pool-template", "--pool-strategy") for arg in args):
        raise ValueError("Could not determine the running worker's pool configuration.")
    pools = [args[i+1] if arg == "--pool" and i+1 < len(args) else arg.partition("=")[2]
             for i, arg in enumerate(args) if arg.split("=", 1)[0] == "--pool"]
    if len(pools) != 1:
        raise ValueError("Could not determine the running worker's pool configuration.")
    return pool_endpoints(pools)


def running_pools(log, command, strategy, strategy_explicit, legacy, configured, worker, trace=False):
    with log.open() as stream:
        start = json.loads(stream.readline())
    if not isinstance(start, dict) or start.get("event") != "start":
        raise ValueError("Could not read the running worker's configuration.")
    if trace and start.get("trace_tess_shares") is not True:
        raise ValueError("A worker is already running without TESS share tracing. Stop it before enabling tracing.")
    stats_worker = start.get("worker") == worker
    mismatch = "A worker is already running with different pool options. Stop it before changing the pool or strategy."
    if "pool_endpoints" not in start and "pool_strategy" not in start:
        actual = legacy_pool(command)
        if strategy_explicit or (actual != configured and actual != (legacy,)):
            raise ValueError(mismatch)
        return actual, stats_worker
    endpoints = start.get("pool_endpoints")
    actual_strategy = start.get("pool_strategy")
    if (not isinstance(endpoints, list) or not endpoints or not all(isinstance(url, str) for url in endpoints)
            or actual_strategy not in STRATEGIES):
        raise ValueError("Could not verify the running worker's pool configuration.")
    actual = pool_endpoints(endpoints)
    if actual != configured or (strategy_explicit and actual_strategy != strategy):
        raise ValueError(mismatch)
    return actual, stats_worker


if __name__ == "__main__":
    action, *values = sys.argv[1:]
    try:
        if action in ("configure", "configure-regional"):
            strategy, *explicit = values
            endpoints, old_pool = configured_pools(explicit, strategy, Path(".neb-pool-url"),
                                                    strategy_explicit=action == "configure-regional")
            print(old_pool, *endpoints, sep="\n")
        elif action == "running":
            log, command, strategy, strategy_explicit, old_pool, worker, trace, *requested = values
            endpoints, stats_worker = running_pools(Path(log), command, strategy, strategy_explicit == "1", old_pool,
                                                    tuple(requested), worker, trace == "1")
            print(int(stats_worker), *endpoints, sep="\n")
        elif action == "official":
            sys.exit(0 if values and all(map(official_pool, values)) else 1)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
