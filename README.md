# NEB miner for Apple silicon

`neb-miner-metal` mines NEB on the Mac GPU using Metal. Each ticket combines Kepler and TESS results. The CPU verifies every share before submission.

**M1 Max · 200+ MH/s peak · [2.81 MH/W GPU efficiency](docs/metal-mining.md#dashboard)**

The 32-core M1 Max GPU peaked at **208.39 MH/s** and averaged **140.49 MH/s** over 10 h 49 min of active mining. Efficiency was measured separately using GPU energy alone.

**NVIDIA efficiency** from [WhatToMine’s NEB figures](https://www.whattomine.com/coins/484-neb-nebhash/gpus), calculated as hashrate divided by listed card power.

- **RTX 50 series** — RTX 5090 **2.41 MH/W** · RTX 5080 **2.06 MH/W** · RTX 5070 Ti **1.63 MH/W** · RTX 5060 Ti **1.36 MH/W**
- **RTX 40 series** — RTX 4090 **2.39 MH/W** · RTX 4070 Ti Super **2.07 MH/W**

The comparison is approximate. Workloads vary, and the Mac GPU counter excludes CPU and DRAM power.

## Quick start

The launcher requires Python 3.11 or newer.

1. [Download the macOS arm64 ZIP and SHA256SUMS](https://github.com/jpaljasma/neb-miner-metal/releases/latest) into the same folder.
2. Run `shasum -a 256 -c SHA256SUMS` there. Unzip the archive if the check passes.

For either the release or a [source build](docs/metal-mining.md#build-from-source), open Terminal in the folder containing `start-neb.command` and download the dataset once.

```sh
mkdir -p build
curl -fL -o build/neb-datasets.bin https://github.com/SilasEigen/neb/releases/download/v1.0.9/neb-datasets.bin
```

Save your NEB payout address in `.neb-payout-address` next to `start-neb.command`.

## Mine with Suprnova

The launcher defaults to `neb.suprnova.cc:7804` for a 24-hour PPLNS session. Add `--pool-strategy LowestStratumLatency` to compare regions and switch automatically.

**Default settings**

```sh
./start-neb.command
```

**Experimental triple cache**

```sh
./start-neb.command --combined-triples
```

On Apple silicon, six CPU helpers share the GPU tables once both pair tables and the TESS triple table are ready. With Sky off, this improved [two offline M1 Max replays](pow/bench/results/2026-12-16-cpu-assist/README.md) by **2.24% and 2.09%** including startup and a model change.

**Optional Sky Search with four background threads**

```sh
./start-neb.command --combined-triples --sky http://sky.neuralenginebyte.org --sky-threads 4
```

Allow up to 5.35 GiB per triple table plus scratch space. Two tables can coexist during updates. Use `--combined-pairs` to save memory.

When the [dashboard](docs/metal-mining.md#dashboard) offers the shortcut, press **s** to switch between PPLNS and SOLO. Mining pauses briefly while the worker reconnects. The next launch uses your configured port.

Press **q** to close just the dashboard or **Control-C** in the worker window to stop mining.

## M1 Max performance

One live session averaged **119.19 MH/s** during active mining. Sky Search was idle with four threads enabled when the dashboard was captured.

![Edited dashboard view at 10m 28s showing 119.28 MH/s active, 123.67 MH/s peak and 36 accepted shares with no rejections or stales](docs/images/metal-dashboard-combined.png)

*AI-edited dashboard view at 10m 28s. The readings match the original capture.*

A [five-minute offline replay](pow/bench/results/2026-12-13-kepler-batches/README.md) averaged **121.30 MH/s** including startup, with triples and four Sky threads processing synthetic data.

Faster TESS triple construction raised completed tickets per second by **3.04%** and **2.94%** in [two paired offline tests](pow/bench/results/2026-12-15-tess-fold/README.md#whole-worker-confirmation). Both included startup and a model change. The benefit depends on how often the worker rebuilds the table.

[Mining guide](docs/metal-mining.md) · [CPU verification](docs/metal-mining.md#verify-the-build-offline) · [NEB 1.1.0 compatibility](docs/metal-combined-ticket.md) · [Upstream NEB](https://github.com/SilasEigen/neb) · [Apache 2.0](LICENSE)
