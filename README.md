# NEB miner for Apple silicon

**The most efficient NEB miner, and the best Metal NEB miner for Mac.**

`neb-miner-metal` mines NEB on the Mac GPU using Metal. Each ticket combines Kepler and TESS results. The CPU verifies every share before submission.

Across four sessions on a **32-core M1 Max GPU**, the miner averaged **145.86 MH/s** over 4 h 44 min of wall time. The pool accepted 870 shares and rejected 3 (0.34%). Summing the difficulty of accepted shares and dividing by elapsed time gave **145.88 MH/s**.

[Quick start](#quick-start) · [Compare efficiency](#neb-hashrates-and-efficiency) · [Dashboard](#m1-max-performance) · [Mining guide](docs/metal-mining.md)

## NEB hashrates and efficiency

### Apple M1 Max

The four sessions used [build f6db854](https://github.com/jpaljasma/neb-miner-metal/commit/f6db8545a31e16cc0c6294c3779d8966a17f6543) on 17–18 December 2026 with four Sky Search threads configured. Wall time includes startup, reconnects and ten benchmark pauses. The three sessions without benchmark pauses averaged **159.51 MH/s** over 2 h 02 min.

The miner averaged **144.83 MH/s** over 304 seconds. The table uses completed tickets and macOS energy readings from that same interval.

| Components measured | Mean power | MH/W |
|:---|---:|---:|
| GPU only | 30.53 W | 4.74 |
| CPU and GPU | 40.36 W | 3.59 |

The counters include other apps and exclude DRAM and power supply losses. Sky Search recorded no accepted batches during the sample. The four sessions lack continuous power readings.

### Eight miners on NVIDIA RTX PRO 6000 Blackwell

[SuprBench](https://www.suprnova.cc/suprbench/neb/261211001/) ran each miner on a separate 96 GB card for the same 24 hours on 10–11 December 2026. The test covered 1,412 blocks and sampled board power every second. Each row reflects the miner and its pool. The Mac ran on different blocks and used different power counters, so these results cannot establish a ranking across platforms.

| Miner | MH/W | MH/s | Mean board power | Rate uncertainty (95%) |
|:---|---:|---:|---:|---:|
| Suprminer 1.9.86 + two prereleases | 3.86 | 2,309.1 | 598.6 W | ±4.22% |
| WildRig 1.0.11 beta | 3.78 | 2,265.6 | 599.7 W | ±0.94% |
| GB Miner 1.3.2 | 3.73 | 2,225.8 | 597.5 W | ±2.32% |
| INVminer 2.2.0.58 | 3.52 | 2,108.0 | 598.6 W | ±1.88% |
| BzMiner v100.94 | 3.09 | 1,800.2 | 583.1 W | ±2.24% |
| Aria Energy NEB 4.3.0 | 2.98 | 1,788.6 | 599.6 W | ±3.05% |
| SRBMiner-MULTI 3.9.4 | 2.68 | 1,513.7 | 564.2 W | ±4.13% |
| FreeForGem 1.8.12 | 2.04 | 1,130.6 | 554.0 W | ±2.34% |

[SuprBench’s results](https://suprplorer.cc/neb/benchmarks) use share difficulty per second. MH/W divides that rate by mean board power using the [unrounded data](https://www.suprnova.cc/suprbench/neb/261211001/data.json). The top three rate intervals overlap.

Suprnova ran the benchmark and updated its own miner twice during the test. For INVminer, the organizers used miner logs and pool counters. For Aria, they counted submissions and used the miner’s reject counter.

<details>
<summary>Other NVIDIA and AMD cards</summary>

[Suprminer 1.9.94](https://github.com/ocminer/suprminer/releases/tag/v1.9.94) replayed a typical model at 2,664 MH/s on an RTX 5090, 1,357 MH/s on an RTX 5080 and 508 MH/s on an RTX 5060 Ti. [Suprminer 1.9.97](https://github.com/ocminer/suprminer/releases/tag/v1.9.97) reported 603 MH/s on an RX 7900 XTX and 458 MH/s on an RX 9070 XT in pool tests. Neither release reports average power for those runs. [WhatToMine](https://www.whattomine.com/coins/484-neb-nebhash/gpus) lists separate estimates.

</details>

## Quick start

The launcher requires Python 3.11 or newer.

1. [Download the macOS arm64 ZIP and SHA256SUMS](https://github.com/jpaljasma/neb-miner-metal/releases/latest) into the same folder.
2. Run `shasum -a 256 -c SHA256SUMS` there. Unzip the archive if the check passes.

For the dashboard and thermal controls shown below, [build from source](docs/metal-mining.md#build-from-source). For either installation, open Terminal in the folder containing `start-neb.command` and download the dataset once.

```sh
mkdir -p build
curl -fL -o build/neb-datasets.bin https://github.com/SilasEigen/neb/releases/download/v1.0.9/neb-datasets.bin
```

Save your NEB payout address in `.neb-payout-address` next to `start-neb.command`.

## Mine with Suprnova

Run one of these commands. On the current main branch, the launcher defaults to `neb.suprnova.cc:7804` for a 24-hour PPLNS session. Add `--pool-strategy LowestStratumLatency` to compare regions and switch automatically.

**Default settings**

```sh
./start-neb.command
```

**Experimental triple cache**

```sh
./start-neb.command --combined-triples
```

Allow up to 5.35 GiB per triple table plus scratch space. Two tables can coexist during updates. Use `--combined-pairs` to save memory.

**Triple cache and four Sky Search threads**

```sh
./start-neb.command --combined-triples --sky http://sky.neuralenginebyte.org --sky-threads 4
```

On the current main branch, up to six CPU helpers scan alongside the GPU once both pair tables and the TESS triple table are ready. Add [`--thermal-helpers`](docs/metal-mining.md#experimental-caches) to either triples command to lower the cap during sustained GPU thermal control. [Sky Search](docs/metal-mining.md#optional-tess-sky-search) keeps its own thread limit.

When the [dashboard](docs/metal-mining.md#dashboard) offers the shortcut, press **s** to switch between PPLNS and SOLO. Mining pauses briefly while the worker reconnects. The next launch uses your configured port.

Press **q** to close just the dashboard or **Control-C** in the worker window to stop mining.

## M1 Max performance

![M1 Max dashboard showing 193.27 MH/s active average, 207.22 MH/s peak, 88 accepted shares, no rejections or stales and 3,202 Sky Search curves in 50 batches](docs/images/metal-dashboard-combined.png)

With CPU helpers and four Sky Search threads configured, the miner averaged **193.27 MH/s** over the first 29 min 54 s and peaked at **207.22 MH/s**. The pool accepted all 88 shares in that window.

The last interval in the screenshot shows **199.48 MH/s** and **4.98 MH/W** at **40.0 W**. The [GPU power counter](docs/metal-mining.md#dashboard) excludes CPU helpers, Sky Search and DRAM.

<details>
<summary>Offline M1 Max benchmarks</summary>

- With tables ready, [Kepler screening](pow/bench/results/2026-12-21-kepler-screen/README.md) improved combined throughput by **0.81%** across 16 model pairs. Another app used Metal during the replay, so the estimate is provisional.
- A [five-minute replay](pow/bench/results/2026-12-13-kepler-batches/README.md) averaged **121.30 MH/s** including startup, with triples and four Sky threads processing synthetic data.
- Faster [TESS triple construction](pow/bench/results/2026-12-15-tess-fold/README.md#whole-worker-confirmation) raised throughput by **3.04%** and **2.94%** in two tests that included startup and a model change. The gain depends on how often the worker rebuilds the table.
- With Sky off, [six CPU helpers](pow/bench/results/2026-12-16-cpu-assist/README.md) improved throughput by **2.24%** and **2.09%** in two replays that included startup and a model change.

</details>

[Mining guide](docs/metal-mining.md) · [CPU verification](docs/metal-mining.md#verify-the-build-offline) · [NEB 1.1.0 compatibility](docs/metal-combined-ticket.md) · [Upstream NEB](https://github.com/SilasEigen/neb) · [Apache 2.0](LICENSE)
