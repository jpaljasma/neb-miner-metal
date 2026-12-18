# NEB miner for Apple silicon

Our goal is to build **the most efficient NEB miner, and the best Metal NEB miner for Mac**.

`neb-miner-metal` mines NEB on the Mac GPU using Metal. Each ticket combines Kepler and TESS results. The CPU verifies every share before submission.

On a **32-core M1 Max GPU** with CPU helpers and four Sky Search threads, the miner averaged **193.27 MH/s** over 29 min 54 s and peaked at **207.22 MH/s**. The pool accepted all **88 shares**.

[Quick start](#quick-start) · [Compare efficiency](#neb-hashrates-and-efficiency) · [Dashboard](#m1-max-performance) · [Mining guide](docs/metal-mining.md)

## NEB hashrates and efficiency

The M1 Max dashboard reported **4.98 MH/W** in one [live interval](#m1-max-performance). Its GPU power reading excludes CPU helpers, Sky Search and DRAM.

Suprminer published hashrates at full board power without reporting watts drawn during each run. **Estimated MH/W** divides each rate by a board power limit from an earlier Suprminer test or, for the RTX 5060 Ti, NVIDIA’s rated graphics power. These estimates and the Mac reading use different power baselines.

| GPU | MH/W | MH/s | Power (W) | Workload |
|:---|---:|---:|---:|:---|
| **Apple M1 Max (32 GPU cores)** | **4.98** | **199.48** | **40.0** | [Metal, live interval](#m1-max-performance) |
| NVIDIA RTX 5090 | 4.44 est. | 2,664 | [600][limits] | [Suprminer, typical model][nvidia] |
| NVIDIA RTX 5080 | 3.39 est. | 1,357 | [400][limits] | [Suprminer, typical model][nvidia] |
| NVIDIA RTX 4070 Ti SUPER | 3.16 est. | 900 | [285][limits] | [Suprminer, typical model][nvidia] |
| NVIDIA RTX 5070 Ti | 3.13 est. | 1,097 | [350][limits] | [Suprminer, typical model][nvidia] |
| NVIDIA RTX 5060 Ti | 2.82 est. | 508 | [180][5060ti] | [Suprminer, typical model][nvidia] |
| NVIDIA RTX 3070 | 1.94 est. | 486 | [250][limits] | [Suprminer, typical model][nvidia] |
| AMD Radeon RX 7900 XTX | 1.72 est. | 603 | [350][limits] | [Suprminer, live pool][amd] |
| AMD Radeon RX 9070 XT | 1.35 est. | 458 | [340][limits] | [Suprminer, live pool][amd] |
| AMD Radeon RX 7600 XT | 1.11 est. | 183 | [165][amd-limits] | [Suprminer, live pool][amd] |
| AMD Instinct MI50 | 0.72 est. | 162 | [225][amd-limits] | [Suprminer, live pool][amd] |

[nvidia]: https://github.com/ocminer/suprminer/releases/tag/v1.9.94
[amd]: https://github.com/ocminer/suprminer/releases/tag/v1.9.97
[limits]: https://github.com/ocminer/suprminer/releases/tag/v1.9.60
[amd-limits]: https://github.com/ocminer/suprminer/blob/main/docs/benchmarks/neb-1.9.59-amd.md
[5060ti]: https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/

[Suprminer v1.9.94][nvidia] replayed recorded blocks on NVIDIA cards. The same RTX 3070 ran at **201 MH/s** on a heavy model and **606 MH/s** on a light one. [Suprminer v1.9.97][amd] mined live on AMD cards. Both tests ran on Linux.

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

The miner screened **1.707 billion nonces per second** in the latest interval. Of those, **11.69%** qualified for both models. The dashboard showed **199.48 MH/s** and **4.98 MH/W** at **40.0 W**. The [GPU power counter](docs/metal-mining.md#dashboard) excludes CPU, Sky Search and DRAM power.

<details>
<summary>Earlier sessions and GPU efficiency</summary>

An earlier M1 Max session averaged **140.49 MH/s** over 10 h 49 min and peaked at **208.39 MH/s**. A separate GPU efficiency reading was **2.81 MH/W**. Another session averaged **119.19 MH/s** with four Sky threads enabled.

[WhatToMine’s NEB figures](https://www.whattomine.com/coins/484-neb-nebhash/gpus) use different hashrates and list card power. Dividing each listed rate by its corresponding watts gives the estimates below. The power measurements differ from the Mac GPU counter.

| NVIDIA GPU | WhatToMine estimate (MH/W) |
|:---|---:|
| RTX 5090 | 2.41 |
| RTX 4090 | 2.39 |
| RTX 4070 Ti SUPER | 2.07 |
| RTX 5080 | 2.06 |
| RTX 5070 Ti | 1.63 |
| RTX 5060 Ti | 1.36 |

</details>

<details>
<summary>Offline M1 Max benchmarks</summary>

- A [five-minute replay](pow/bench/results/2026-12-13-kepler-batches/README.md) averaged **121.30 MH/s** including startup, with triples and four Sky threads processing synthetic data.
- Faster [TESS triple construction](pow/bench/results/2026-12-15-tess-fold/README.md#whole-worker-confirmation) raised throughput by **3.04%** and **2.94%** in two tests that included startup and a model change. The gain depends on how often the worker rebuilds the table.
- With Sky off, [six CPU helpers](pow/bench/results/2026-12-16-cpu-assist/README.md) improved throughput by **2.24%** and **2.09%** in two replays that included startup and a model change.

</details>

[Mining guide](docs/metal-mining.md) · [CPU verification](docs/metal-mining.md#verify-the-build-offline) · [NEB 1.1.0 compatibility](docs/metal-combined-ticket.md) · [Upstream NEB](https://github.com/SilasEigen/neb) · [Apache 2.0](LICENSE)
