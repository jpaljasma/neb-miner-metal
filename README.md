# Mining NEB on Apple silicon

If you have an Apple silicon Mac, its GPU can contribute to NEB’s Kepler and TESS models. `neb-miner-metal` takes jobs from NEB’s existing work service, computes tickets with Metal, and checks each candidate against the upstream CPU reference before submitting a share. [Upstream NEB](https://github.com/SilasEigen/neb)

We’d like to contribute this backend to NEB. A starting point for upstream review is the exhaustive scanner behind the optional `metal` Cargo feature. Run the offline benchmark below to compare every byte of 8,192 GPU tickets per model against the CPU on the same jobs. The selective pool scanner and terminal dashboard can be evaluated separately. [Metal scanner](node/crates/neb-gpuminer/src/metal_scanner.rs) · [CPU parity benchmark](docs/metal-benchmark.md)

## NEB 1.1.0 compatibility

The mining rule changes at **mainnet height 30,420** (testnet3 height 200). Until then, each job uses one model. From activation, Metal computes a gradient digest for each model and nonce, with a separate ChaCha8 stream per slot. The GPU reads the two digests from unified memory, hashes them with the header key, and checks the full target. The CPU independently verifies each candidate before submission. Together the two models produce one ticket per nonce. [Upstream release](https://github.com/SilasEigen/neb/releases/tag/v1.1.0) · [Combined ticket specification](spec/combined-ticket.md) · [Metal compatibility checks](docs/metal-combined-ticket.md)

For a direct connection, use a 1.1.0-compatible node. For pool mining, the adapter recognizes the documented mainnet `neb-pool/1` jobs that identify both sets of weights. Suprnova’s positional jobs now carry the same combined set: the two weights hashes and their two dataset slots occupy the positions that named one model before activation. The adapter mines those jobs, and a CPU-verified combined share from them was accepted on the live pool at height 31,126. A positional job that still names a single model at or above the activation height is refused so the adapter waits for compatible work. [Pool specification](spec/pool.md) · [Suprnova protocol](https://neb.suprnova.cc/CoinInfos.html#stratum)

## Combined-ticket benchmarks on M1 Max

With four Sky Search threads processing synthetic light curves, the M1 Max worker gained **14.24%** (95% CI +10.90% to +17.68%) and **16.96%** (+12.94% to +21.13%) on two held-out model pairs. The matrix kernel now loads input columns directly into registers and uses 128 threads per nonce. [Paired measurements and replay](pow/bench/results/2026-12-13-matrix-inputs/README.md)

At share difficulty **65,536 or higher**, the M1 Max prepares the nonce key once on the GPU and reuses it across both model slots and the ticket finish. Against the release that already finished tickets on Metal, full-worker throughput rose **10.53%** (90% CI +8.70% to +12.39%) and **14.77%** (+11.80% to +17.82%) on two held-out model pairs at the cutoff. The worker used about **90.5% fewer CPU cycles per completed ticket**. Easier combined jobs use the existing CPU input preparation. [Worker rates, controls and raw measurements](pow/bench/results/2026-12-04-combined-inputs/README.md)

### Moving the 96-byte finish to Metal

Offline measurements on the 32-core M1 Max GPU used two held-out trained Kepler and TESS model pairs. The worker rows include steady-state CPU share verification and loopback submission at a deliberately frequent share target. The warm batch rows include both model scans and the BLAKE3 finish. The finish-only row starts with both model digests already computed.

| Workload | CPU finish (tickets/s) | Metal finish (tickets/s) | Paired speedup (95% CI) |
| --- | ---: | ---: | ---: |
| Full worker, HF 15,899 | 146,819 | **152,769** | +4.05% (+2.99% to +5.12%) |
| Full worker, RPC 23,163 | 154,761 | **164,534** | +6.32% (+2.67% to +10.09%) |
| Warm full batch, 16,384 nonces | 623,765 | **780,098** | +25.10% (+23.71% to +26.50%) |
| Warm partial batch, 2,051 nonces | 378,939 | **421,414** | +11.09% (+3.29% to +19.49%) |
| Finish only, digests precomputed | 3,247,418 | **56,254,225** | 17.34× (16.57× to 18.15×) |

Each worker binary completed **786,432 tickets across 48 offline jobs** and returned the same **3,089 CPU-verified shares and 48 test solutions**. The Kepler and TESS benchmarks below use the earlier single-model rule. [Benchmark methods and reproduction steps](pow/bench/results/2026-12-04-combined-finish/README.md) · [Batch measurements](pow/bench/results/2026-12-04-combined-finish/blocks.csv) · [Worker measurements](pow/bench/results/2026-12-04-combined-finish/worker.csv)

## Dense exhaustive mining on M1 Max

On a captured Kepler job that selected exhaustive scanning, the 32-core M1 Max improved from **1.28 to 2.14 MH/s** (+67.24%). Over four matched 16-second visits the miner returned **504 verified shares before the next header arrived**, up from 332. On held-out TESS weights, exhaustive throughput rose from **1.43 to 2.43 MH/s** (+69.57%). That benchmark used 8×8 SIMD-group matrix operations and staged 128 input columns at a time.

The CPU also writes the model’s dense factors straight into the GPU-visible table. Median time from a changed job to the first verified solution fell from **173 to 160 ms on Kepler** and **122 to 107 ms on TESS**. [Matched tickets, share delivery and replay instructions](pow/bench/results/2026-11-29-dense/README.md)

## Two-pass Metal benchmark on M1 Max

For single-model Kepler jobs with **1.5%–1.7% two-row eligibility**, the M1 Max can recover additional verified tickets from three live rows after the pair table qualifies. On the block 23,760 replay, 64 selected rows recovered **11 extra verified shares** across two warmed headers. The two setup-inclusive worker comparisons averaged **+0.23%**; the sustained scanner was **2.51% slower** (90% CI −3.88% to −1.30%). [Three-row measurements and method](pow/bench/results/2026-12-04-kepler-three-row/README.md)

The 32-core M1 Max crossed **100 MH/s on Kepler** and **500 MH/s on TESS** over complete nonce ranges. One GPU dispatch selects tickets and writes them into unified memory. A second dispatch hashes them together. The CPU still verifies every share.

| Fresh trained job | Previous release | Two-pass average | Five-second peak | Measured time |
| --- | ---: | ---: | ---: | ---: |
| Kepler | 97.48 MH/s | **110.70 MH/s** | **113.24 MH/s** | 19.31 s |
| TESS | 464.11 MH/s | **556.20 MH/s** | **559.53 MH/s** | 15.56 s |

On a two-minute replay of the fresh Kepler model, the M1 Max sustained **108.49 MH/s**, up **15.67%** from **93.79 MH/s**. Every complete five-second sample exceeded 100 MH/s, with a peak of **113.70 MH/s**. The two-pass worker returned all 124 control shares plus 20 more.

Each build received the same headers after warm-up. The new kernel improved all ten matched runs across four fixtures per model. Both builds evaluated identical ticket counts and returned the same 368 shares. [All runs, share-delivery latency and replay commands](pow/bench/results/2026-11-29-two-pass/README.md)

On a captured Kepler job where **2.40%** of nonces qualified, two-pass sustained **50.69 MH/s** versus **43.41 MH/s** for the direct kernel on the same held-out nonce range (+16.77%, 95% interval +16.67% to +16.88%). The CPU now uses the GPU’s shared rank map during verification and model turnover. This removed a duplicate allocation and cut rank-map preparation time by **42.5% on Kepler** and **33.6% on TESS** in confirmation runs. [Paired measurements and reproduction commands](pow/bench/results/2026-11-29-low-eligibility/README.md)

## Trained Kepler and TESS jobs on M1 Max

On a 32-core M1 Max GPU with 64 GB of unified memory, we replayed the same trained jobs through our Metal miner and SilasEigen’s v1.0.11 CPU miner using its optimized table engine on all ten CPU cores. The rates count completed tickets per second after warm-up. Metal screens each nonce and counts a ticket only when it can finish the calculation from its lookup tables. [Upstream CPU release](https://github.com/SilasEigen/neb/releases/tag/v1.0.11)

| Trained job | Upstream CPU tickets/s | Selective Metal tickets/s | Metal / CPU |
| --- | ---: | ---: | ---: |
| Kepler A | 314,038 | 56,285,380 | 179.2× |
| Kepler B | 325,972 | 13,365,175 | 41.0× |
| Kepler C | 322,882 | 50,834,135 | 157.4× |
| TESS A | 316,542 | 235,196,324 | 743.0× |
| TESS B | 334,653 | 340,885,038 | 1,018.6× |
| TESS C | 313,064 | 219,328,542 | 700.6× |

The weights matter. On fixture B, Metal completed tickets for 0.72% of screened Kepler nonces and 31.93% of TESS nonces. In a separate exhaustive scan, both engines evaluated every nonce in identical ranges. Metal ran **3.55–4.52× as fast on Kepler** and **3.77–4.06× on TESS**. All **1,179,648** ordered tickets matched byte for byte. [Full benchmark, fixtures and raw measurements](pow/bench/results/2026-11-28-m1-max/README.md) · [Download the full ticket data](https://github.com/jpaljasma/neb-miner-metal/releases/download/bench-m1-max-trained-2026-11-28/m1-max-trained-job-data.zip)

## M1 Max scan speed

On a 32-core M1 Max with 64 GB of unified memory, neb-miner-metal scanned **146.7× as fast on Kepler** and **135.6× as fast on TESS** as `pramonoutomo/neb-metalminer` once each model was loaded. Both miners produced the same 8,192 tickets per model on identical jobs. The table shows median exhaustive scan rates over five passes.

| Model | neb-miner-metal | pramonoutomo/neb-metalminer |
| --- | ---: | ---: |
| Kepler | 695,146 tickets/s | 4,737 tickets/s |
| TESS | 676,496 tickets/s | 4,989 tickets/s |

The two miners make different tradeoffs. This backend spent 306 ms on Kepler and 164 ms on TESS building lookup tables before scanning. Pramonoutomo’s implementation loaded each model in 0.003 ms and computed gradients during the scan. Its public Metal proposal made this same-Mac comparison possible. [Benchmark and replay commands](docs/metal-benchmark.md#matched-metal-scan-on-november-27-2026) · [Upstream Metal proposal](https://github.com/SilasEigen/neb/pull/2)

The trained-model screen can stop the last ChaCha8 round as soon as a nonce has too many live rows for the pair table. In ten-second settled Kepler replays, the M1 Max completed **2.1–4.2% more tickets** across three recorded models. [GPU comparisons and methods](docs/metal-pool-tuning.md#suprminer-1963-and-intel-arc)

On matched two-header jobs, faster model preparation and CPU share checks raised completed throughput from **32.03 to 33.43 MH/s on Kepler** and **292.10 to 310.71 MH/s on TESS**, including startup. Each build ran two seeds on three trained models per slot. [Calculation timings, worker replays and share latency](pow/bench/results/2026-11-29-model-math/README.md)

On the 64 GB M1 Max, the miner preloads the Metal pipelines and prepares gradient rows directly in shared memory. Larger dispatches after table warm-up raised **audited throughput by 5.9–12.2% on Kepler and 10.0–10.9% on TESS** across three recorded model transitions. On a moderately dense Kepler model the exhaustive engine also improved from **0.91 to 1.05–1.06 MH/s**. [GPU utilization, latency and exhaustive replays](docs/metal-pool-tuning.md#feeding-the-m1-max-gpu)

## Pool mining on M1 Max

### Live milestone on November 29, 2026

The 32-core M1 Max GPU with 64 GB of unified memory reached **107.28 MH/s on Kepler** and **478.78 MH/s on TESS** in the live Suprnova dashboard. This snapshot was taken at 15:21:58 UTC with both models at 8.00G share difficulty. [Miner revision `ca25ff3`](https://github.com/jpaljasma/neb-miner-metal/commit/ca25ff336a600d3931c9fb6955d1bddd51dd4dcf)

| Model | Last rate | Active average | Peak | Completed tickets | Active work | Accepted | Stale | Last share ack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kepler | 105.50 MH/s | 89.56 MH/s | 107.28 MH/s | 34,260,619,358 | 382.53 s | 30 | 1 (3.2%) | 140 ms |
| TESS | 469.21 MH/s | 445.06 MH/s | 478.78 MH/s | 94,933,121,575 | 213.30 s | 55 | 1 (1.8%) | 141 ms |

![M1 Max mining dashboard showing Kepler peaking at 107.28 MH/s and TESS at 478.78 MH/s, with active averages and share counts for each model](docs/images/metal-dashboard-2026-11-29.png)

Active averages divide completed tickets by scanner work time. The session included benchmark pauses. The two peak readings came from partial intervals of 0.227 s of active Kepler work and 0.011 s of active TESS work. Kepler also delivered **106.14 MH/s** and **105.85 MH/s** over two consecutive full intervals measured by elapsed wall time. After the snapshot, TESS delivered **494.46 MH/s** over 5.080 s of elapsed wall time, or 494.51 MH/s over its scanner work time. [Dashboard counters](tools/metal_tui.py)

At the snapshot, the dashboard showed 95% GPU usage, 1.10 GiB of GPU memory, an 89°C GPU and a 79°C CPU, with the fan readout at 55%. Miner CPU usage was 8.6% of one core. Sky search had ten threads enabled and was idle.

Later in the same session, release `ca25ff3` completed 2,577,619,875 TESS tickets in 5.015 seconds of wall time, **513.98 MH/s**. This live reading predates the two-pass kernel.

### 30-minute pool benchmark on November 28, 2026

During the first 30 min 02 s of a Suprnova session on November 28, 2026, the M1 Max averaged **56.31 MH/s on Kepler** and **343.67 MH/s on TESS** with ten CPU threads enabled for sky search. Each rate divides completed tickets by the time the pool assigned that model, including setup. [Session report calculator](tools/report_metal_session.py)

| Model | Assigned time | Completed tickets | Accepted shares | Stale shares |
| --- | ---: | ---: | ---: | ---: |
| Kepler | 1,432.72 s | 80,681,538,305 | 40 | 1 |
| TESS | 369.46 s | 126,972,873,616 | 44 | 1 |

The job mix and time spent preparing each model affect the rates seen in a pool session. [Pool tests and tuning](docs/metal-pool-tuning.md)

When a job changes model weights, the GPU builds a lookup table of pair digests. On held-out M1 Max jobs, using one 32-lane SIMD group per pair and simplifying the dense arithmetic cut full table build time from **1.653 to 1.541 s on Kepler** and **270 to 239 ms on TESS**. Across six matched job starts per model, Metal completed **2.10% more Kepler tickets** and **1.06% more TESS tickets** in the first five seconds. [Model-turnover benchmarks](docs/metal-turnover.md#one-simd-group-per-pair)

The miner uses the available CPU cores to prepare new model weights for the GPU. Across two M1 Max replays per model, ten setup threads produced **2.04–2.06× as many Kepler tickets** and **1.29–1.31× as many TESS tickets** as one thread during the first five seconds of a job. [CPU thread benchmark](docs/metal-turnover.md#cpu-threads-during-metal-job-setup)

## Try it on your Mac

Install the Xcode Command Line Tools and a stable arm64 Rust toolchain. From the repository root, build the miner, download the pinned NEB dataset, and run the offline CPU and GPU benchmark.

```sh
cargo build --manifest-path node/Cargo.toml --release --locked -p neb-gpuminer --features metal --bin neb-miner-metal
mkdir -p build
curl --fail --location --output build/neb-datasets.bin https://github.com/SilasEigen/neb/releases/download/v1.0.9/neb-datasets.bin
node/target/release/neb-miner-metal --dataset build/neb-datasets.bin --benchmark
```

**Have a Max-series Mac?** Try the benchmark above and share what your GPU can do. Include your chip, GPU core count, unified memory, macOS version, commit (`git rev-parse --short HEAD`) and the benchmark output for both slots. Slot 0 is Kepler and slot 1 is TESS. If you also mine live, include each model’s completed tickets, active work time and active average so other Mac owners can compare runs. [Report a benchmark](https://github.com/jpaljasma/neb-miner-metal/issues/new)

## Mine with Suprnova

Save your NEB payout address in `.neb-payout-address` in the repository root. The Python 3 launcher defaults to Suprnova’s eight PPLNS regions on TCP port 7804. It probes the candidates when connecting and keeps the selected connection until it ends. [Suprnova pool setup](https://neb.suprnova.cc/StartMining.html)

```sh
./start-neb.command
```

The launcher opens a 24-hour pool worker and its dashboard in separate Terminal windows. Press **q** to close the dashboard. Press **Control-C** in the worker window to stop mining.

To enable the experimental Metal caches for a normal run, start a fresh worker with the following command. Stop any worker in another checkout first.

```sh
./start-neb.command --combined-triples --sky http://sky.neuralenginebyte.org --sky-threads 4
```

The miner screens Kepler first and builds the TESS triple table while mining. It uses pairs alone above 1,024 live TESS rows. Allow up to 5.35 GiB per triple table plus scratch space. Two generations can coexist during an update. Use `--combined-pairs` for the smaller cache. Both modes count only evaluated tickets and verify hits on the CPU. [Measurements and correctness tests](pow/bench/results/2026-12-13-tess-reuse/README.md)

For a 30-minute comparison from a separate checkout, replace `--combined-triples` with `--trial-30m /path/to/other/build/pool-XXXXXXXX/events.jsonl`. The trial pauses the original worker, enables triples, then releases its pause and checks for fresh work.

The dashboard shows the connected server’s hostname and port, with the Suprnova region when space permits. It updates the address after a successful reconnect.

The dashboard shows the **SafeTrade NEB/USDT price** in the upper right, with its 24-hour change when space permits. The viewer checks Suprnova’s public quote once a minute and marks old quotes as stale. [NEB/USDT market](https://safetrade.com/exchange/NEB-USDT) · [Public quote feed](https://neb.suprnova.cc/api/pools/neb/price)

Use one `--pool URL` to pin a region, or repeat it to supply the candidates in tie-break order. For persistent settings, put one URL per line in the ignored `.neb-pool-url` file. A single official URL in that file selects all regions on its transport and port. Several URLs select just those servers. PPLNS uses 7804 (TCP) or 7806 (TLS). SOLO uses 7805 (TCP) or 7807 (TLS). A candidate list must use one transport and a consistent Suprnova payout mode.

| `--pool-strategy` | How the adapter ranks reachable candidates |
|---|---|
| `LowestTCPLatency` (default) | Time to open a TCP connection. |
| `LowestStratumLatency` | Time for an established connection to return a valid NEB subscription response. |
| `LeastBusy` | Recent connection failures, then subscription response time above the measured TCP connection time. This estimates responsiveness. Suprnova does not publish a load counter for each region. |

```sh
./start-neb.command --pool-strategy LowestStratumLatency \
  --pool stratum+tcp://stratum-ca.suprnova.cc:7804 \
  --pool stratum+tcp://stratum-us.suprnova.cc:7804
```

The dashboard estimates the chance of finding at least one solo block over 24 hours at the current **network** target and the worker’s observed tickets per wall-clock second. It waits for two minutes of history and ten active seconds on each model. Below a 50% chance it advises PPLNS. At or above 50% it labels SOLO a viable lottery. This display never changes the payout mode. [NEB block targets](spec/node.md#41-header-80-bytes-fixed-by-the-proof-of-work)

To trace TESS share delivery on a new session, pass `--trace-tess-shares`. The session report shows how much time verified hits spend on the Mac before the adapter queues them to the pool. [Timing definitions and replay](docs/metal-pool-tuning.md#tess-share-verification-and-delivery)

After a disconnect the pool worker reconnects with a randomized delay. Repeated failures increase the delay from 1–2 seconds to at most 32 seconds. An accepted share resets it. Shares whose replies were lost are logged as unconfirmed.

The dashboard shows device-wide GPU load and miner-process CPU load below it (100% CPU is one core). Pool difficulty uses K, M, G and T, with G denoting one billion. Each model’s work time shows days, hours, minutes and seconds as needed.

The bottom-right readout updates every five seconds. On M1 Macs, ▦ pairs the hottest CPU sensor (°C) with miner CPU usage, and 🎮 pairs the hottest GPU sensor (°C) with device-wide GPU usage. 🌀 shows the highest fan speed percentage, calculated from each fan’s actual and maximum RPM. A dash indicates an unavailable reading.

For an official Suprnova session launched here, the footer shows `Pool reports SOLO`, `Pool reports PPLNS`, or both when Suprnova explicitly reports activity for the payout address and exact worker. A current report requires a share timestamp less than five minutes old and on or after the current login. While confirmation is pending, the footer shows `Awaiting pool report` or labels a recent report for the same payout address and worker as `Last pool report` with the share's age. If you change the payout wallet, reopen the viewer after the supervisor reconnects with the new wallet.

To enable reports when opening an existing live log manually, supply the supervisor’s actual Stratum URL and the same local payout file it used. The viewer sends the payout address only to Suprnova’s official HTTPS API, at most once a minute while there is fresh mining activity. [Suprnova NEB pool](https://neb.suprnova.cc/StartMining.html)

```sh
python3 tools/metal_tui.py "$LIVE_LOG" --suprnova-stats "$LIVE_POOL_URL" --address-file "$PAYOUT_FILE"
```

## Optional TESS sky search

The Metal miner includes the CPU sky-search client from NEB v1.0.11. On a fresh pool launch, pass the upstream server URL to enable it alongside mining:

```sh
./start-neb.command --sky http://sky.neuralenginebyte.org --sky-threads 1
```

The same flags work on `neb-miner-metal --node HOST:PORT` and the Stratum adapter. Mining alone is the default. Sky search starts with one CPU thread unless you set `--sky-threads N`. The dashboard shows when the CPU is searching curves, waiting for another batch, or backing off after a failure. Recent Activity records batch arrivals and result acknowledgements. It keeps the four newest sky entries alongside pool activity. The thread setting limits how many curves can run in parallel. An empty server queue leaves those cores free. The server receives the Metal device name by default. Use `--sky-device TEXT` to change it and `--sky-address ADDRESS` to send an optional address. The sky address defaults to empty independently of the pool payout address. [Upstream sky-search release](https://github.com/SilasEigen/neb/releases/tag/v1.0.11) · [Batch and result formats](spec/sky-search.md)

The mining base is [SilasEigen/neb v1.0.9](https://github.com/SilasEigen/neb/tree/v1.0.9). [Apache-2.0 license](LICENSE)
