# Mining NEB on a Mac

[Quick start](../README.md#quick-start) · [Pool settings](#pool-settings) · [Dashboard](#dashboard) · [Sky Search](#optional-tess-sky-search) · [Benchmarks](#benchmarks)

## Build from source

The [Apple silicon ZIP](https://github.com/jpaljasma/neb-miner-metal/releases/latest) includes an ad hoc signed binary without Apple notarization. If you use the ZIP, go straight to [dataset setup](../README.md#quick-start).

For a source build, install the Xcode Command Line Tools and stable arm64 Rust. Run this command from the repository root.

```sh
cargo build --manifest-path node/Cargo.toml --release --locked -p neb-gpuminer --features metal --bin neb-miner-metal
```

[Download the dataset](../README.md#quick-start) before running the benchmark or starting a pool session.

## Verify the build offline

```sh
node/target/release/neb-miner-metal --dataset build/neb-datasets.bin --benchmark
```

The [exhaustive scanner](../node/crates/neb-gpuminer/src/metal_scanner.rs) computes 8,192 tickets per model. The benchmark compares each byte against the CPU reference. Slot 0 is Kepler and slot 1 is TESS. This test runs without a pool or payout address.

To [report a benchmark](https://github.com/jpaljasma/neb-miner-metal/issues/new), include the results for both slots, your chip, GPU core count, unified memory, macOS version and release or commit (`git rev-parse --short HEAD`).

## Pool settings

Save your NEB payout address in `.neb-payout-address` in the repository root. The launcher connects to `neb.suprnova.cc:7804` by default (TCP, PPLNS). Pass `--pool-strategy LowestStratumLatency` to compare all eight regions and keep checking them during mining. [Suprnova pool setup](https://neb.suprnova.cc/StartMining.html)

Follow the [launch instructions](../README.md#mine-with-suprnova) to start the worker and dashboard in separate Terminal windows. Stop any worker in another checkout before starting a new session.

Pass `--pool URL` once to pin a region. Repeat it to list candidates in tie-break order. To save the list, put one URL per line in `.neb-pool-url`. Git ignores this file.

A single official URL **in the file** sets the transport and port. TCP port 7804 uses the default host unless you pass `--pool-strategy`. Other official ports retain regional selection. Several URLs restrict selection to those servers. Use one transport and one payout mode per list.

| Payout mode | TCP | TLS |
| --- | ---: | ---: |
| PPLNS | 7804 | 7806 |
| SOLO | 7805 | 7807 |

| `--pool-strategy` | How the adapter ranks reachable candidates |
|---|---|
| `LowestTCPLatency` (default) | Time to open a TCP connection. |
| `LowestStratumLatency` | Time for an established connection to return a valid NEB subscription response. |
| `LeastBusy` | Recent connection failures, then subscription response time above the measured TCP connection time. This estimates responsiveness. Suprnova does not publish a load counter for each region. |

**Automatic switching.** With `LowestStratumLatency` and multiple eligible regions, the adapter checks subscription latency every minute while mining. It switches when the same region wins three checks in a row by at least **10 ms and 10%** each time. Recent Activity shows progress (for example, `auto 2/3`) or the cooldown. A tie, a missing measurement for the current region or an insufficient lead resets the count.

Two wins suffice after stale replies on two distinct jobs in the last 100 replies on this connection, both within 30 minutes and one within five minutes. Three stales across two jobs in five minutes also qualify.

With `LowestTCPLatency` or `LeastBusy`, probes run once a minute for five minutes after a stale or low-difficulty rejection. Switching requires three stales across two jobs in five minutes and two consecutive wins by at least 20 ms and 20%.

Probes use anonymous subscriptions. The adapter waits for pending replies before switching and allows at most one planned switch every ten minutes. A single explicit endpoint stays pinned. Subscription latency estimates responsiveness. Check pool replies to measure the actual stale rate.

To compare two servers by subscription time, set `POOL_A` and `POOL_B` to their Stratum URLs.

```sh
./start-neb.command --pool-strategy LowestStratumLatency --pool "$POOL_A" --pool "$POOL_B"
```

After a disconnect the worker waits 1–2 seconds before reconnecting. Repeated failures increase the randomized delay up to 32 seconds. An accepted share resets it. The worker logs shares with missing replies as unconfirmed.

To trace TESS share delivery on a new session, pass `--trace-tess-shares`. The session report shows how much time verified hits spend on the Mac before the adapter queues them to the pool. [Timing definitions and replay](metal-pool-tuning.md#tess-share-verification-and-delivery)

## Experimental caches

With `--combined-triples`, the miner screens Kepler first and builds the TESS triple table while mining. Above 1,024 live TESS rows, the TESS slot uses pairs. Allow up to 5.35 GiB per triple table plus scratch space. Two generations can coexist during an update. Use `--combined-pairs` for the smaller cache. Both modes count only evaluated tickets and verify hits on the CPU. [Measurements and correctness tests](../pow/bench/results/2026-12-13-tess-reuse/README.md)

On M1 Max, `--combined-triples` can keep screening when Kepler grows from 6,001 to 6,500 live rows. This requires 1–1,024 live TESS rows and at least 0.2% estimated joint pair eligibility. The log shows `Metal dense Kepler pair lookup enabled`. The largest Kepler pair table uses about 645 MiB. Models outside the lookup limits still use exhaustive evaluation, which can sharply lower the average even at full GPU utilization. [Dense model tests](../pow/bench/results/2026-12-16-dense-kepler/README.md)

Add `--kepler-bitmap` to `--combined-triples` or `--trial-30m` to enable Kepler recovery after the TESS triple table is complete. The M1 Max worker chooses a method based on the current model.

| Live Kepler rows | When recovery runs | Log message |
|---|---|---|
| 4,096–5,035 | At least 5% of rows have zero convolution contributions and the estimated eligibility gain is at least 15% | `Metal intermediate Kepler anchors ready` |
| 6,001–6,500 | The bitmap predicts at least 5% more eligible tickets | `Metal dense Kepler bitmap ready` |

Other models with complete TESS triples keep the ordinary Kepler scan. Look for `Metal Kepler recovery ready` to confirm activation. Allow up to about 390 MiB for the intermediate residual table or 650 MiB for the dense one. [Intermediate replays](../pow/bench/results/2026-12-20-kepler-anchors/README.md) measured the effect of finishing recovered tickets separately. [Two dense replays](../pow/bench/results/2026-12-18-kepler-bitmap/README.md) improved throughput, but one delivered fewer shares in the first second after a header change.

When TESS weights change, the miner can reuse the hidden layer of a completed triple table. It keeps up to 3.56 MiB of old row data and updates the other layers when this covers more than 10% additional triples. The cache log separates immediately ready entries from exact matches that need remapping. A separate message counts refreshed triples. [Model-change replay and limitations](../pow/bench/results/2026-12-15-tess-refresh/README.md)

When at least 15 million triples need a hidden-layer refresh, the miner skips unchanged groups of weights. [Two M1 Max replays](../pow/bench/results/2026-12-20-tess-pairs/README.md) measured about 20% less time to update the table. Throughput stayed about the same once the table was ready.

In triple mode, the builder reads eight aligned convolution weights at a time and reuses hidden error masks even when only pairs fit. The Kepler scanner changes how often it checks for a third live draw based on whether the TESS triple cache is available. Switching preserves an unchanged Kepler table and triggers another CPU audit. [Measurements and verification](../pow/bench/results/2026-12-15-supr94/README.md)

On M1 Max, `--combined-triples` can also recover Kepler triples when both pair tables are complete and TESS has no triple table. The miner checks each Kepler model before allocating the extra cache. It keeps the ordinary scanner when the projected increase in eligible tickets is below 15%. A qualifying model logs `Metal Kepler recovery ready`. [Selection rules, memory use and paired results](../pow/bench/results/2026-12-15-adaptive-recovery/README.md)

For a 30-minute run with triples, use `./start-neb.command --trial-30m`. If another checkout is mining, supply its active log with `./start-neb.command --trial-30m /path/to/other/build/pool-XXXXXXXX/events.jsonl`. The trial pauses that worker, then releases its pause and checks for fresh work. When no miner or supervisor is running, the launcher ignores any supplied log and starts a standalone trial.

Use `./start-neb.command --combined-triples --thermal-helpers` to reduce CPU assistance during GPU thermal control. The same option works with `--trial-30m`. The CPU row shows the helper cap. The worker may use fewer helpers while building tables or scanning short ranges. A cap of zero keeps Metal mining and CPU share verification running. Sky Search has its own thread limit.

The supervisor checks GPU counters every two seconds, even after you close the dashboard. Two consecutive intervals with CLTM activity lower the cap by two, from six down to zero. Five consecutive clear intervals restore two helpers at a time. Missing or reset counters interrupt both streaks. Without a fresh reading for 15 seconds, the worker returns to the usual six-helper cap. [Thermal replay results](../pow/bench/results/2026-12-16-thermal-helpers/README.md)

## Dashboard

**Screening** shows billions of nonces checked per active second (GN/s) and the percentage that yielded complete combined tickets. Both use the same interval as **Last rate**. At 2.000 GN/s and 5.50% eligible, the worker completes 110 MH/s. A change in model density or the number of cached combinations can move that percentage even at steady GPU load. A dash means the log lacks a usable interval.

**GPU EFF** shows millions of completed combined tickets per joule (MH/W) and average GPU watts. The viewer samples the macOS IOReport GPU energy counter once a second and matches energy to the latest complete ticket interval using wall time. Other apps using the GPU contribute to the reading. CPU, Sky Search, DRAM and power supply losses are excluded. A dash means the viewer is warming up, the counter is unavailable or the data is stale.

The same row checks device-wide GPU limits every five seconds. **Throttled** means a hardware throttle counter increased or the GPU reported lost performance during that interval. The viewer shows the hardware reason code when available. **Thermal control (CLTM)** and **Power limit (PPM)** identify controller activity without quantifying lost throughput. **No throttle reported** means the counters showed no event in that interval. **Throttle —** means the viewer lacks two usable readings. Temperature, utilization and mining rate alone never trigger a warning.

Check the hostname and port to see which server accepted the connection. The dashboard updates them after each reconnect and shows the Suprnova region when space permits.

Press **s** in the dashboard to switch between PPLNS and SOLO for this session. The footer uses the connected Suprnova port, even while the pool report is pending. The supervisor waits for outstanding share replies, then tries the same host first. It keeps the transport (TCP 7804 ↔ 7805 or TLS 7806 ↔ 7807). Regional failover stays within the selected mode. If you started on TCP 7801–7803, switching back restores those ports.

Mining pauses briefly during the reconnect. Totals include both modes. A fresh launch uses the configured port again. The shortcut is available only while mining with an updated supervisor and an all-Suprnova endpoint list.

The dashboard shows the **SafeTrade NEB/USDT price** in the upper right, with its 24-hour change when space permits. The viewer checks Suprnova’s public quote once a minute and marks it stale when it reaches one hour old. [NEB/USDT market](https://safetrade.com/exchange/NEB-USDT) · [Public quote feed](https://neb.suprnova.cc/api/pools/neb/price)

GPU load covers the whole device. CPU load uses the change in miner CPU time between samples, including helpers that exited between polls. Each busy core counts as 100%. A dash appears until two readings are available for the same worker. The dashboard abbreviates difficulty with K, M, G and T. A difficulty of 1G means one billion.

On M1 Macs, the lower right corner updates every five seconds. A dash means the reading is unavailable.

| Indicator | Reading |
| --- | --- |
| ▦ | Hottest CPU sensor in °C and miner CPU usage |
| 🎮 | Hottest GPU sensor in °C and device-wide GPU usage |
| 🌀 | Highest fan speed as a percentage of that fan’s maximum RPM |

**Solo odds** estimate the chance of finding at least one block in 24 hours using the [network target](../spec/node.md#41-header-80-bytes-fixed-by-the-proof-of-work) and completed tickets per wall-clock second. The estimate needs two minutes of history and ten seconds of active combined work. For older single-model jobs it needs ten seconds per model. Below 50% the dashboard advises PPLNS. At 50% or above it labels SOLO viable. This advice never changes your payout mode.

### Pool reports

The footer shows `Pool reports SOLO`, `Pool reports PPLNS` or both when Suprnova confirms activity for the current address and worker. The share must be less than five minutes old and from the current login.

Until then, the footer shows `Awaiting pool report` or the age of the `Last pool report` for the same address and worker. If you change wallets, reopen the viewer after the supervisor reconnects.

To enable reports when opening an existing live log manually, supply the supervisor’s actual Stratum URL and the same local payout file it used. The viewer sends the payout address only to Suprnova’s official HTTPS API, at most once a minute while there is fresh mining activity. [Suprnova NEB pool](https://neb.suprnova.cc/StartMining.html)

```sh
python3 tools/metal_tui.py "$LIVE_LOG" --suprnova-stats "$LIVE_POOL_URL" --address-file "$PAYOUT_FILE"
```

## Optional TESS Sky Search

Sky Search uses the CPU to process light curves alongside GPU mining. It stays off unless you pass `--sky` when starting the worker.

```sh
./start-neb.command --sky http://sky.neuralenginebyte.org --sky-threads 1
```

The same flags work with `neb-miner-metal --node HOST:PORT` and the Stratum adapter. The default is one thread. `--sky-threads N` limits how many curves can run at once. An empty queue leaves those cores free.

The server receives the Metal device name by default. Override it with `--sky-device TEXT`. Sky Search sends no payout address unless you supply `--sky-address ADDRESS`.

The dashboard shows whether the CPU is searching, waiting for work or backing off after a failure. Recent Activity keeps the four latest batch arrivals and result acknowledgements alongside pool events. [Upstream Sky Search release](https://github.com/SilasEigen/neb/releases/tag/v1.0.11) · [Batch and result formats](../spec/sky-search.md)

## NEB 1.1.0 compatibility

Use a 1.1.0-compatible node for direct mining. Combined tickets activate at mainnet height 30,420 and testnet3 height 200. Earlier jobs use a single model.

Each slot uses its own ChaCha8 stream. Metal combines the two gradient digests with the header key and checks the full target. The CPU independently verifies each candidate. [Combined ticket specification](../spec/combined-ticket.md) · [Compatibility checks](metal-combined-ticket.md)

The adapter accepts combined [`neb-pool/1` jobs](../spec/pool.md) and [Suprnova positional jobs](https://neb.suprnova.cc/CoinInfos.html#stratum) with both weights hashes and dataset slots. After activation, it refuses single-model jobs and waits for compatible work.

## Benchmarks

Combined mining counts a ticket only after the miner finishes both models for a nonce. The number of nonces screened per second can be much higher. Model changes affect how long the miner can reuse its tables.

- [Kepler batch sizing and table construction](../pow/bench/results/2026-12-13-kepler-batches/README.md) compares startup and longer runs on an M1 Max.
- [CPU and Metal parity](metal-benchmark.md) covers exhaustive scans. [Pool tuning](metal-pool-tuning.md) and [model turnover](metal-turnover.md) cover worker performance.
- [Earlier M1 Max measurements](https://github.com/jpaljasma/neb-miner-metal/blob/metal-2026.12.13/README.md#combined-ticket-benchmarks-on-m1-max) include the original combined benchmarks and historical single-model rates. Compare runs using the same ticket rules, weights and timing window.

The mining base is [SilasEigen/neb v1.0.9](https://github.com/SilasEigen/neb/tree/v1.0.9). [Apache-2.0 license](../LICENSE)
