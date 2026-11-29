# M1 Max trained-job benchmark, November 28, 2026

The work-service replay used the installed [Metal release at `c6f001f`](https://github.com/jpaljasma/neb-miner-metal/commit/c6f001ff6620f13424aea13f82734de9d5a75255) and an unmodified checkout of [SilasEigen/neb v1.0.11 at `981b10e`](https://github.com/SilasEigen/neb/tree/981b10e9db87add157206b85cb4c31859610968d). Both were arm64 release builds on a 32-GPU-core, 10-CPU-core Apple M1 Max with 64 GiB of unified memory, macOS 26.6.2 and rustc 1.100.0. The CPU table-engine self-test passed on both slots.

## Production workers

The CPU miner ran with `--plain --threads 10 --engine table` and the Metal miner with `--stratum-adapter`. Both used the same dataset and a loopback work-service peer, with sky search off. A, B and C are distinct trained weights within each model slot. Each CPU/Metal pair received identical serialized jobs, share targets and model weights. Engine order alternated across comparisons.

The peer sent five headers about one second apart per native status interval. Two intervals warmed the model. The next three intervals scored 15 headers over about 15 seconds per binary. A new job starts at nonce zero. The faster worker covers more nonces before the next header arrives.

The upstream CLI prints its interval rate rounded to the nearest ticket/s. Its reported rate here is the elapsed-time-weighted mean of those three readings. The Metal rate divides the total increase in its completed-ticket counter by measured wall time. Its separate screened-nonce counter gives the eligible fraction. These rates describe local evaluation on the recorded jobs. Pool latency, stale shares and payouts require live measurements.

| Slot | Fixture | Upstream CPU tickets/s | Selective Metal tickets/s | Metal / CPU | Eligible fraction |
| --- | --- | ---: | ---: | ---: | ---: |
| Kepler | A | 314,038 | 56,285,380 | 179.2× | 4.73% |
| Kepler | B | 325,972 | 13,365,175 | 41.0× | 0.72% |
| Kepler | C | 322,882 | 50,834,135 | 157.4× | 4.34% |
| TESS | A | 316,542 | 235,196,324 | 743.0× | 18.08% |
| TESS | B | 334,653 | 340,885,038 | 1,018.6× | 31.93% |
| TESS | C | 313,064 | 219,328,542 | 700.6× | 17.89% |

## Exhaustive scan of identical ranges

Separate release harnesses called the upstream CPU table engine and the exhaustive Metal scanner from the pinned revisions. Each engine evaluated nonces 0 through 65,535 on scored headers 100, 105 and 110 for every fixture. Header 100 also supplied an untimed warm-up. CPU worker scratch and model tables were prepared before timing. The Metal measurements include host hashing, dispatch, synchronization and readback. Each rate is 196,608 tickets divided by the sum of the three measured scan times.

| Slot | Fixture | CPU tickets/s | Exhaustive Metal tickets/s | Metal / CPU |
| --- | --- | ---: | ---: | ---: |
| Kepler | A | 322,673 | 1,146,726 | 3.55× |
| Kepler | B | 246,095 | 1,111,709 | 4.52× |
| Kepler | C | 304,585 | 1,136,418 | 3.73× |
| TESS | A | 308,008 | 1,162,519 | 3.77× |
| TESS | B | 304,181 | 1,210,276 | 3.98× |
| TESS | C | 285,154 | 1,158,269 | 4.06× |

The CPU and Metal outputs matched byte for byte on all 18 ranges. Both harnesses also checked sampled nonces against the CPU reference outside the timer. The download contains one copy of each matching stream. Each 2 MiB file holds 65,536 consecutive 32-byte tickets in nonce order. The ticket for nonce `n` begins at byte `32 * n`. [Download measurements, fixtures and all ticket streams (36 MiB)](https://github.com/jpaljasma/neb-miner-metal/releases/download/bench-m1-max-trained-2026-11-28/m1-max-trained-job-data.zip)

## Files

| File | Contents |
| --- | --- |
| [production.csv](production.csv) | Full-precision worker rates, elapsed times, eligible fractions and paired job-stream checksums |
| [workers.jsonl](workers.jsonl) | All 12 worker runs, including 36 scored samples, dispatch timestamps relative to the first scored header and local share counts. CPU count fields are null because the upstream CLI prints rates. |
| [exhaustive.csv](exhaustive.csv) | Aggregate CPU and Metal rates for the six identical-nonce comparisons |
| [ranges.csv](ranges.csv) | All 36 exhaustive timings, nonce bounds, BLAKE3 and SHA-256 digests, and the corresponding download member |
| [fixtures.csv](fixtures.csv) and [fixtures/](fixtures/) | Six packed KEP1 models, protocol weight hashes and file SHA-256 digests |
| [headers.csv](headers.csv) | The 80-byte nonce-zero header for every warm-up and scored job, in consensus byte order. Replace bytes 76–79 with the little-endian nonce to evaluate a ticket. |
| [environment.json](environment.json) | Hardware, toolchain, source revisions, executable and dataset digests, and timing units |
| [verify_tickets.rs](verify_tickets.rs) | Independent replay of the exhaustive output digests with the pinned upstream CPU engine |

## Verify with upstream

From this benchmark directory, copy the verifier into a clean upstream checkout and use the pinned dataset. The verifier reconstructs all 1,179,648 exhaustive tickets and checks each ordered stream against the recorded digest. It runs locally without a pool connection or payout configuration.

```sh
data_dir="$PWD"
git clone --depth 1 --branch v1.0.11 https://github.com/SilasEigen/neb.git /tmp/neb-v1.0.11
cp verify_tickets.rs /tmp/neb-v1.0.11/node/crates/neb-engines/examples/verify_tickets.rs
curl --fail --location --output /tmp/neb-datasets.bin https://github.com/SilasEigen/neb/releases/download/v1.0.11/neb-datasets.bin
cargo run --release --locked --manifest-path /tmp/neb-v1.0.11/node/Cargo.toml \
  -p neb-engines --example verify_tickets -- "$data_dir" /tmp/neb-datasets.bin
```

## Repeat the worker timing

From a checkout of this repository, run [the loopback driver](replay_workers.py) with one release binary at a time. It uses the published weights, target, nonce start and header cadence. Public reruns use a synthetic coinbase prefix and therefore generate fresh headers. The exact headers measured above are preserved in [headers.csv](headers.csv) for direct engine comparisons.

```sh
cargo build --release --locked --manifest-path /tmp/neb-v1.0.11/node/Cargo.toml -p neb-cpuminer --bin neb-miner-cpu
cargo build --release --locked --manifest-path node/Cargo.toml -p neb-gpuminer --features metal --bin neb-miner-metal
bench=pow/bench/results/2026-11-28-m1-max
python3 "$bench/replay_workers.py" cpu /tmp/neb-v1.0.11/node/target/release/neb-miner-cpu /tmp/neb-datasets.bin A Kepler
python3 "$bench/replay_workers.py" metal node/target/release/neb-miner-metal /tmp/neb-datasets.bin A Kepler
```

For a version-matched Metal rerun, build the miner from the pinned Metal revision and pass that binary to the driver. Use fixtures A, B and C with both Kepler and TESS. Repeat timings with other GPU workloads stopped. [Archive SHA-256](https://github.com/jpaljasma/neb-miner-metal/releases/download/bench-m1-max-trained-2026-11-28/SHA256SUMS)
