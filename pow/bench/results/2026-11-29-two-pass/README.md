# Two-pass Metal ticket hashing on M1 Max

Most screened nonces on a trained Kepler job contribute too many nonzero rows for the pair table. The original GPU kernel finished each eligible ticket in the SIMD group that found it. In the new kernel, the first dispatch writes eligible keys, nonce values and digest offsets into a shared Metal buffer. The second dispatch reads contiguous records and computes the final BLAKE3 hash on occupied lanes. Both dispatches run in one command buffer.

Each record takes 40 bytes. The miner estimates the allocation from the live-row fraction and batch length, adds headroom, and caps retained ticket storage at 320 MiB per scanner. The direct kernel handles startup and partially built tables. Before enabling the two-pass kernel on a settled model, the miner compares its evaluated count and sorted hits with the direct kernel on up to two probes of 4,096 nonces. Overflow discards the provisional output and replays the range. The worker continues its periodic audits and verifies every share on the CPU.

## Completed tickets at the work-service socket

We compared the installed arm64 release at `ca25ff3` with the checked two-pass worker on a 32-GPU-core M1 Max with 64 GiB of unified memory. The local peer supplied identical weights, targets, headers and nonce ranges to both workers. Each run warmed two complete headers, synchronized the starting counters, and timed four to seven more headers. Each header covers 2³² nonces. The denominator runs from delivery of the first measured header to the last rollover. A peak uses a complete worker reporting interval of approximately five seconds. Sky search was off. [Per-run timings and counts](worker.csv)

| Model and fixture | Release MH/s | Two-pass MH/s | Change | Peak MH/s, release → two-pass | Two-pass measured time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kepler A, seed 22101 | 67.56 | 87.02 | +28.8% | 67.68 → 87.23 | 11.66 s |
| Kepler B, seed 22102 | 14.19 | 15.98 | +12.7% | 14.08 → 15.95 | 7.70 s |
| Kepler C, seed 22201 | 63.98 | 80.85 | +26.4% | 65.63 → 81.07 | 11.54 s |
| Kepler F, seed 22104 | 94.02 | 109.65 | +16.6% | 94.32 → 111.41 | 11.14 s |
| Kepler F, seed 22200 | 97.48 | 110.70 | +13.6% | 98.92 → 113.24 | 19.31 s |
| TESS A, seed 22101 | 274.85 | 292.51 | +6.4% | 280.70 → 289.95 | 13.28 s |
| TESS B, seed 22102 | 428.04 | 537.53 | +25.6% | 429.53 → 552.66 | 10.21 s |
| TESS B, seed 22200 | 415.98 | 516.60 | +24.2% | 442.47 → 534.07 | 18.58 s |
| TESS C, seed 22201 | 252.59 | 288.51 | +14.2% | 290.08 → 290.67 | 13.31 s |
| TESS F, seed 22205 | 464.11 | 556.20 | +19.8% | 486.34 → 559.53 | 15.56 s |

Each of the ten matched pairs returned the same completed-ticket count and sorted share nonces. The miner reported zero audit mismatches and zero fallbacks. Across all ranges, the two workers each completed 5,430,456,998 Kepler tickets and 31,465,526,526 TESS tickets. The peer received 52 Kepler and 316 TESS shares from each build. These are offline verified submissions. Pool acceptance and pool stale rates require a live session.

A, B and C use the [published trained weights and dataset manifest](../2026-11-28-m1-max/README.md). F uses fresh trained weights from the pool. Its aggregate results are included here; the capture stays local. The two slots on F were captured on separate jobs. Model mix determines the rates observed during mining.

## Two-minute Kepler comparison

The candidate averaged **108.49 MH/s** for 120.08 seconds on the fresh Kepler model, up **15.67%** from **93.79 MH/s** for the installed release. All 23 complete reporting intervals on the candidate exceeded 100 MH/s. [Timed counters and window statistics](timed-kepler.csv)

| Build | Completed tickets | Screened nonces | Average MH/s | Five-second min–max MH/s | Verified shares |
| --- | ---: | ---: | ---: | ---: | ---: |
| Installed release | 11,258,450,798 | 158,309,810,176 | 93.79 | 91.14–97.19 | 124 |
| Two-pass | 13,026,700,673 | 183,173,644,288 | 108.49 | 104.30–113.70 | 144 |

After two warm nonce rollovers and a synchronized counter sample, the peer sent the same 60 header frames at two-second intervals for 120 seconds. The two input streams had identical fingerprints. Both workers used the same model, difficulty and seed (22401). The faster worker covered more nonces in the available time and returned every share the control found, plus 20. Rates include the final drain. Both workers reported zero mismatches and zero fallbacks. The pool worker resumed and evaluated new work after each benchmark pause.

## Kernel selection

Two 2³ grids tested sparse-header BLAKE3 specialization, byte-permutation rotates and SIMD-wide early rejection, then fixed dataset sizes, constant-address rank tables and direct digest offsets. Additional runs compared ticket compaction inside a threadgroup with one or two barriers and either combined or separate key and metadata arrays. None showed a consistent advantage across the Kepler and TESS fixtures. In particular, the split-array variants helped Kepler A and slowed Kepler B. [Per-fixture experiment estimates](experiment-summary.csv)

The two-dispatch candidate then ran on 24 order-balanced blocks per slot on A and B, and 64 fresh blocks per slot on held-out C and D. The shipping shader improved wall-clock throughput by 11.6–26.5% on Kepler and 5.4–20.3% on TESS across those four fixtures. Every timed pair matched on evaluated tickets and hit sets. Boundary probes exercised partial SIMD groups, ranges ending at the maximum nonce, an intentionally undersized output buffer, and exact and one-below CPU target comparisons. Wall time includes GPU submission and reading results. [Paired kernel timings](kernel.csv)

The variant numbers in the summary are local to each experiment. For `math`, bits 1, 2 and 4 select sparse-header specialization, byte rotations and group-wide rejection. For `rankmath`, they select fixed dataset size, constant rank storage and direct digest offsets. For `packmath`, variants 1–4 force group compaction with the original layout, one barrier, one barrier with separate arrays, or two barriers with separate arrays. `splitpass` and `splitcheck` compare direct (0) with two dispatches (1). The 90% intervals resample consecutive groups of four paired blocks within each fixture.

## Share delivery after a clean job

After two warm headers, a local peer sent the next clean job immediately after receiving its first verified share. Both builds received the same 48 measured jobs per fixture on A, B and C, for 144 deliveries per model and build. Difficulty was 1 million on Kepler A and C, 250,000 on Kepler B and 2.5 million on TESS. Times run from sending the clean job through receiving its first verified share. Percentiles use nearest rank. [Per-job measurements](latency.csv)

| Model | Release median | Two-pass median | Release p95 | Two-pass p95 |
| --- | ---: | ---: | ---: | ---: |
| Kepler | 25.12 ms | 21.98 ms | 56.57 ms | 44.89 ms |
| TESS | 13.91 ms | 12.24 ms | 26.82 ms | 24.73 ms |

On TESS A alone, the initial p95 increased from 26.08 to 27.63 ms. Four fresh seeds repeated that fixture with alternating build order and 192 clean jobs per build. Median first-share latency went from 15.49 to 14.70 ms and p95 from 37.17 to 34.15 ms. [TESS A follow-up](latency-followup.csv)

## Reproduction

Build the worker at each revision with the command below. Save each executable before switching revisions.

```sh
cargo build --locked --release --manifest-path node/Cargo.toml \
  -p neb-gpuminer --features metal --bin neb-miner-metal
```

The [loopback replay driver](replay_workers.py) accepts either binary, the local dataset, and a local payout file used to derive the offline job prefix. Use the same inputs for both runs. For example, run the following on the candidate and repeat with the baseline executable, omitting `--require-two-pass` for that build.

```sh
python3 pow/bench/results/2026-11-29-two-pass/replay_workers.py \
  --worker "$WORKER" --dataset "$DATASET" --payout-file "$PAYOUT_FILE" \
  --slot TESS --fixture B --seed 22200 --headers 7 --require-two-pass
```

For the timed comparison, replace `--headers 7` with `--seconds 120` and supply the same Kepler fixture, seed and payout file to both builds. Use `--private-frame-digest` to compare the serialized input streams locally.
