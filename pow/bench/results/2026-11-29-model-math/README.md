# M1 Max model preparation and share verification

Two changes reduced host-side calculation time on Kepler and TESS. The 1D convolution accumulates each tap across contiguous output positions, so a multiply touches only real input pixels. Apple Clang 21 reported a vector width of 16 for the multiply-add loop at `-O2`. When every output error is zero, the sample contributes zero gradient at every layer and the miner can skip backpropagation. It still records the inputs of each linear layer for the GPU tables.

## Eight combinations on trained weights

A 64 GiB M1 Max with 10 CPU cores and 32 GPU cores ran the arm64 release binaries on macOS 26.6.2. Kepler and TESS both use the KEP1 architecture, with different weights and datasets. Each preparation built the complete padded row table, live-row map and single-row digests through `Table::build_into` with eight threads. Each verification batch computed 64 exact tickets through `ShareBuffers::ticket` on one thread. Timing excludes file loading and output checks. The table destinations were host buffers with the Metal row stride.

Three factors were crossed in a full factorial. **A** accumulated the convolution by tap. **B** skipped zero-error backward passes. **C** applied the clipping mask while routing pooled errors. Each block built all eight configurations with the same weights and verified the same 64 keys. Variant order rotated through eight positions. Each model supplied two selection fixtures, A and B, for 256 runs in total. The table gives median reductions in elapsed time within paired runs. [Raw matrix](grid.csv) · [Weights and dataset identifiers](../2026-11-28-m1-max/README.md)

| Factors | Kepler prepare | Kepler verify | TESS prepare | TESS verify |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0% | 0% | 0% | 0% |
| A | 54.3% | 59.4% | 55.1% | 60.0% |
| B | 1.3% | 5.6% | 2.7% | 6.0% |
| A+B | 56.5% | 64.3% | 59.5% | 65.9% |
| C | 1.0% | 2.5% | 1.3% | 2.0% |
| A+C | 54.3% | 62.1% | 54.5% | 62.3% |
| B+C | 4.7% | 6.4% | 6.5% | 6.3% |
| A+B+C | 58.2% | 65.7% | 59.8% | 66.4% |

The release candidate uses **A+B**. Comparing A+B+C directly with A+B within each block, C increased TESS preparation time by a median 1.3% on fixture A and 4.7% on B. Medians of comparisons against the baseline can hide this paired difference.

## Held-out models

Fixture C from each slot was reserved until selection. The final code shares the sample-evaluation routine between table construction and verification. It ran against the baseline in alternating order on eight fresh batches per slot. Every paired run agreed on the BLAKE3 checksum of all padded rows, live bits, single-row lookup words and exact tickets. Each timed reference ticket was also recomputed through the table outside the timer. [Raw confirmation runs](confirm.csv)

| Work | Baseline median | Final median | Median paired time reduction | Observed paired range |
| --- | ---: | ---: | ---: | ---: |
| Kepler, 13,404 rows | 293.0 ms | 131.3 ms | 57.4% | 50.6–62.0% |
| Kepler, 64 tickets | 135.9 ms | 47.3 ms | 65.4% | 64.6–66.6% |
| TESS, 7,089 rows | 149.2 ms | 60.4 ms | 59.4% | 49.8–67.6% |
| TESS, 64 tickets | 135.6 ms | 46.5 ms | 65.8% | 63.1–67.9% |

## Metal worker replay

The installed release and candidate each connected to a local work-service peer. Each fresh worker received a trained model and two complete nonce ranges with identical headers, targets and weights across builds. The test alternated build order across two seeds and three fixtures per slot, with sky search off. Rates divide completed tickets by elapsed time from job delivery through the second rollover, including startup. The share target used difficulty 50 million. [Individual runs](worker.csv)

| Slot | Fixture | Release MH/s | Candidate MH/s | Change |
| --- | --- | ---: | ---: | ---: |
| Kepler | A | 44.565 | 47.622 | +6.9% |
| Kepler | B | 6.297 | 6.371 | +1.2% |
| Kepler | C | 42.504 | 44.193 | +4.0% |
| **Kepler** | **All** | **32.030** | **33.432** | **+4.4%** |
| TESS | A | 239.671 | 254.677 | +6.3% |
| TESS | B | 386.439 | 421.283 | +9.0% |
| TESS | C | 238.747 | 247.176 | +3.5% |
| **TESS** | **All** | **292.101** | **310.707** | **+6.4%** |

Eleven of twelve paired runs improved completed throughput. One Kepler B run was 1.2% slower. Both builds recorded zero audit mismatches and zero fallbacks. The release returned 19 Kepler and 235 TESS shares. The candidate returned 18 and 234. The selective scanner builds its pair table progressively, so two runs can complete different subsets of the nonce range during startup. On Kepler A, one first share arrived at 4.55 s versus 1.03 s on the release. Both runs of Kepler B on each build completed without a share. These loopback tests measure work and delivery time. Pool acceptance and stale rates require live measurement.

A separate latency replay warmed each model for two full headers, then replaced the job immediately after its first verified share, 48 times per fixture. Both workers received all 144 measured headers per slot. Difficulty was 1 million on Kepler A and C, 250,000 on Kepler B and 2.5 million on TESS. The table uses nearest-rank percentiles. [Per-job latencies](latency.csv)

| Slot | Release median | Candidate median | Release p95 | Candidate p95 |
| --- | ---: | ---: | ---: | ---: |
| Kepler | 33.80 ms | 29.39 ms | 71.90 ms | 68.77 ms |
| TESS | 19.21 ms | 15.21 ms | 38.54 ms | 30.85 ms |

## Reproducing the host measurements

Set `DATASET` to the network dataset listed in the [fixture manifest](../2026-11-28-m1-max/environment.json). From the repository root, this command builds and times the final implementation on the first held-out Kepler batch.

```sh
cargo run --locked --release --manifest-path node/Cargo.toml -p neb-engines \
  --example bench_model_math -- "$DATASET" 0 \
  pow/bench/results/2026-11-28-m1-max/fixtures/kepler-C.weights 300000
```

Use slot 1 and `tess-C.weights` for TESS. Output columns are preparation microseconds, verification microseconds and the combined checksum. The CSVs list the starting key for each batch. To reproduce a selection build, copy [the example](../../../../node/crates/neb-engines/examples/bench_model_math.rs) into the same relative path in a checkout of `69383c4`. Apply the selected patches with `git apply` in ascending bit order. The bits are [1 for convolution](convolution.patch), [2 for zero error](zero-error.patch) and [4 for clipping](clipping.patch). Mask 0 is the baseline. In the confirmation data, mask 8 denotes the final A+B implementation. The installed Metal worker used for replay is identified in the [previous benchmark manifest](../2026-11-28-m1-max/environment.json).
