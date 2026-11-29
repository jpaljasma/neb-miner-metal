# Kepler at 2.40% eligibility on M1 Max

On a captured Kepler job, the two-pass Metal scanner completed **50.65 million tickets/s** versus **43.38 million/s** with the direct kernel. A second run on a disjoint nonce range measured **50.69 versus 43.41 million/s**. The CPU found 5,170 live rows among 13,404 samples at these weights. The probability of drawing at most two live rows in 16 draws with replacement was 2.39938%. Each arm actually completed about 2.399% of the nonces it screened.

## Same weights, header and nonces

The workers ran on one 32-GPU-core, 64 GiB M1 Max. The capture paired an authorized model notification with its matching job. The replay checked the trained weights against the announced model hash. The discovery run decoded the captured work-service job frame with the normal NEB decoder. The confirmation run read its byte-matched 80-byte header. The weight and header capture stays local. The timing data identifies the tested nonce ranges and includes no pool account or session identifiers.

Each block timed both kernels over 16,777,216 nonces after preparing the full pair table. The first measured kernel alternated by block. Rates divide total completed tickets by total wall time, including dispatch and readback. The percentage gain is the geometric mean of paired throughput ratios. The 95% intervals resample contiguous groups of six blocks, using 20,000 bootstrap draws within each run. They describe repeat timing on this trained model. [All paired kernel timings](paired-kernel.csv) · [Run totals](kernel-summary.csv)

| First measured nonce | Paired blocks | Completed tickets per arm | Eligibility | Direct MH/s | Two-pass MH/s | Gain and 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 96 | 38,643,985 | 2.39933% | 43.38 | 50.65 | +16.76% [16.69%, 16.83%] |
| 2,147,483,648 | 96 | 38,638,298 | 2.39898% | 43.41 | 50.69 | +16.77% [16.67%, 16.88%] |

Both arms screened 1,610,612,736 nonces per run. Every timed pair agreed on the evaluated count and sorted hit set. Additional probes exercised partial SIMD groups, the last valid nonce, exact and one-below CPU ticket targets, and an intentionally undersized worklist.

A loopback peer also drove the actual worker binaries through five complete measured headers after two warm-ups. The direct control used the previous release source with only the productive two-pass selection disabled. Each stream used the same captured job and deterministic extranonce rolls across arms. A common, easier share target of 100 million increased the number of CPU-verified submissions. The first measured header in stream 0 was the captured header. Compared with the direct worker, existing two-pass went from **37.07 to 46.25 MH/s** and **38.69 to 45.85 MH/s**, gains of 24.8% and 18.5%. Both streams agreed on completed tickets and every submitted share. [Full worker results](worker.csv)

## One shared rank map for CPU and GPU

Model preparation previously built a host vector containing one 32-bit rank per sample, encoded those ranks into a Metal buffer, and kept both copies. The new path writes sample IDs and encoded ranks directly into shared Metal buffers. CPU verification and reuse checks read those same immutable ranks. The GPU keeps its existing rank format and shader. Alternate benchmark formats can be constructed on demand from the live IDs.

Each preparation trial used the real CPU-generated live mask, allocated its buffers and populated the rank and ID arrays. Before timing, the replay compared the bytes, live IDs, and decoded ranks for plain, 16-bit tagged and 32-bit tagged layouts. It also checked zero-live and tagged16 boundary cases. There were 128 alternating pairs per model and phase; the confirmation used different trained masks and reversed the order. The confidence intervals below use paired log time ratios, with consecutive groups of eight pairs resampled 20,000 times. [Raw preparation timings](rank-preparation.csv) · [Preparation summary](rank-summary.csv)

| Model and phase | Median old → shared | Paired preparation time saved (95% interval) | Duplicate payload removed per model |
| --- | ---: | ---: | ---: |
| Kepler, discovery | 68.15 → 32.75 µs | 50.66% [49.61%, 51.56%] | 53,616 B |
| Kepler, confirmation | 68.71 → 39.33 µs | 42.50% [41.76%, 43.20%] | 53,616 B |
| TESS, discovery | 13.00 → 8.27 µs | 35.93% [35.64%, 36.29%] | 28,356 B |
| TESS, confirmation | 13.13 → 8.63 µs | 33.61% [30.77%, 35.89%] | 28,356 B |

The improvement applies when preparing rank maps. With warm tables the two Kepler worker comparisons measured 46.39 and 45.91 MH/s with shared ranks, versus 46.25 and 45.85 with the prior two-pass release. TESS A measured 305.46 versus 309.97 MH/s, and TESS B measured 551.90 versus 540.56 MH/s. All matched on counts and share nonces. These short comparisons establish parity. The measured speedup from sharing the rank map is in preparation.

Five alternative layouts for the GPU ticket worklist were also tested. The promotion threshold was a paired gain of at least 0.5% with a 95% interval above zero on both models. None qualified. For example, storing only the nonce and digest offset used 8 bytes per ticket and recomputed the key during finishing. It changed Kepler throughput by +0.40% and TESS by −3.27%. Production retains the 40-byte packed ticket. [Scratch-layout results](alternate-scratch.csv)

## Reproduce

The [captured-job instructions](../../../../docs/metal-benchmark.md) cover how to capture a single slot and replay its header locally. The commands below reproduce both measured windows.

```sh
cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer \
  --features metal-bench --example metal_selected --example metal_rank_source
node/target/release/examples/metal_selected "$DATASET" "$CAPTURE" twopass-captured 0 96 0
node/target/release/examples/metal_selected "$DATASET" "$CAPTURE" twopass-captured 0 96 2147483648
node/target/release/examples/metal_rank_source "$DATASET" "$KEPLER_CAPTURE" "$TESS_CAPTURE" 128 0
```

Use fresh trained weights and phase 1 for the rank confirmation. The private capture is required to reproduce the exact tickets and header from this run. A new capture measures the model assigned by the pool at capture time.
