# Faster exhaustive tickets and zero-copy model preparation

The 32-core M1 Max GPU completed **2.143 million exhaustive Kepler tickets/s** on a fresh trained model where the previous kernel completed **1.282 million/s**. The same change raised exhaustive TESS throughput from **1.434 to 2.431 million tickets/s** on held-out weights. Each result counts complete 32-byte tickets. This run used the release at `25e01a1` as the baseline, 64 GiB of unified memory and the production scanner geometry.

## Exact dense matrix products on the GPU

For each nonce, the largest dense layer multiplies a 32×16 matrix of output errors by a 16×768 matrix of inputs. The new kernel computes 8×8 tiles with SIMD-group matrix multiply-accumulate. Six successive 128-column slabs cover the inputs, so each threadgroup needs 6,944 bytes of scratch. All partial sums are integers with magnitude at most 1,024. FP16 represents them exactly. The shader then applies the usual integer clipping, per-weight salts and digest reduction. The M1 Max uses this specialization for the two validated compact exhaustive layouts. Pipeline creation checks SIMD width, thread count and threadgroup memory limits and falls back to scalar FP16 or integer as needed. [Apple Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)

The three-arm replay alternates the original integer kernel, scalar FP16 and the shipping slab pipeline. It uses all six orders, compares every ticket byte, probes the CPU reference including the maximum nonce, and requires the slab pipeline to be active. Each confirmation arm evaluated 1,572,864 nonces in 96 paired blocks. The intervals below resample complete six-order cycles 20,000 times; they describe repeat timing on the measured machine and fixtures. [Paired samples](shipping-kernels.csv) · [Results including scalar FP16](shipping-summary.csv)

| Exhaustive workload | Integer MH/s | Matrix slabs MH/s | Paired throughput gain (95% interval) |
| --- | ---: | ---: | ---: |
| Kepler E, discovery | 1.083 | 2.072 | 91.25% [89.49%, 93.12%] |
| Kepler L, confirmation | 1.282 | 2.143 | 67.24% [65.75%, 68.62%] |
| TESS A, discovery | 1.413 | 2.398 | 69.82% [68.92%, 70.76%] |
| TESS C, confirmation | 1.434 | 2.431 | 69.57% [69.09%, 70.04%] |

The pool normally assigned the selective path to the two TESS models in this test. The table measures what happens when their exhaustive path runs. An earlier implementation staged all 768 input columns using 27,424 bytes per threadgroup. It helped TESS and lost time on Kepler. [Exploratory tile comparisons against scalar FP16](matrix-tiles.csv)

## Useful work on a dense job

A loopback peer alternated build order across four seeds on a captured Kepler job. Each pair received identical weights, a common 250,000 share difficulty, and the same sequence of one-second header refreshes for 16 seconds. These worker timings include setup and shutdown. A share counted as timely if the peer received it before sending the next header.

Both workers chose exhaustive. Over 64 offered seconds per build, the updated worker returned **504 timely CPU-verified shares** versus **332** for the release. Time to the first verified share fell on all four seeds. This is a local work-service measurement; it cannot measure pool credit or network stales. [Per-visit counters and timings](dense-worker.csv)

## Direct factor writes in unified memory

A single training row represents its linear gradients as output errors and inputs. Previously, the host expanded those products into a full gradient, scanned or folded them, and copied factor bytes into the GPU-visible row. The table builder now writes the factors straight to the packed row, computes its single-row digest from the factors, and retains only convolution gradients in scratch. Samples with zero output error still supply the exact linear inputs. The full-gradient API and the independent CPU share verifier keep their original results.

For KEP1, convolution scratch costs **5,440 bytes per setup worker**, down from **104,000 bytes**. Direct writes also eliminate staging 834 bytes per sample: **11,178,936 bytes per Kepler model** and **5,912,226 per TESS model**. These are logical bytes of staging removed on unified memory.

For the final preparation test, each arm filled actual, preallocated Metal shared buffers with eight CPU workers, alternating between two trained models. The timer covers the whole `Table::build_into` call. Every paired fill agreed on the padded rows, live bits, single-row digests and 64 reference tickets. The benchmark checked poisoned padding and reused the same buffers for successive weights. The baseline executable was verified against the previous revision and independently built from the candidate. Both arms ran 32 fills per fixture in eight paired process groups. The 95% intervals resample whole process pairs. [Mapped timings](mapped-samples.csv) · [Paired summaries](mapped-summary.csv)

| Model | Median preparation, old → new | Preparation throughput gain (95% interval) |
| --- | ---: | ---: |
| Kepler B | 112.20 → 87.66 ms | 31.62% [19.36%, 45.95%] |
| Kepler C | 106.34 → 85.63 ms | 30.75% [17.97%, 47.12%] |
| TESS B | 51.40 → 42.62 ms | 21.68% [17.92%, 25.22%] |
| TESS C | 54.12 → 44.40 ms | 21.96% [20.32%, 23.53%] |

Direct copying into the destination alone produced mixed results. Avoiding the dense expansion was the part that consistently paid off on both models. Earlier CPU-buffer tests crossed the staging and zero-error shortcuts before adding factor-only digest construction. [Host-buffer factorial](setup-summary.csv)

A separate worker replay measured the interval from a changed model to the first CPU-verified solution received by a local peer. Each worker parked on its first solution; then the paired worker received the same job. Across 24 jobs per model, median first-solution latency fell **173.16 → 160.18 ms on Kepler** and **122.43 → 106.81 ms on TESS**. The independent CPU oracle verified the solutions. In another replay with 1.8-second model visits, the new builder delivered 1,456 versus 1,480 timely Kepler shares and 3,953 versus 3,959 TESS shares. That short-window test did not establish an increase in shares per second. [First solutions](first-solution.csv) · [Fixed-duration model changes](job-changes.csv)

## Sub-1% Kepler and scanner choice

On the public Kepler B model **0.716%** of nonces qualified for the pair table. Across 96 matched ranges, the installed two-pass screen ran **12.84% faster** than direct selective hashing (95% interval 12.29% to 13.41%). One additional early-exit change gained 1.04% on independent Kepler ranges, but its TESS estimate was −0.18%. Neither it nor the worklist-sharding variants met the 0.5% gain and positive 95% lower bound on both slots. The selective hot path stays as benchmarked in the previous release. [Selective experiments](kernel-summary.csv)

The public sub-1% fixture (B) and the denser archived fixture (E) gave different answers on the same 4,194,304-nonce window. On B, the two-pass path completed 29,824 tickets in about 2 ms. Exhaustive completed every nonce in 3.16 s. On E, the direct selective path could complete only 44 tickets even with a full pair table, while exhaustive completed the range in 3.78 s. These exploration runs used the incumbent scanner. [Matched range counters and wall times](engine-crossover.csv)

The newly captured model (L) lies closer to the boundary. A fully built pair table let two-pass reach about 2.83 MH/s there. We tested switching based on measured table-build cost, observed exhaustive work and the rate of a partially built screen. The delayed controller began in exhaustive mode and required a verified gain before switching. On two matched 20-second visits it switched at about 11.95 s. It completed 0.8–1.3% fewer tickets/s over the entire visits than the shipping matrix kernel. On four-second visits it never switched and spent 11.8–12.5% of throughput on exploration. The shipping engine policy retains its earlier selection and retry rules. [Controller trial, including setup and actual submissions](engine-visits.csv)

This comparison also illustrates why the controller needs two measurements. A job may have a faster settled kernel and still end too soon to repay table construction. A dispatch-duration controller could target responsiveness; choosing between kernels requires estimates of both payoff and switch cost.

## Reproduce on your Mac

Use the pinned dataset and the [public A/B/C weights and headers](../2026-11-28-m1-max/README.md). A snapshot directory contains `slot-N.bin`, `slot-N.hash` and an 80-byte `slot-N.header` for the selected slot. For a fresh private capture follow the [capture instructions](../../../../docs/metal-benchmark.md). L identifies the fresh Kepler model tested here, and E is a separate archived dense model. Their private captures stay local.

```sh
cargo build --manifest-path node/Cargo.toml --release --locked -p neb-gpuminer \
  --features metal-bench --example metal_factorial --example metal_selected \
  --example metal_crossover --example metal_table_handoff

# All three exhaustive kernels; use slot 1 for TESS.
node/target/release/examples/metal_factorial "$DATASET" "$SNAPSHOT" exhaustive-dense 0 4 96 2147483648

# Sub-1% same-range direct vs two-pass and the exhaustive crossover.
node/target/release/examples/metal_selected "$DATASET" "$SNAPSHOT" twopass-captured 0 96 0
node/target/release/examples/metal_crossover "$DATASET" "$SNAPSHOT" 0 0

# Alternate two packed weight files in reusable, GPU-visible Metal buffers.
node/target/release/examples/metal_table_handoff "$DATASET" 0 "$WEIGHTS_B" "$WEIGHTS_C" 8 0
```

For the mapped A/B test, build the same handoff example against each revision, alternate executable order, then repeat with phase 1 to reverse the weights. The reported setup rate gains are distinct from the steady exhaustive kernel rates above.

The [first-solution replay](first_solution.py) accepts `--baseline`, `--candidate`, `--dataset` and `--payout-file`. Use the same seed for both workers and run with Python 3.11+ and NumPy. The oracle checks both submissions even when the first reported nonce differs.
