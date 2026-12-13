# Reusing hidden outputs in combined Metal mining

The control is the [paired worker](../2026-12-13-combined-pairs/README.md). The [previous cache experiment](../2026-12-13-combined-cache/README.md) spent 47.32 seconds reaching a full TESS table while mining. Building both pair tables on separate queues failed the Trained C gate. The new opt-in worker keeps pair construction synchronous and overlaps only the progressive TESS triple slices with mining.

## What changed

- Each hidden output has its own salt and 768 inputs. An error of zero means the row contributes exactly zero to that output. The [Metal builder](../../../gpu/tess_triples.metal) stores one independently folded eight-word result per output and live row. Pairs can use this result whenever at least one error is zero. A second scratch table supplies the analogous pair results for triples. When all errors are nonzero the kernel sums signed products, then folds the gradient. Clipping and folding a whole digest before combining it with another row would be incorrect.
- This uses 1,024 bytes per row or pair. For 742 live TESS rows the scratch table needs 269.19 MiB. It is released when the final slice is published. The finished triple cache occupies 2.04 GiB. The cap of 1,024 live rows permits about 5.35 GiB per generation, subject to the device's individual buffer limit. At most two generations of triple data are kept. Larger TESS models use accelerated pairs. No CPU thread count was increased.
- The [host](../../../../node/crates/neb-gpuminer/src/metal_pairs.rs) sorts surviving ranks ahead of new ranks in their prior order. It aliases the old allocation only for an identical retained prefix that fits. Otherwise a GPU pass remaps the previously completed tetrahedron in groups of up to 4,194,304 entries. The remaining 131,072-entry slices check for reusable entries before computing new digests. Reuse requires identical packed gradient bytes. A rank change never changes the sample sequence or slot order.
- The [screen](../../../gpu/combined_pairs.metal) uses a dedicated Kepler kernel, 16-bit rank tags with widened accumulation, and indirect TESS dispatch. For two live draws the rank sum is below the tag because each rank is below 16,384. Three TESS ranks are below 1,024 each when triples are enabled. Higher live counts are discarded before decoding. Each hit is verified independently. Only evaluated combined tickets count toward throughput.

## Correctness and reuse

The synthetic turnover test flips bit zero of packed byte 700 in the public TESS weights at height 36,529. This is a controlled perturbation. It does not estimate how much typically survives a chain update. The new model had 737 live rows and 664 identical survivors. The old prefix supplied 49,013,160 entries, about 73% of the new table. In a serialized device test, initial setup took 4.33 seconds for both slots and TESS refresh took 1.23 seconds with unchanged Kepler storage. The CPU reference matched the GPU count and ordered hit list across 65,539 nonces, including 6,003 eligible tickets, 764 reused triples and 235 rebuilt triples.

The device tests also cover an incomplete old table, missing rows, repeated samples, exact-target equality, its predecessor and a partial dispatch ending at the maximum nonce. Exhaustive parity passed on both slots for HF 15,899, Trained C and RPC 23,729 using `metal_factorial` in `exhaustive-dense SLOT 4 6 2147483648` mode. Matrix threadgroup storage was 1,152 bytes. The new cache kernels reported zero static threadgroup storage.

## Measurement

Use matched release binaries from the paired and cache checkouts on base `bb72e25`. Actual SHA-256 digests are in the raw records. The [replay](../2026-12-13-combined-cache/replay.py) uses synthetic four-thread Sky work, alternating visit order and elapsed wall time from the first job through shutdown. Count all completed pairs. A two-sided 95% Student interval uses paired log throughput ratios with 23 degrees of freedom. The lower bound must exceed +0.5% on each holdout. Both six-second fixtures exercise the pair builder and screening because their TESS models exceed the triple limit.

All 48 matched pairs favored the new candidate. Both lower bounds passed the standard worker improvement gate. The last column counts messages still in the outbound queue when the replay socket closed, control then candidate. No mismatches, fallbacks, backpressure or write errors were recorded.

| Public model | Control MH/s | Candidate MH/s | Paired gain (95% CI) | Queued at close |
|---|---:|---:|---:|---:|
| [Trained C](trained-C.jsonl) | 7.626 | 10.487 | +37.51% (+34.79% to +40.29%) | 2 / 2 |
| [RPC 23,729](rpc-23729.jsonl) | 26.730 | 33.358 | +24.80% (+24.36% to +25.23%) | 4 / 2 |

The [120-second public-model trial](sustained.jsonl) completed 14,175,827,924 tickets over 120.085 seconds including startup and 35 rollovers. The full visit averaged **118.05 MH/s**. The triple table finished at 6.43 seconds. Periodic samples after completion averaged 122.90 MH/s. All five audits passed. The worker processed 671 synthetic Sky batches and left no outbound messages queued at shutdown. This is one diagnostic run. The confidence intervals above apply only to the two pair-path holdouts. Sustained rates depend on model eligibility and turnover.

A [40-second diagnostic](diagnostic.jsonl) on the public 36,529 model pair took 8.18 seconds to reach a complete cache. Throughput was 86.27 MH/s versus 75.76 for the control including setup, and 100.88 versus 78.63 MH/s between periodic samples after each table was ready. The prior 47.32-second setup was a different visit, so the apparent construction improvement is descriptive. The warm rate alone does not qualify a sustained target.

## Replay

Use the pinned dataset and an exclusive GPU. In each checkout build with a separate Cargo target directory. Set `CONTROL` and `CANDIDATE` to the corresponding absolute binary paths. Use Python 3.11 or later.

```sh
cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer --features metal --bin neb-miner-metal
export NEB_COMBINED_PAIRS=1 NEB_MAINNET_DATASET="$DATASET"
cargo test --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer --features metal \
  --lib --test metal_combined -- --ignored --test-threads=1 --nocapture
bench=pow/bench/results/2026-12-13-combined-cache
for f in trained-C rpc-23729; do
  python3 -B "$bench/replay.py" triples "$f.jsonl" --fixture "$f" \
    --control "$CONTROL" --candidate "$CANDIDATE" --dataset "$DATASET"
  python3 -B "$bench/replay.py" score "$f.jsonl" --fixture "$f"
done
python3 -B "$bench/diagnostic.py" "$CONTROL" "$CANDIDATE" "$DATASET" diagnostic.jsonl 104 40 triples control
python3 -B "$bench/diagnostic.py" "$CONTROL" "$CANDIDATE" "$DATASET" sustained.jsonl 105 120 triples
```

## Local trial

From the candidate checkout, `./start-neb.command --trial-30m "$BASELINE_LOG" --sky "$SKY_URL" --sky-threads 4` opts into pairs and triples, pauses the separate baseline supervisor using its current event log, waits for the prior worker to exit and starts a 1,800-second trial from the first job. The trial releases only the pause it created and verifies the resumed baseline's authorization, new work and increasing counts. Closing the dashboard leaves the worker running. Keep the baseline supervisor open. A forced system shutdown or uncatchable process kill can interrupt cleanup.
