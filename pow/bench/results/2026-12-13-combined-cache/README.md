# Combined cache experiment

The existing [two-slot lookup worker](../2026-12-13-combined-pairs/README.md) is the control. This experiment keeps its default settings. The candidate needs both paired mining and an explicit `NEB_CACHE_EXPERIMENT` value. The release control was built from the paired lookup source on base `bb72e25` and matched the active executable byte for byte before testing. The JSONL records pin the actual replay binaries, including the uncommitted changes above that base.

## Decision

Keep paired lookups as the control. The [initial pilot](pilot.jsonl) on public weights at height 36,529 gave overlap alone 62.63 MH/s versus 58.69 in one eight-second visit. The triple candidate completed 46.76 MH/s versus 73.96 for the control over 45 seconds. These were single exploratory visits, with one message still queued at the triple visit's forced disconnect.

The [24 paired Trained C visits](trained-C.jsonl) rejected overlap alone. Geometric mean throughput fell from 5.014 to 4.731 MH/s. The paired change was **−5.66%** with a two-sided 95% interval of **−7.24% to −4.05%**. All pairs are included. The control had one unsent message at forced closure and overlap had three in total. No mismatches, fallbacks, backpressure or write errors were reported. A failed required holdout precludes promotion, so the remaining confirmation runs were skipped.

A separate [diagnostic](warm.jsonl) used the same public model pair, a fresh header sequence and 75 seconds per build. Rates are millions of completed combined tickets per second. Ready time is elapsed wall time from the first job to the last table completion message. The warm interval runs from the first five-second sample after readiness through the last periodic sample. These single visits include four synthetic Sky threads and have no confidence bound.

| Build | Ready (s) | Completed tickets | Full visit MH/s | Warm MH/s | Header rolls | Unsent at close |
|---|---:|---:|---:|---:|---:|---:|
| control | 1.78 | 5,153,710,974 | 68.68 | 69.97 | 15 | 0 |
| triples | 47.32 | 3,956,818,733 | 52.72 | 80.75 | 10 | 1 |

At 75 seconds the triple variant was 1.20 billion tickets behind. Holding the measured warm rates constant would take another 111 seconds to catch up, about 3.1 minutes from the start. That extrapolation assumes unchanged weights and stable rates. Neither build reached the sustained 100 MH/s target. Prioritize avoiding rebuilds and measuring actual model lifetimes before increasing table size.

Exhaustive parity checks passed on Kepler and TESS for HF 15,899, Trained C and RPC 23,729 with `metal_factorial` in `exhaustive-dense SLOT 4 6 2147483648` mode. The matrix pipeline reported 1,152 bytes of threadgroup storage.
The device tests compared a partial triple prefix against CPU selection on a 65,539-nonce tail ending at the maximum nonce. They verified target equality and predecessor rejection for eligible triples, identity reuse, and remapping with both missing rows and unpublished entries. The CPU audit matched at least 128 reference triples, including repeated samples. No new live deployment was made.

## What transfers to other miners

1. Check the proof definition and the cost of each stage before comparing rates. A consensus change can turn a one-slot problem into a joint probability problem. A screened nonce counts only when the full proof ticket has been evaluated. Track pool credit, rejections and stale work independently.
2. Find an exact reusable intermediate. Here, a sample gradient depends on dataset and model. The sum is symmetric in sampled rows and the nonce still enters the final independent hash. Cache unordered combinations **with replacement**. Never add already clipped or hashed results. Use this method only when the proof and selection rules allow it.
3. Estimate the memory and the fraction of useful work before allocating. For n live rows and 32-byte digests, pairs use `32 n(n+1)/2` bytes and triples use `32 n(n+1)(n+2)/6`. Include both generations during turnover. For independent slots multiply their eligibility probabilities. With the public 36,529 weights, the earlier matched kernel counts imply 7.70% eligibility with pairs and 9.23% with TESS triples. At the latter fraction, 100 million tickets/s requires approximately 1.083 billion screens/s even before startup losses.
4. Screen the more selective slot first. Compact successful lanes on device with a SIMD prefix sum and one atomic reservation per group. Keep the key and addresses in GPU-accessible storage. Only transfer completed counts and hits to the host. On a different GPU, check actual SIMD width, buffer alignment, integer bounds and queue dependencies.
5. Preserve completed data across jobs. Compare all inputs that determine the cached value, including the dataset, sample mapping, arithmetic version and packed row bytes. Fail closed on stale ranks, unfinished entries or failed commands. Recheck submitted shares independently and use equal-target and predecessor probes to detect off-by-one or byte-order errors.
6. Charge construction and turnover to elapsed time. For a blocking incremental setup cost C, control rate R and warm candidate rate S above R, break-even time is `C S/(S-R)`. For overlapping builds, measure the integrated ticket deficit while filling, then divide by the warm throughput advantage. If the table usually expires sooner, keep the smaller cache.

## Candidate

| Variant | Change |
|---|---|
| `overlap` | Each slot submits a bounded pair slice on its own Metal queue. Publish its prefix only after successful completion. The scan can proceed with prior entries while the slice is outstanding. |
| `indirect` | Compute the TESS dispatch size from compacted Kepler survivors on the GPU. Combine completed counts across active lanes. |
| `both` | Apply both changes. |
| `triples` | Add the progressive TESS triple table to both changes for 1–832 live TESS rows. Larger sets use the pair kernel. |

The [builder](../../../gpu/tess_triples.metal) uses one 32-lane SIMD group per triple, signed products, a closed-form salt sum and a mask of active hidden outputs. It fills 16,384 entries per slice after both pair tables are complete. The [host](../../../../node/crates/neb-gpuminer/src/metal_pairs.rs) checks a sample at first publication, every 1,048,576 entries and completion. A retained table stays in place for the same mapping and identical live gradients. For a partial match, the builder can read the prior completed prefix only if all three ranks map to byte-identical rows. The existing pair reuse threshold applies. One old generation plus the new one uses at most 5.75 GiB for triple digests. No new CPU threads are used. Separate queues permit overlap. No hardware concurrency measurement is implied.

## Reproduction

Use a free GPU, a pinned mainnet dataset and a separate Cargo target. Run from the repository root. Point `CONTROL` at the paired release and `CANDIDATE` at the isolated candidate release. Do not compare against the exhaustive release. The script has no pool client and refuses to run if it detects a live miner.

```sh
bench=pow/bench/results/2026-12-13-combined-cache
export NEB_COMBINED_PAIRS=1 NEB_MAINNET_DATASET="$DATASET"
cargo test --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer \
  --features metal --lib --test metal_combined -- --ignored --test-threads=1
python3 -B "$bench/diagnostic.py" "$CONTROL" "$CANDIDATE" "$DATASET" warm.jsonl 102 75 control triples
python3 -B "$bench/replay.py" overlap trained-C.jsonl --fixture trained-C \
  --control "$CONTROL" --candidate "$CANDIDATE" --dataset "$DATASET"
python3 -B "$bench/replay.py" score trained-C.jsonl --fixture trained-C
```

Use `--first` and `--last` to split a holdout into disjoint blocks. Concatenate the complete records before scoring. The full protocol uses 24 alternating pairs per fixture with independent headers, a loopback worker and four synthetic Sky threads. Trained C and RPC 23,729 use six seconds per visit. Their larger TESS sets do not exercise triples. The separate recent-model test uses 120 seconds per visit and requires a completed cache for the triple variant. Use `score` without a fixture on the concatenated 72 records for the full decision. A two-sided 95% Student interval uses the 24 paired log throughput ratios. Every lower endpoint must exceed +0.5%. Separately, the lower 95% bound for recent-model throughput must reach 100 MH/s. A single diagnostic visit cannot pass either test.
