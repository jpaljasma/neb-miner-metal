# Partial triple caches on M1 Max

The [candidate](adaptive.patch) adds Kepler triples and allows partial TESS tables on models with more than 1,024 live rows. It is a replay experiment against `d8d72d8`. The production worker keeps its original pair and TESS paths.

## Decision

Reject the paced candidate. On [Trained C](gate-trained-C.jsonl), throughput fell from **14.372 to 10.430 MH/s**, a change of **−27.43%** (two-sided 95% interval −29.26% to −25.55%). The candidate lost all 24 pairs. Each required holdout must have a lower bound above +0.5%, so qualification stopped after this one. The result applies to the combined cache policy during short visits. It does not isolate the Kepler selector or establish a warm throughput difference.

Each pair used a fresh shared header sequence, alternating order and six seconds per visit. The geometric means include model setup, mining, header changes, verification and shutdown. The interval uses the paired log-rate differences and 23 degrees of freedom. The control and candidate processed 779 and 776 synthetic Sky batches with four threads. Two and one submissions respectively remained queued at forced closure. The harness checked for mismatches, fallback, backpressure and write errors.

Across all visits eligibility rose from 0.7765% to 0.7825%, but screening fell from 1.856 to 1.334 billion nonces per wall second. Neither arm finished a TESS triple table on this fixture. The candidate prioritized TESS construction ahead of Kepler. More memory alone did not make construction cheap enough.

## What the cache costs

A table for the first `k` ranks stores `k(k+1)(k+2)/6` digests at 32 bytes each, including repeated draws. Construction also needs 1,024 bytes per unordered pair. The 1,495-rank Kepler table took 16.63 GiB for digests and 1.07 GiB for temporary outputs.

With `a` live rows among `n`, a complete prefix adds approximately `560 × (k/n)³ × (1 − a/n)¹³` to the slot acceptance probability. There are 560 ways to place three live draws among 16. The other slot still has to pass. All distinct triples have the same expected frequency under uniform draws. A repeated rank gives fewer permutations. Sorting by past nonce frequency would mostly fit noise.

The candidate reserves space for turnover, honors the device buffer limit and budgets TESS first. It skips prefixes with less than or equal to 1% estimated relative eligibility gain before costs. That heuristic does not predict the lifetime of a model. Cold partial tables prefer rows with fewer nonzero hidden errors so more outputs can reuse the pair calculation. On a model change, byte-identical packed rows retain priority in previous rank order. Shrinking a table clamps the reused prefix to the new allocation. Only completed entries are eligible.

## Discovery

[Block 36,529](fixed.jsonl) used two 68-second visits on identical public jobs at difficulty 2³¹ with four synthetic Sky threads. The corrected large-slice candidate ran first. Warm rates use the first and last periodic samples after the final table completed for each worker.

| Worker | Ready (s) | Warm GN/s | Eligible | Warm MH/s | Whole visit MH/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production | 4.67 | 1.552 | 9.23% | 143.23 | 133.97 |
| With Kepler triples | 24.96 | 1.508 | 9.93% | 149.75 | 102.54 |

The candidate finished 23.46% behind. At the observed warm rates it would catch up about **396 seconds** from startup if the model and rates held steady. This is an extrapolation from one pair. It does not establish a sustained gain.

[Dense TESS trials](diag.jsonl) allocated 6,144 MiB per generation. On Trained C and RPC 23,729, 524,288-entry construction slices crowded out mining. Neither prefix finished during those 12-second visits. [Paced construction](paced.jsonl) reduced speculative slices to 32,768 entries and allowed full-size mining dispatches between them. In separate nine-second visits it reached 11.74 versus 15.44 MH/s on Trained C and 35.62 versus 44.62 MH/s on RPC 23,729. The paced 22-second block 36,529 visit reached 110.66 versus 113.78 MH/s with 20,480 MiB. A short visit includes unfinished construction. Arm 0 denotes production, 1 the initial builder, 2 the corrected large slices and 3 the paced version. The suffix is the budget in MiB.

## Verification

Two early Kepler discovery visits triggered a digest audit and switched to exhaustive work. They were excluded from performance comparisons. A 30-bit digest index can exceed the 32-bit word-offset range when multiplied by eight. The corrected builder widens before scaling both reads and writes. It completed 558,011,740 entries and passed the checks in the 68-second visit. The earlier dense TESS trials stayed below that boundary.

The paced version passed 29 regular Rust tests and 13 explicitly enabled device or dataset tests. Two end-of-range headers matched the CPU selection oracle, including 69 additional Kepler triples and 17,757 excluded triples. The tests exercised equality, predecessor rejection and shrinking an unfinished table. The existing TESS turnover check covered 764 reused and 235 rebuilt triples. Exhaustive parity passed for both slots on HF 15,899, Trained C and RPC 23,729. The paired example checked 65,536 and 2,051 nonces.

## Reproduction

Use two clean copies of `d8d72d8` with separate Cargo targets. Apply `adaptive.patch` at the candidate root with `git apply`. For the large-slice discovery variant only, apply [burst.patch](burst.patch) on top. Build each with `cargo build --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal --bin neb-miner-metal`. The [driver](replay.py) sets a fresh public seed and the 20,480 MiB budget. Use an exclusive GPU and the pinned dataset.

The recorded hashes start with `6c7b933` for production and `d16711a` for the paced candidate. Scoring the recorded holdout returns exit status 1 because the gate failed.

```sh
bench=pow/bench/results/2026-12-14-adaptive-triples
out=$(mktemp -d)
python3 -B "$bench/replay.py" "$out/trained-C.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" trained-C
python3 -B "$bench/replay.py" score "$out/trained-C.jsonl"
```
