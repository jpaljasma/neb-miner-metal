# Faster Metal lookup construction on M1 Max

The new builder passed the +0.5% lower-bound gate on each of three public holdouts. It reduces the time spent building lookup tables. The sparse-share pilot showed essentially unchanged throughput once the tables were ready. These results do not establish a live performance floor or a sustained 175 MH/s.

## Matched worker results

The control was the release at `d8d72d8` (SHA-256 prefix `6c7b933`). The candidate (`3e9f63e`) changes `metal_pairs.rs` and `tess_triples.metal`. Each fixture used 24 fresh matched header sequences in alternating order at difficulty 2²⁰. Both arms enabled triple mode and four synthetic Sky threads. Rates are geometric means of completed two-slot tickets per wall second from the first job through shutdown, including construction, verification and header rolls.

| Fixture | Visit | Control MH/s | Candidate MH/s | Gain (95% CI) | Wins | Sky batches, control / candidate | Queued at close, control / candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Trained C](gate-trained-C.jsonl) | 6 s | 14.548 | 14.917 | +2.53% (+1.52% to +3.56%) | 21/24 | 788 / 789 | 1 / 4 |
| [RPC 23,729](gate-rpc-23729.jsonl) | 6 s | 37.650 | 39.077 | +3.79% (+1.47% to +6.16%) | 20/24 | 737 / 768 | 10 / 8 |
| [Block 36,529](gate-recent.jsonl) | 20 s | 103.965 | 110.420 | +6.21% (+3.22% to +9.29%) | 23/24 | 2,500 / 2,450 | 31 / 35 |

Each two-sided interval uses paired log rate ratios and Student’s t with 23 degrees of freedom. Grouping adjacent opposite-order pairs into 12 blocks gave lower bounds of +1.36%, +1.09% and +3.06% respectively. Both dense fixtures exceeded the TESS triple limit and exercised cached pair construction. Both arms completed the TESS triple table in all 24 pairs on block 36,529. The replay used fixed model weights within each visit. A separate device test exercised model turnover.

Three visits on block 36,529 stopped at the nonempty submission queue check. Control triggered it at zero-based indices 2 and 23, and the candidate at 9. All three passed the final mismatch, fallback, pressure and write-error checks. The last two had one pending write apiece at close. At index 23 the candidate had already completed an unmatched visit at 109.201 MH/s. We restarted each incomplete pair with the same order, headers and executable hashes. All 72 completed pairs are included. At index 11 the candidate ran at 81.06 MH/s against 103.42 for control. The forced-close counts above do not measure pool rejects or stale shares.

## Construction experiments

The two discovery sweeps built 524,288 digests per slice on the public [36,529 models](../2026-12-13-combined-pairs/recent). Columns are table, block, mask, starting entry, length, wall seconds, million entries per second and BLAKE3 of the entire output slice. Table 0 builds Kepler pairs, 2 builds triples for the first 742 Kepler ranks and 3 builds TESS triples. The timer includes dispatch through completion. It excludes initial allocation, hidden pair preparation for triples and output hashing. Each block rotates the order and odd blocks reverse it. Block zero warms the pipelines.

- [First sweep](factor.csv) crossed specialization (1), retaining the six aligned inputs per row (2) or just unrolling the loop (4), adding disjoint lane bits (8) and unconditional hidden reads with masking (16). Mask 11 improved all three tables without the unconditional reads.
- [Second sweep](fold.csv) added the shorter digest reduction (32) and varied SIMD groups per threadgroup as `1 << ((mask >> 6) & 3)`. Relative to mask 0, mask 171 gained 49.53% on Kepler pairs, 23.44% on Kepler triples and 33.34% on TESS triples across eight timed blocks. Each percentage is the geometric mean of within-block rate ratios. The selected pair pipeline reported zero static threadgroup bytes and width 32. These are measured construction rates. We did not measure occupancy or cycles.

An initial experimental reduction put components in the wrong lanes and failed the slice hash check. The corrected version swaps lane bits 0 and 2 to restore weight modulo eight. Every variant in the recorded 504 and 459 rows matched the full slice for its table and block. The worker uses separate pair and triple entry points and dispatches four SIMD groups when the slice fits exactly and the device allows 128 threads. Otherwise it uses one group. The cache size and selection rules stay unchanged.

## Kepler coverage

The [pilot](pilot.jsonl) used discovery sequence 168 at difficulty 2³¹ for three 39-second visits. The warm window spans the first and last periodic samples after the last table completed. The workers ran in the order shown.

| Arm | Tables ready | Warm GN/s | Eligible | Warm MH/s | Full visit MH/s |
|---|---:|---:|---:|---:|---:|
| Production (0) | 4.50 s | 1.7253 | 9.2300% | 159.248 | 142.042 |
| New builder with partial Kepler triples (2) | 21.80 s | 1.6229 | 9.9306% | 161.162 | 84.237 |
| New builder alone (1) | 3.76 s | 1.7252 | 9.2300% | 159.234 | 144.833 |

The [partial cache](kepler.patch) uses a 20,480 MiB budget per generation. It prioritizes TESS, then takes 1,495 Kepler ranks, as in the [earlier experiment](../2026-12-14-adaptive-triples/README.md). More eligible tickets came at the cost of slower screening and a much larger startup deficit. We excluded it from qualification. The other pilot visits used sequence 185 at difficulty 2²⁰. Each pilot visit used four synthetic Sky threads. A single visit per arm cannot establish a sustained improvement.

## Verification

The release library, combined worker and Metal combined tests passed 28 regular and 12 explicitly enabled tests. The device tests covered turnover, partial tables, overflow recovery, equality and predecessor targets. Both slots passed exhaustive comparisons on Trained C, RPC 23,729 and HF 15,899. The CPU selection checks covered 65,536 nonces and 2,051 ending at the maximum nonce. After warmup, both binaries returned [identical ordered nonces](headers.json) on complete jobs 4 and 5 from discovery sequence 193, difficulty 2²⁰. Counts were 352 and 361. Each SHA-256 covers the little-endian 32-bit nonce stream for that job.

## Reproduction

Use separate release targets on an exclusive M1 Max. Build with `cargo build --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal --bin neb-miner-metal`. Set `CONTROL` and `CANDIDATE` to the two executables and `DATASET` to the pinned mainnet dataset. Use Python 3.11 or newer. The driver uses a fresh public seed and the existing [worker harness](../2026-12-13-kepler-batches/replay.py).

```sh
results=pow/bench/results/2026-12-14-lookup-builder
python3 -B "$results/replay.py" score "$results"/gate-*.jsonl
out=$(mktemp -d)
for fixture in trained-C rpc-23729 recent; do
  python3 -B "$results/replay.py" "$out/gate-$fixture.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$fixture"
done
python3 -B "$results/replay.py" score "$out"/gate-*.jsonl
```

For discovery only, apply [factor.patch](factor.patch) to a separate copy of `d8d72d8`, then [fold.patch](fold.patch) on top of that. Run the corresponding command after each patch. For the rejected large-cache variant apply [kepler.patch](kepler.patch) to the candidate instead and set `NEB_ADAPTIVE_TRIPLES_MIB=20480`.

```sh
export NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples
fixture=pow/bench/results/2026-12-13-combined-pairs/recent
# After factor.patch
cargo run --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal --example combined_pairs -- "$DATASET" "$fixture" 0,1,2,3,4,5,8,9,10,11,12,13,16,17,18,19,20,21,24,25,26,27,28,29 6 13
# After fold.patch
cargo run --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal --example combined_pairs -- "$DATASET" "$fixture" 0,11,27,43,59,75,91,107,123,139,155,171,187,203,219,235,251 8 13
```
