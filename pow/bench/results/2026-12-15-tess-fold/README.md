# Faster TESS triple construction on M1 Max

## Design

The worker builds TESS triples and refreshes their outer layers using eight weights per load. Kepler screening and pair arithmetic stay unchanged.

* Each aligned 16-byte load reads eight signed weights. The row stride is 3,648 bytes and the first short starts at byte 160. Widen before summing three terms. The 165 groups cover layers 2, 3 and 4 with boundaries at 80 and 85. Reduce the lower and upper halves back to the eight digest lanes.
* Clip each sum to [−256, 256]. The largest salt is 4 × 7,919 + 639 = 32,315. It cannot change the sign bit of a signed short. Sign extension after the XOR gives the original 32-bit word. Accumulate modulo 2³².
* For index i, estimate the highest rank from the cube root of 6i + 1. For rank c, six times the first index is (c + 1)³ − (c + 1). Clamp the estimate and correct it in either direction using exact integer comparisons. At the 1,024-rank cap, 6i + 1 and all tetrahedral products fit in a 32-bit unsigned integer. The remap and refresh kernels share this decoder.
* Launch one 32-lane SIMD group per threadgroup for new triples. Each group writes exactly one entry. Pair and refresh dispatch widths stay unchanged. No new tables, CPU workers or threadgroup scratch are needed.

## Discovery

[The 16-arm grid](discovery.patch) tests every combination on public block 36,529. The bits select eight-weight loads (1), signed 16-bit XOR after clipping (2), cube-root rank estimation (4), and one SIMD group per threadgroup (8). Mask 0 uses the original builder. Each arm processes the same 524,288 entries in each block. Rotate the starting position and reverse alternate blocks. Block 0 warms up the GPU. The [raw CSV](discovery.csv) gives table (0 for Kepler pairs, 3 for TESS triples), block, mask, first index, length, seconds, million entries/s and BLAKE3 digest. All masks matched the digest of every corresponding slice.

| Mask | TESS construction rate vs control |
| --- | ---: |
| 1 | +4.47% |
| 2 | −0.08% |
| 4 | +3.54% |
| 8 | +0.85% |
| 5 | +7.16% |
| 7 | +8.22% |
| 15 | +9.28% |

Mask 15 led the 12 timed triple blocks on geometric mean rate. Its exploratory paired interval was +8.33% to +10.24%. Kepler pair results were noisy (+3.87%, −1.39% to +9.42%), so the candidate retains the existing pair builder. Discovery timings exclude startup and Sky.

## Whole-worker confirmation

The control was release `8ed9fb6e9bfab9a00f7c308ba9f6ac8f3650cf1a`. SHA-256 prefixes were `0ae7c2d4` for the control and `87b355f0` for the candidate. The [replay](replay.py) uses a fresh seed and two synthetic transitions from the [TESS training trajectory](../2026-12-15-tess-refresh/README.md). Both arms use triples, four active synthetic Sky threads and difficulty 2²⁶ on loopback. Each visit starts cold, completes two full nonce ranges, replaces the TESS weights and continues until 14 seconds. The timer includes construction, verification, rolls and shutdown. Each transition has 12 distinct matched header sequences and alternating order. The gate requires the lower end of a two-sided 95% Student interval on the paired log rates to exceed +0.25% on each transition (11 degrees of freedom).

| Change | Combined MH/s before → after | Gain (95% CI) | Wins | Initial table, s | Second table, s | Sky batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [16 → 17](gate-17.jsonl) | 95.774 → 98.689 | +3.043% (+1.398% to +4.715%) | 11/12 | 3.929 → 3.695 | 0.818 → 0.793 | 837 → 851 |
| [33 → 34](gate-34.jsonl) | 83.495 → 85.947 | +2.936% (+1.445% to +4.449%) | 10/12 | 3.887 → 3.738 | 2.289 → 2.150 | 884 → 880 |

Both holdouts passed. The rates are geometric means of completed combined tickets per wall second. Table times run from each cache announcement to full publication. The first transition reused 55,950,280 entries exactly and refreshed 15,493,105. The second reused 24,953,460 and refreshed 21,667,475. The second-table time changed by −3.09% (−6.64% to +0.60%) and −6.10% (−8.01% to −4.14%) respectively. Only the latter interval excludes zero.

All 24 pairs are included. Grouping adjacent opposite-order pairs into six blocks per transition gives throughput lower bounds of +1.91% and +0.99%. Each build logged 168 pair audits, no mismatches, fallbacks, submission pressure, write errors or queued submissions at shutdown. These short offline visits deliberately include two table builds. A long-lived model spends less time in construction. The test establishes no steady-state gain on prepared tables or live pool credit.

## Verification

The release library and combined suites passed 31 regular tests and 15 serialized device tests. The new device test checked the inverse mapping at all 179,481,600 addresses up to 1,024 ranks and compared the narrow fold to the 32-bit reference for 679,800 combinations of gradients and salts. Both slots passed exhaustive comparisons on Trained C, RPC 23,729 and HF 15,899. The pair example checked 65,536 ordinary nonces and 2,051 ending at the maximum nonce. On step 10, both builds returned the [same ordered hits](turnover.json) on two complete headers after the change (408 and 341). The final rebuild matched the timed candidate byte for byte.

## Reproduction

Use separate snapshots of the control and candidate and separate Cargo target directories. For discovery, apply `discovery.patch` to a clean control snapshot with `git apply`. Use the pinned local dataset and an exclusive M1 Max. Set `DATASET`, `CONTROL` and `CANDIDATE` to absolute paths. Build the two release workers with `cargo build --manifest-path node/Cargo.toml --locked --offline --release -p neb-gpuminer --features metal --bin neb-miner-metal`.

From the discovery snapshot run the following with `OUT` set to a new directory.

```sh
NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples \
  cargo run --manifest-path node/Cargo.toml --locked --offline --release \
  -p neb-gpuminer --features metal --example combined_pairs -- \
  "$DATASET" pow/bench/results/2026-12-13-combined-pairs/recent \
  0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 12 9 > "$OUT/discovery.csv"
```

From the candidate repository root, generate `step-N.bin` in `$MODELS` using the [training probe](../2026-12-15-tess-refresh/README.md#reproduce). Run the following with Python 3.11 or newer. Only the first two commands use archived data exclusively.

```sh
set -eu
R=pow/bench/results/2026-12-15-tess-fold
python3 -B "$R/discovery.py"
python3 -B "$R/score.py" "$R"/gate-*.jsonl
python3 -B "$R/turnover.py" "$CONTROL" "$CANDIDATE" "$MODELS"
for step in 17 34; do
  python3 -B "$R/replay.py" "$OUT/gate-$step.jsonl" "$MODELS" \
    "$CONTROL" "$CANDIDATE" "$DATASET" "$step" 12 14
  python3 -B "$R/score.py" --models "$MODELS" "$OUT/gate-$step.jsonl"
done
```
