# Skip unchanged weights when refreshing TESS triples

The control is `ee1e413ccac1294a2a1aaccdd9a1f98cc99ec150` on M1 Max. Its release SHA-256 starts with `87b355f0`. The adaptive release starts with `5658f432`. All jobs are synthetic. The GPU ran exclusively during each comparison.

## Whole-worker results

The adaptive builder uses the mask path when at least 20,000,000 entries need a hidden-layer refresh, excluding the exact prefix. It keeps the original refresh kernel below that count. The cutoff is a scheduling heuristic. The two holdouts used the smallest and largest qualifying refresh counts in the public training sequence and fresh header seeds.

| Transition | Refreshed triples | Completed MH/s, control → adaptive | Gain, two-sided 95% CI | Wins | Time to updated table |
| --- | ---: | ---: | ---: | ---: | ---: |
| [24 → 25](gate-25.jsonl) | 20,259,130 | 105.119 → 106.806 | +1.605% (+0.540% to +2.682%) | 11/12 | 1.690 → 1.515 s |
| [42 → 43](gate-43.jsonl) | 36,539,964 | 93.014 → 96.949 | +4.230% (+4.053% to +4.406%) | 12/12 | 1.924 → 1.573 s |

Each transition uses all 12 matched pairs in alternating order. Each 14-second loopback visit starts timing at the first job and includes setup, two table builds, header rolls, four active synthetic Sky threads and shutdown. Rates are geometric means of completed combined tickets per wall second. The lower end of the two-sided 95% Student interval on paired log rates must exceed +0.25% on each transition. These short visits deliberately emphasize construction. Long-lived models spend much less time refreshing. No steady-state or pool improvement is implied.

Grouping adjacent opposite-order pairs into six blocks gave lower bounds of +0.308% and +4.116%. Both arms logged 168 audits. The control completed 1,780 synthetic Sky batches and the candidate completed 1,868. No visit logged a mismatch, fallback, submission error or queued share at shutdown.

The [earlier candidate](sparse.patch) (`8aae5be4`) used the same masks on every hidden refresh. It passed [33 → 34](gate-34.jsonl) at +4.365% (+2.697% to +6.061%) but missed [16 → 17](gate-17.jsonl) at +1.401% (+0.234% to +2.583%). That trial motivated the cutoff between 15.49 and 21.67 million refreshed entries. Its measurements do not enter the adaptive intervals.

## Correctness

Both candidates passed 32 ordinary and 15 serialized Metal tests. CPU checks covered both slots on Trained C, RPC 23,729 and HF 15,899, a 65,536-nonce range and 2,051 nonces ending at the maximum. The mask test flips each byte in a packed row independently. The [adaptive turnover check](turnover.json) compared the full ordered hit lists on two complete headers after step 10, which refreshed 30,623,460 triples. The builds matched on all 374 hits from the first header and 401 from the second. The [earlier check](always-turnover.json) matched 761 hits on its own headers.

## Why this helps

The [previous refresh](../2026-12-15-tess-refresh/README.md) starts from a completed triple digest if the three rows retain identical hidden factors. It recomputes the old and new outer layers, subtracts the old contribution and adds the new one. The [row comparison](changes.txt) found that five or fewer of 165 eight-weight groups changed on the median refreshed row in most transitions.

The candidate stores eight bit masks and two flags in 36 unused bytes of each old row snapshot. No allocation grows. Each SIMD group ORs the masks for the three ranks. If all three terms of a weight are unchanged, its contribution cancels exactly. Otherwise sum the three signed terms separately for each model, clip and salt each full sum, then subtract using wrapping arithmetic. Repeated draws still contribute multiple times. The first 40 convolution weights and the final layer have separate flags. Exact remaps, full construction and steady-state screening are unchanged.

## Discovery

Each CSV includes warmup block zero and 12 timed blocks with rotated and reversed order. The two scanner trials compare completed counts and ordered hits for every matched range. Columns are block, mask, nonces, tickets, seconds and MH/s. The builder checks the digest of each slice. Its columns are table, block, mask, offset, length, seconds, million entries/s and BLAKE3. These exploratory tests exclude startup and Sky work.

- [Rank lookup](grid.patch) varied parallel rank sums (1), delaying the first Kepler check until draw ten (2), 32 threads per group (4) and signed TESS minima with four independent sums (8). Late rejection cost 10.75% on Recent and 10.46% on Trained C across matched combinations.
- [Rejection schedules](tune.patch) compared the existing kernel with 33 alternatives. Bit k checks after draw k+1. Mask 26916 gained 2.04% on Recent (95% CI +0.243% to +3.870%) and lost 1.74% on Trained C. On [24 fresh paired headers](warm.csv), that schedule gained only 0.201% (+0.013% to +0.388%). The production schedule stayed unchanged.
- [Builder](narrow.patch) varied signed 16-bit sums in convolution layers 2–4 (1), eight-weight loads for pairs (2), independent hidden accumulators (4) and signed short final products without clipping (8). Pooling routes at most one error per window, bounding three-row sums in layers 2–4 by 3 × 50 × 64. All slice hashes matched. Wider pair loads helped the isolated Kepler builder, but no triple factor cleared the gate. None of these variants entered the worker candidate.

## Reproduction

Use separate snapshots and Cargo target directories for control, candidate and discovery. Follow the [training probe](../2026-12-15-tess-refresh/README.md#reproduce) to create public step weights in `$MODELS`. Set `DATASET` to the pinned dataset at `build/neb-datasets.bin`. Use Python 3.11 or newer and an exclusive M1 Max. Run from the repository root. The first commands score the archived results without running the GPU.

```sh
R=pow/bench/results/2026-12-15-sparse-refresh
python3 -B "$R/discovery.py"
python3 -B "$R/warm_score.py" "$R/warm.csv"
python3 -B "$R/score.py" "$R/gate-25.jsonl" "$R/gate-43.jsonl"
# The earlier trial exits 1 because it missed the threshold.
python3 -B "$R/score.py" "$R/gate-17.jsonl" "$R/gate-34.jsonl"
```

Build both workers with `cargo build --manifest-path node/Cargo.toml --locked --offline --release -p neb-gpuminer --features metal --bin neb-miner-metal`. Set `CONTROL` and `CANDIDATE` to their paths and `OUT` to a fresh directory.

```sh
set -eu
python3 -B "$R/turnover.py" "$CONTROL" "$CANDIDATE" "$MODELS"
for step in 25 43; do
  python3 -B "$R/replay.py" "$OUT/gate-$step.jsonl" "$MODELS" \
    "$CONTROL" "$CANDIDATE" "$DATASET" "$step" 12 14
  python3 -B "$R/score.py" --models "$MODELS" "$OUT/gate-$step.jsonl"
done
```

To reproduce the rejected candidate, apply `sparse.patch` to the control and use steps 34 and 17. For the warm schedule check, apply `tune.patch` to a fresh control, change the header seed from `[53,block]` to `[54,block]` and use `let j=i;` before the block reversal to alternate the two masks. Run the example with the Recent fixture and arguments `0,26916 24 16`.

For the row comparison, copy `profile_delta.rs` to the control's `node/crates/neb-gpuminer/examples/` in a scratch snapshot and run it with the model directory as its argument. Each line in `changes.txt` gives the step, exact rows, additional rows with unchanged hidden factors, counts of changed layers 1–4, final layer and any convolution, then the median and 90th percentile of changed groups across those additional rows. The probe omits steps with at most eight additional rows or at most 450 total matches.

To repeat discovery, use a clean control snapshot per patch. Set `R` to this directory's absolute path and `TRAINED` to a directory with the two Trained C weights and hashes from [worker-fixtures.csv](../2026-12-04-combined-inputs/worker-fixtures.csv) named `slot-0.bin`, `slot-1.bin`, `slot-0.hash`, and `slot-1.hash`. Set `SERIES` to `grid`, `tune` or `narrow`.

```sh
set -eu
git apply "$R/$SERIES.patch"
export NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples
probe() {
  cargo run --manifest-path node/Cargo.toml --locked --offline --release \
    -p neb-gpuminer --features metal --example combined_pairs -- "$DATASET" "$@"
}
recent=pow/bench/results/2026-12-13-combined-pairs/recent
arms=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
case "$SERIES" in
  grid) probe "$recent" "$arms" 12 6
        probe "$TRAINED" "$arms" 12 6 ;;
  tune) arms=$(head -34 "$R/tune-recent.csv" | cut -d, -f2 | paste -sd, -)
        probe "$recent" "$arms" 12 5
        probe "$TRAINED" "$arms" 12 5 ;;
  narrow) probe "$recent" "$arms" 12 9 ;;
esac
```
