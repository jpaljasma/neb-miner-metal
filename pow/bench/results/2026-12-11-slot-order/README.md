# Slot launch order in post-fork combined mining: Kepler-first vs TESS-first

Paired measurement of whether launching the TESS digest kernel before the Kepler digest kernel
inside one combined batch changes completed-ticket throughput, and whether the result justifies
swapping the production launch order. Plan: `docs/plans/2026-12-10-1901-perf-multivariate-slot-order-plan.md`.

**Status: awaiting owner-launched clean runs.** The harness stage, fixture tree, parity gates and
in-session plumbing smoke are done (evidence below); every citable number must come from the
clean-run protocol, which only the owner can launch (the owner machine hosts the agent's own
model on the same GPU).

## Environment stamp

- rustc 1.100.1 (20ddd0171 2026-11-25), macOS 26.6.2, Darwin 25.6.0 arm64 (Apple M1 Max)
- Harness: `node/crates/neb-gpuminer/examples/metal_combined_finish.rs`, `wall-order` stage,
  branch `bench/slot-order-matrix` at harness commit `d25e1e76ee6a8667ca21c1af95c150afd2efee18`
- Dataset: NEB v1.1.0 release asset, SHA-256 `57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174`,
  BLAKE3 pin `790b57fb...f19e72` compiled into the example; cached copy verified 2026-12-11
- Agent idle during all runs: _PENDING — owner confirms per run below_

## Method

- One `wall-order` process per block builds a single `gpu_only(16_384)` combiner (the live
  strict-GPU arm) and measures both slot launch orders at both batch sizes: full scans of
  16,384 nonces (`order`) and partial scans of 2,051 nonces (`order-partial`, 2x the full
  repeats). Each window is scanned once per order; the two halves of the repeat range reverse
  the within-pair order (ABBA/BAAB), and every timed pair must return identical ordered hit
  sets (asserted live in the harness, plus cross-process fingerprint checks).
- Matrix: 8 blocks x 3 fixtures (A, hf-15899, rpc-23163), `ab`/`ba` alternating per block with
  the published block+offset fixture rotation, seeds `1211100 + 100*i + block`, repeats
  {68, 72, 74} per fixture for full scans. Raw rows: `wall-order-{fixture}-{block}.csv` in
  this directory after the clean run.
- Scoring (`score.py`, adapting the published `2026-12-04-combined-finish` scorer): per-block
  log ratios of kepler-first total wall time over tess-first total wall time (positive =
  tess-first faster), two-sided 95% Student-t intervals, equal fixture weighting (pooled n=24),
  rare/dense windows kept as mutually exclusive target groups, sign consistency across blocks
  reported. `--self-test` reproduces zero gain from synthetic equal-time inputs.
- Limitation (do not extrapolate silently): the harness caps full batches at 16,384 nonces;
  live combined batches are `min(scanner capacity, 65,536)`. Live per-batch gaps are ~unmeasurable
  from committed logs (slot-2 duty cycle ~100%), so harness rows are the only order evidence.

## Contamination caveat

Throughput readings taken while the agent's model runs on this GPU are invalid: an in-session
smoke (seed 991, repeats 8, fixture A) showed same-code noise of +1.89% median and +21.3%
max per window, and identical code paths disagreed in sign across processes (partial scans
-1.79% in `ab` vs +4.81% in `ba`). The smoke proved plumbing only (0 cross-process fingerprint
mismatches, exact row counts, invalid-token rejection) and is excluded from all conclusions.

## Verified before the clean run

- `cargo build --locked --release --features metal --example metal_combined_finish` green (KTD5:
  the feature flag is required; a plain `cargo check` does not compile the Metal sources).
- `parity ab` exit 0 on all three fixtures (seeds 1211001/1211002/1211003): dataset BLAKE3 pin,
  per-slot weight pins, CPU-vs-GPU digest spot checks, and hit lists at nonce-space edges.
- `wall-order ab`/`ba` plumbing smoke as above (contaminated, plumbing only).

## Reproduce (owner, Bash, agent idle)

Run in Bash (the array syntax below is bash, not zsh). From the worktree root:

```bash
cd /Users/jpaljasma/Developer/neb-miner-metal/.worktrees/bench/slot-order-matrix
out=pow/bench/results/2026-12-11-slot-order
scratch=build/slot-order-scratch

# dataset + fixtures: build/slot-order-scratch/ already holds the verified dataset copy and the
# three fixture trees (2026-12-11). To rebuild elsewhere, follow the "Reproduce" recipe in
# ../2026-12-04-combined-finish/README.md (dataset SHA-256 57e22a4b...c2174 + fixture expansion).

# build (reuse the warm shared target cache; drop CARGO_TARGET_DIR for a hermetic build)
CARGO_TARGET_DIR=/Users/jpaljasma/Developer/neb-miner-metal/node/target \
  cargo build --locked --release --manifest-path node/Cargo.toml \
  -p neb-gpuminer --features metal --example metal_combined_finish
replay=/Users/jpaljasma/Developer/neb-miner-metal/node/target/release/examples/metal_combined_finish

# parity gate: all three fixtures must exit 0 before any timing is cited
for entry in "A 1211001" "hf-15899 1211002" "rpc-23163 1211003"; do
  set -- $entry
  "$replay" "$scratch/neb-datasets.bin" "$scratch/$1" parity ab "$2" 3 > /dev/null || exit 1
done

# clean paired matrix: 8 blocks x 3 fixtures, one fresh process per block
fixtures=(A hf-15899 rpc-23163)
full_scans=(68 72 74)
seed_base=1211100
for ((block=0; block<8; block++)); do
  order=ab
  if ((block % 2)); then order=ba; fi
  for offset in 0 1 2; do
    i=$(((block+offset)%3))
    fixture=${fixtures[i]}
    repeats=${full_scans[i]}
    "$replay" "$scratch/neb-datasets.bin" "$scratch/$fixture" wall-order "$order" \
      "$((seed_base+100*i+block))" "$repeats" > "$out/wall-order-$fixture-$block.csv"
  done
done

# score
python3 "$out/score.py" "$out" --self-test && python3 "$out/score.py" "$out"
```

Expected wall time for the matrix: a few minutes on an idle machine.

## Results

_Pending the owner clean run. Table structure (fill from `score.py` output; every row cites the
block CSVs above):_

| Stage | Fixture | Kepler tickets/s | TESS tickets/s | Tess-first gain [95% CI] | Median | Signs |
|---|---|---:|---:|---|---:|---|
| Full 16,384 | A / hf-15899 / rpc-23163 / pooled | | | | | |
| Partial 2,051 | A / hf-15899 / rpc-23163 / pooled | | | | | |
| Full, rare / dense | pooled | | | | | |

## Decision gate

Swap the production launch order (reverse the `CombinedScan.scanners` vec construction) only if
**all** hold:

1. paired median gain >= +0.5% for the dominant operating point,
2. the pooled 95% CI excludes zero,
3. signs are consistent across all fixtures (every per-fixture median gain shares one sign).

Otherwise keep Kepler-first and record the null result.

**Verdict: PENDING** (swap / keep Kepler-first, with the scored numbers above).
