# Slot launch order in post-fork combined mining: Kepler-first vs TESS-first

Paired measurement of whether launching the TESS digest kernel before the Kepler digest kernel
inside one combined batch changes completed-ticket throughput, and whether the result justifies
swapping the production launch order. Plan: `docs/plans/2026-12-10-1901-perf-multivariate-slot-order-plan.md`.

**Status: complete.** Clean owner-launched runs landed 2026-12-11 (24-block matrix + 51.8-min
live session, agent idle throughout). Verdict: **keep Kepler-first — null result** (see the
decision gate). Every citable number below comes from the owner-launched protocol; in-session
readings are excluded (the owner machine hosts the agent's own model on the same GPU).

## Environment stamp

- rustc 1.100.1 (20ddd0171 2026-11-25), macOS 26.6.2, Darwin 25.6.0 arm64 (Apple M1 Max)
- Harness: `node/crates/neb-gpuminer/examples/metal_combined_finish.rs`, `wall-order` stage,
  branch `bench/slot-order-matrix` at harness commit `d25e1e76ee6a8667ca21c1af95c150afd2efee18`
- Dataset: NEB v1.1.0 release asset, SHA-256 `57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174`,
  BLAKE3 pin `790b57fb...f19e72` compiled into the example; cached copy verified 2026-12-11
- Agent idle during all runs: yes — the owner launched `run-matrix.sh` and the live session on
  2026-12-11 with this agent session idle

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

## Reproduce (owner-launched, agent idle)

One script runs the whole protocol — release build, three-fixture parity gate, the
24-run paired matrix into this directory, and scoring. It has a bash shebang, so it
works no matter which shell you paste it from (the first inline recipe was not
zsh-safe and died on the parity gate). Run it from the repo root of any checkout —
the script derives the repo root from its own location:

```bash
bash pow/bench/results/2026-12-11-slot-order/run-matrix.sh
```

Prerequisites already in place on this machine (2026-12-11): `build/slot-order-scratch/`
holds the verified dataset copy (SHA-256 57e22a4b...c2174) and the three fixture trees;
to rebuild elsewhere, follow the "Reproduce" recipe in ../2026-12-04-combined-finish/README.md.
The script reuses the main checkout's warm cargo cache from the worktree (override with
`CARGO_TARGET_DIR`). Dry runs: `SLOT_ORDER_OUT=/tmp/x SLOT_ORDER_SCRATCH=/tmp/y
bash .../run-matrix.sh` writes the CSVs elsewhere instead of this directory.

Expected wall time for the matrix: a few minutes on an idle machine.

## Results

Clean owner-launched matrix, 2026-12-11 (`run-matrix.sh`; the 24 `wall-order-{fixture}-{block}.csv`
files are committed beside this README). Gain is tess-first relative to the kepler-first
production order; positive favors a swap. All 24 processes exited 0, every timed pair passed the
harness's live hit-parity assertion, and the scorer self-test passed on the same run.

| Stage | Fixture | Kepler tickets/s | TESS tickets/s | Tess-first gain [95% CI] | Median | Signs |
|---|---|---:|---:|---|---:|---|
| Full 16,384 | A | 704,351 | 704,907 | +0.08% [−0.74%, +0.90%] | +0.10% | 5/8 |
| Full 16,384 | hf-15899 | 768,640 | 768,502 | −0.02% [−0.38%, +0.35%] | +0.05% | 5/8 |
| Full 16,384 | rpc-23163 | 797,604 | 796,068 | −0.19% [−0.52%, +0.15%] | −0.03% | 3/8 |
| Full 16,384 | pooled | 756,204 | 755,884 | −0.04% [−0.31%, +0.23%] | +0.04% | 13/24 |
| Partial 2,051 | A | 470,984 | 466,210 | −1.01% [−2.59%, +0.58%] | −0.73% | 3/8 |
| Partial 2,051 | hf-15899 | 497,353 | 496,426 | −0.19% [−2.23%, +1.89%] | −0.02% | 4/8 |
| Partial 2,051 | rpc-23163 | 511,089 | 508,521 | −0.49% [−2.23%, +1.28%] | −0.58% | 4/8 |
| Partial 2,051 | pooled | 493,163 | 490,361 | −0.56% [−1.45%, +0.33%] | −0.69% | 11/24 |
| Full, rare | pooled | 755,912 | 755,994 | +0.01% [−0.31%, +0.33%] | +0.00% | 12/24 |
| Full, dense | pooled | 756,780 | 755,666 | −0.14% [−0.40%, +0.12%] | +0.03% | 14/24 |

The pooled full-scan interval (±0.27% half-width) is roughly an order of magnitude tighter than
the in-session contamination noise (+1.9% median, +21% max per window) — the clean-run protocol
itself is confirmed by the data quality, and the effect it measured is nil.

## Decision gate

Swap the production launch order (reverse the `CombinedScan.scanners` vec construction) only if
**all** hold:

1. paired median gain >= +0.5% for the dominant operating point,
2. the pooled 95% CI excludes zero,
3. signs are consistent across all fixtures (every per-fixture median gain shares one sign).

Otherwise keep Kepler-first and record the null result.

**Verdict: keep Kepler-first — null result.** At the dominant full-batch operating point all
three conditions fail: pooled median +0.04% (gate: >= +0.5%), pooled 95% CI [−0.31%, +0.23%]
contains zero, and per-fixture medians disagree in sign (+0.10%, +0.05%, −0.03%). The partial
batch is likewise null (pooled −0.56% [−1.45%, +0.33%]; directionally marginal against
tess-first, not significant, and not a basis for either swap). This matches the prior
expectation that the same kernels, buffers and single wait make GPU busy time order-invariant.
No production change ships.

## Clean live baseline (2026-12-11)

`build/pool-VHDPcNS7/events.jsonl` — owner-launched `./start-neb.command --pool-strategy
LowestStratumLatency`, agent idle, 3,110 s (51.8 min), sky threads 0. Session mean **1,472,043
completed tickets/s** (summary `attempts_per_s`; 1,472,620 over the sampled span), plateau p90
**1,490k/s**, max 1,498k/s. Five-bucket profile 1,484 → 1,485 → 1,475 → 1,462 → 1,457 k/s:
within 1.8% end to end, versus the −27% late-session decay of the earlier 16-minute logged
session — that decay was agent contention, not thermal (this clean run shows no monotone decay
of consequence). 125 jobs, median cadence 29.8 s; 25 model swaps cost 0.1% of span in the 0–10 s
windows and 0.2% in the 10–30 s windows, tightening the plan appendix's ~0.9% turnover figure
(carried unchanged for the earlier sessions). Combined slot-2 duty **99.9%** (3,107.1 s
`work_ns`); evaluated == screened == 4,575,494,144 attempts; 119 of 120 shares accepted, the one
rejection a stale `code 21` at job difficulty 13,411,302. Reproduce the analysis with
`python3 live_session.py <events.jsonl>`.
