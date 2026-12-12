---
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-plan
execution: code
date: 2026-12-10
title: "perf: Multivariate slot-order (Kepler-first vs TESS-first) measurement for post-fork combined mining"
---

# perf: Multivariate slot-order measurement for post-fork combined mining (K->T vs T->K)

**Handoff document.** Written on 2026-12-10 to survive disruption; intended to be executed cold by another
model or human with no session context. Repo: `jpaljasma/neb-miner-metal` (branch `main` @ merged PR #38).
Do not push/PR against upstream `SilasEigen/neb`; all writes go to origin `jpaljasma/neb-miner-metal`,
feature branch -> PR -> squash merge (owner rule).

## Goal Capsule

- **Objective:** A statistically defensible multivariate verdict (batch size x slot launch order x seed) on
  whether launching the TESS digest kernel before the Kepler digest kernel in a live combined batch changes
  completed-ticket throughput enough to justify changing production launch order - delivered as a scored
  report plus a clean-machine baseline, with the README's stale combined-rate line refreshed from clean data.
- **Means:** Paired A/B in the published replay harness `metal_combined_finish` using the new `wall-order`
  stage (KTD1, KTD2); attribution from committed live session logs; no production-path change unless the
  gate in R6 passes (KTD3).
- **Authority:** Owner rules in this doc > repo docs (`README.md`, `docs/metal-turnover.md`,
  `pow/bench/results/*/README.md`) > this plan's inference tags.
- **Stop conditions:** Fixture pins fail; harness parity asserts fail; owner machine unavailable for the
  clean run (park, do not fake numbers); gate decision recorded ends measurement work.
- **Execution profile:** One PR for harness + report + README update. Executor: `ce-work` or a fresh agent.

## Product Contract

### Summary

Post-fork NEB (height 30,420+) mines combined jobs: per nonce, both model digests (slot 0 Kepler, slot 1
TESS) are hashed with the header key into one ticket. The live Metal worker launches slot digests in
`self.scanners` vec order = Kepler-first. The owner asked for a multivariate profile of this ordering
(plus sync overhead) and, from evidence, an optimization direction. Attribution work (this session) showed
sync/turnover are already ~eliminated and that sustained-load decay dominates; this plan converts that
finding into a measurable, reproducible verdict and one documentation fix.

### Problem Frame

The old hypothesis ("per-job turnover drives the low end") is now falsified by committed logs, and per-batch
sync overhead was removed by PR #35 (single wait per combined batch). The remaining candidate effects at the
live operating point are (a) GPU launch-order interactions inside the one-wait batch and (b) sustained-load
GPU decay (thermal, or contention from this owner machine's locally-hosted agent model). Throughput numbers
measured while the agent is reasoning on this M1 Max are contaminated, so every throughput claim needs the
clean-run protocol (KTD2).

### Requirements

- **R1:** The replay harness measures both launch orders under one identical process per block, interleaved
  (ABBA/BAAB across blocks), reusing the existing parity asserts so every timed pair must return identical
  ordered hit sets. *(harness change, no production change)*
- **R2:** The matrix covers batch sizes {2,051 partial; 16,384 full} x orders {kepler-first, tess-first} x
  >= 8 paired blocks x >= 3 fixtures, with seeds fixed in the report so runs are re-computable.
- **R3:** Scoring matches the published method: per-block log-ratios, two-sided 95% Student-t intervals,
  equal fixture weighting, sign consistency across blocks reported (extends/parallels
  `pow/bench/results/2026-12-04-combined-finish/score.py`).
- **R4:** All throughput runs are "clean": launched by the owner (agent idle), never from inside an agent
  session; the report states this caveat next to every number. A quick in-session smoke run is allowed only
  to prove plumbing, and must be labeled *contaminated / directional*.
- **R5:** Live attribution numbers (already computed from committed logs, appendix) are carried into the
  report unchanged: model-turnover ~0.9% of wall, no systematic per-job dip, combined duty cycle ~100%.
- **R6 (decision gate):** Swap production launch order (one-line: reverse the `CombinedScan.scanners` vec in
  `node/crates/neb-gpuminer/src/lib.rs` `CombinedScan::scan` callers) **only if** the paired median gain is
  >= +0.5% **and** the 95% CI excludes zero **and** signs are consistent across all fixtures; otherwise keep
  Kepler-first and record the null result.
- **R7:** Refresh the stale README combined-rate line ("live mining stays near 1.18 million tickets per
  second" region) with the plateau/mean from a fresh clean 30+ minute live run (owner-launched
  `./start-neb.command`), citing the session log path.

## Planning Contract

### Key Technical Decisions

- **KTD1 - Measure in the example harness, not the live miner.** The order knob is the `CombinedScan`
  scanners-vec construction; `node/crates/neb-gpuminer/examples/metal_combined_finish.rs` already builds it
  directly and already asserts reverse-order equality (`input_parity`, ~line 259: `vec![(1, tess), (0, kepler)]`).
  Launch order cannot change ticket semantics because digest buffers are slot-identified and the finisher
  hashes by position. Governs R1, R6.
- **KTD2 - Clean-run protocol.** The owner machine hosts the agent's own model on the same GPU: in-session
  GPU throughput readings drift seconds after agent activity starts, and two paired runs of identical code
  disagreed in sign. Therefore R4's owner-launched protocol is mandatory for any citable number. Governs R3, R4, R7.
- **KTD3 - Null result is a valid deliverable.** Prior paired evidence says per-batch sync removal was
  ~+0.2% at 16,384-nonce batches (vs ~+5% at 2,051). GPU busy time is order-invariant (same kernels, same
  buffers, one wait); expect a null. The gate R6 is what makes the null trustworthy. Governs R6.
- **KTD4 - Harness caps at 16,384 nonces (`MAX`); live batches are min(scanner capacity, 65,536).** Do not
  silently extrapolate harness percentages to the live point; state it as a limitation, backed by the live
  duty-cycle evidence (appendix) that per-batch gaps are ~unmeasurable live. Governs R2, R6.
- **KTD5 - Feature gating gotcha.** `metal_combined.rs`/`metal_screen.rs` compile only with
  `--features metal` (binary/examples `required-features`). A plain `cargo check -p neb-gpuminer` does NOT
  compile them and is worthless as verification. Every verification command here includes the feature.

### Assumptions

- [INFERENCE] The thermal-vs-contention split of the sustained decay is not settled by logs alone; the clean
  30+ min run in U5 distinguishes them (monotone decay on an idle machine => thermal/power; steady => the
  earlier decay was agent contention).
- Live job cadence on Suprnova was ~29.5 s median in the cited sessions; if cadence shifts materially the
  attribution appendix must be recomputed from fresh logs before citing it.

### Sequencing

U1 (finish harness CLI + build) -> U2 (fixture scratch + parity) -> U3 (in-session smoke, contaminated label)
-> U4 (owner clean-run matrix + scoring) -> U5 (owner clean live 30+ min, attribution recheck, report +
README). U4/U5 need the owner; if unavailable, complete U1-U3 and park with exact commands to run.

## Implementation Units

### U1. Finish the `wall-order` stage in the replay example

- **Goal:** Make the already-added `scan_order` + `wall_order` functions callable from the CLI so a run
  emits CSV rows `order|order-partial,{kepler-first|tess-first},window,start,batch,repeats,wall_ns,hits,fingerprint`.
- **Requirements:** R1, R2.
- **Dependencies:** none (code already partially present, uncommitted, on `main` working tree).
- **Files:** `node/crates/neb-gpuminer/examples/metal_combined_finish.rs`.
- **Approach:**
  1. Read current file; `scan_order`/`wall_order` exist just above `raw_digests` (~line 160-219). Wire
     `run()`: before the existing control/arm construction, branch on `stage == "wall-order"`:
     build ONE combiner via `make_combiner(true)` (gpu_only, matching the live strict-GPU arm), map CLI
     `order` arg `ab` -> kepler_first=true, `ba` -> false, else error; print the existing CSV header line;
     call `wall_order(..., seed, MAX, repeats, kepler_first)` then `wall_order(..., seed, PARTIAL,
     2 * repeats, kepler_first)`; return.
  2. Update the usage string to include `wall-order`.
  3. Do NOT touch production sources in this unit.
- **Test scenarios:**
  - `metal_combined_finish DATASET FIXTURE wall-order ab SEED REPEATS` prints header + >= 2*repeats rows
    per batch size, all parity asserts pass (identical hit fingerprints across orders).
  - Invalid order token -> "invalid replay order" error, nonzero exit.
  - `ba` run produces rows whose per-window fingerprint equals the `ab` run's fingerprint at equal seed.
- **Verification:** `cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer
  --features metal --example metal_combined_finish` succeeds; clippy-clean if CI runs it.

### U2. Rebuild the fixture scratch tree from committed fixtures

- **Goal:** Recreate the dataset + per-fixture `slot-{0,1}.{bin,hash}` scratch layout the harness expects,
  verified against all pins, without any network fetch if the dataset is already cached.
- **Requirements:** R2.
- **Dependencies:** U1.
- **Files:** none changed (scratch under `$(mktemp -d)`); inputs:
  `pow/bench/results/2026-12-04-combined-finish/fixtures.csv`,
  `pow/bench/results/2026-11-28-m1-max/fixtures/*.weights`, `.../fixtures/hf-15899/`, `.../fixtures/rpc-23163/`,
  dataset release `https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin`
  (SHA-256 `57e22a4b...c2174`, BLAKE3 pin compiled into the example as `DATASET_PIN`).
- **Approach:** copy the proven recipe from `pow/bench/results/2026-12-04-combined-finish/README.md`
  ("Reproduce"): curl dataset (or reuse `build/neb-datasets.bin` after `shasum -a 256 -c`), then the
  python fixture-expansion snippet from that README. Verify all three fixtures `A`, `hf-15899`, `rpc-23163`.
- **Test scenarios:** every fixture file sha256 matches `fixtures.csv`; dataset sha256 + in-example BLAKE3
  pin load without error.
- **Verification:** three `parity ab` runs exit 0 (parity stage doubles as correctness gate before any timing).

### U3. In-session plumbing smoke (labeled contaminated)

- **Goal:** Prove the plumbing end-to-end and quantify noise magnitude; produce NO citable claims.
- **Requirements:** R4 (as the negative space: this unit must be labeled and excluded from conclusions).
- **Dependencies:** U2.
- **Files:** scratch CSVs only (e.g. `build/verify/wall-order-smoke-*.csv`).
- **Approach:** one block each of `wall-order ab` and `wall-order ba`, seed 991, repeats 8, fixture A;
  then compute the paired log-ratio spread. If same-code noise is >= 3% per block (documented behavior while
  the agent is active), stop and proceed to U4 with owner only - do not chase effects under noise.
- **Test scenarios:** rows parse; per-block medians agree between ab/ba within noise; fingerprints match.
- **Verification:** owner decision point: schedule U4. Park cleanly if owner unavailable.

### U4. Owner-launched clean paired matrix + scoring

- **Goal:** The R2 matrix with R3 statistics, on a quiet machine with the agent fully idle.
- **Requirements:** R2, R3, R4.
- **Dependencies:** U1, U2 (commands in Verification Contract below are the complete recipe).
- **Files:** new results dir `pow/bench/results/2026-12-11-slot-order/` in a feature branch
  (`bench/slot-order-matrix`): `block-*.csv` raw rows, `score.py` (adapt the published scorer: group by
  fixture/block/stage, log-ratio of tess-first vs kepler-first block totals, 95% Student-t), `README.md`
  with environment stamp (`rustc --version`, `uname -srm`, commit sha, "agent idle during all runs").
- **Approach:** 8 blocks x 3 fixtures alternating ab/ba per block (block+offset rotation exactly like the
  published script), seeds `1211100+100*i+block`, repeats {68, 72, 74} per fixture for full scans, 2*repeats
  for partial rows (harness does both sizes per call). Merge all rows; run scorer; write README table:
  per-fixture and pooled gain [CI] for full and partial, sign consistency, and the R6 verdict.
- **Test scenarios:** scorer reproduces zero gain +/-CI from synthetic equal-time inputs; every block pair's
  fingerprints identical across orders (parity is asserted live in the harness too).
- **Verification:** scored README shows pooled intervals; R6 gate answer recorded explicitly
  (swap / keep Kepler-first).

### U5. Clean live baseline, attribution recheck, README refresh, PR

- **Goal:** Refresh the stale README combined-rate line from a clean >= 30 min live session; re-confirm the
  appendix attribution on fresh logs; land U1+U4+U5 artifacts as one PR.
- **Requirements:** R5, R7.
- **Dependencies:** U4 (same quiet window; run live baseline after the matrix, not interleaved with agent work).
- **Files:** `README.md` (stale-rate sentence + measurement-date update), report dir from U4,
  (optional) `docs/metal-combined-ticket.md` cross-link line.
- **Approach:**
  1. Owner launches `./start-neb.command --pool-strategy LowestStratumLatency` for >= 30 min, agent idle.
  2. Analyze `build/pool-*/events.jsonl` with the appendix script: plateau, session mean, bucket decay
     profile (thermal-vs-contention call per KTD-assumption), turnover attribution, duty cycle from
     slot-2 `work_ns`.
  3. Update README: cite plateau + mean + session-log path + date; state cadence and duty cycle.
  4. Open PR to origin `main`; after CI green + owner OK, squash-merge, delete branch.
- **Test scenarios:** README numbers traceable to a committed `events.jsonl` summary; no claim present in
  README that lacks a clean-run or published-prior source.
- **Verification:** PR CI green; owner approves; merged; branch deleted.

## Verification Contract

- Build gate (every unit that compiles):
  `cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer --features metal --example metal_combined_finish`
  (feature flag is NOT optional - see KTD5).
- Correctness gates (must pass before any timing is cited):
  `"$replay" "$dataset" "$scratch/A" parity ab 1211001 3` (and same for `hf-15899`, `rpc-23163`).
- Timing protocol (owner, agent idle): the exact recipe of
  `pow/bench/results/2026-12-04-combined-finish/README.md` "Reproduce", substituting stage `wall-order`
  and seeds 1211xxx; each block one fresh process; alternating `ab`/`ba`; scratch CSVs collected per block.
- Statistical gate: pooled + per-fixture two-sided 95% Student-t on per-block log-ratios; decision per R6.
- Live baseline: `./start-neb.command --pool-strategy LowestStratumLatency` (>= 30 min, agent idle);
  analyze the produced `build/pool-*/events.jsonl` (appendix script).
- Python test suite (repo hygiene, unaffected by this work): `pytest tools/` stays green.
- PR gate: GitHub Actions `checks` + `docker` + `docker-cuda` green on the final commit.

## Definition of Done

- U1-U4 landed or parked-with-commands; R6 verdict recorded with numbers or an explicit parked state.
- README stale-rate line replaced by a clean-run number with citation; no contaminated number cited anywhere.
- Report dir committed with environment stamp, raw block CSVs, scorer, and repro commands.
- All abandoned-attempt code removed: notably delete stray dir `tools/bench/` (empty leftover); no fabricated
  timestamp APIs remain (already reverted to HEAD; `git status` must show only intended changes).
- PR merged per owner workflow (branch -> origin PR -> squash), never against upstream.

## Scope Boundaries

**In scope:** the order measurement above; README rate-line refresh; harness CLI completion; cleanup of the
empty `tools/bench/` leftover.

**Explicitly not built (considered, rejected):**
- Per-kernel GPU timestamps (`MTLCounterSampleBuffer` / "timestamp query sets"): earlier session fabricated
  `MTLTimestampQuerySet`-style APIs that do not exist in metal-rs 0.33; real per-kernel sampling needs
  heavy ObjC runtime work for a cost the live duty-cycle evidence (~100%) says is ~unmeasurable. Revisit
  only if a clean-run decay analysis shows a large intra-batch gap.
- Production default change before the R6 gate passes.
- Energy/efficiency tuning (threadgroup sizing, reduced memory traffic) - promote to its own plan ONLY if
  the clean live run shows monotone thermal decay.
- Sky-threads throughput tax (~1.4%, sessions with/without): business tradeoff, not a code fix here.
- Extending GPU prepared-keys below share difficulty 65,536 (live pool difficulty stayed >= ~25M in cited
  sessions; no observed need).

## Risks & Dependencies

- **Contamination (highest):** the agent's own model runs on the same GPU; never cite in-session timing.
  Mitigation: R4 protocol; if the owner cannot run clean, park (do not ship numbers).
- **Fixture pins:** dataset BLAKE3 pin is compiled into the example; any dataset refresh requires a code
  change and is out of scope. The v1.1.0 release asset must remain downloadable (verified present).
- **Harness/live batch-size mismatch (KTD4):** harness MAX 16,384 vs live 65,536. Mitigation: report both
  harness rows and the live duty-cycle evidence; never extrapolate silently.
- **Thermal reality:** if clean runs still decay, the ceiling is power/thermal, not order; pivot to the
  efficiency plan rather than forcing an order conclusion.

## Appendix A: Live attribution evidence (committed logs, computed 2026-12-10)

Sessions (from `build/pool-*/events.jsonl`; these dirs are local scratch - recompute on fresh logs before
re-citing, and attach the fresh file to the PR or store its summary numbers in the report):

| Session | sky threads | span | mean tickets/s | plateau (p90/max) | 5-bucket profile (k/s) |
|---|---|---|---|---|---|
| `pool-EGaG9h9m` (16 min) | 8 | 957 s | 1,353,006 | 1,485k / 1,493k | 1416 -> 1469 -> 1484 -> 1348 -> 1075 |
| `pool-YPFTIlBf` (~8 min) | 0 | 491 s | 1,366,376 | 1,484k / 1,492k | 1480 -> 1469 -> 1432 -> 1146 -> 1355 |

- Jobs 43 / 19, all `clean=False`, `rolled=False`; job cadence median ~29.5 s (min 2.2 s).
- Weight swaps appear only as `model` events: 13 (EGaG9h9m) / 6 (YPFTIlBf).
- Throughput loss within 10 s after model events: ~9.0 s of 957 s (~0.9%); deficit vs 10-30 s later: ~1.6%.
- No systematic per-job dip after controlling for decay (raw post-job anchor was decay-confounded).
- Combined slot-2 duty cycle: `work_ns` 961.2 s over ~957-964 s span => ~100%; evaluated == screened ==
  1,304,985,600 tickets.
- Late-session decay in the 16-min run coincides with heavy agent activity on the same GPU => contention is
  the leading explanation; the clean-run bucket profile decides (KTD-assumption).

Parse script (python3): classify events by `event` key; interval rates from cumulative `attempts` in
`sample` events; bucket means over equal time buckets; post-event windows; slot-2 duty = sum(`work_ns`)/span.

## Appendix B: Code locations (repo-relative)

- Slot launch order (production knob): `node/crates/neb-gpuminer/src/lib.rs` ~280-289 -
  `CombinedScan::scan` iterates `self.scanners` (`Vec<(usize, scanner)>`) then `combiner.run(...)`.
  R6 swap = reverse the vec construction at the caller(s).
- Correctness precedent for reverse order: `node/crates/neb-gpuminer/examples/metal_combined_finish.rs`
  `input_parity` (~259) builds `CombinedScan { scanners: vec![(1, tess), (0, kepler)] }` and asserts
  identical hits; also the swapped-model case near ~330.
- New (uncommitted, U1 completes it): `scan_order` + `wall_order` ~160-219 in the same example; CLI branch
  in `run()` not yet wired.
- Live worker single-wait batch: `node/crates/neb-gpuminer/src/metal_combined.rs` (`MetalInputs.deferred`,
  `check_deferred`, one `wait_until_completed` at the finisher) - landed via PR #35.
- GPU busy-time measurement already present under `metal-bench`: `GPUStartTime/GPUEndTime` via `msg_send!`
  in `metal_scanner.rs` ~755 and `metal_screen.rs` ~795.
- Launch script: `start-neb.command` (runs `tools/test_metal_stratum.py`; logs to `build/pool-<id>/events.jsonl`).
- Scorer template: `pow/bench/results/2026-12-04-combined-finish/score.py` + its README "Reproduce" block.
- Spec: `spec/combined-ticket.md`, `docs/metal-combined-ticket.md`, `docs/metal-turnover.md`.

## Appendix C: Prior measured context (paired, published or previously measured on this machine)

- GPU prepared-keys (diff >= 65,536): worker +10.53%/+14.77% on two holdouts; warm full batch 16,384
  623,765 -> 780,098 tickets/s (+25.10% [23.71, 26.50]) - `pow/bench/results/2026-12-04-combined-*/`.
- Per-batch sync removal (3 waits -> 1): ~+5% at 2,051-nonce batches; ~+0.2% at 16,384-nonce batches
  (below the +0.5% gate at the live point). [INFERENCE: previously measured, before artifact; treat as context]
- Paired-noise floor while the agent is active: ~+/-3% per block at repeats 68-74; identical-code A/B can
  disagree in sign. This is why KTD2 exists.

## Sources

- `README.md` (combined section, stale-rate sentence near "Live combined mining" heading),
  `pow/bench/results/2026-12-04-combined-finish/README.md` (method + reproduce recipe),
  live logs `build/pool-EGaG9h9m/events.jsonl`, `build/pool-YPFTIlBf/events.jsonl`,
  merged PRs #35 (single wait per combined batch), #31 (prepared keys), #38 (post-fork cleanup).
- Session lessons recorded in project memory (contamination, upstream-write rule, feature-gate gotcha).
