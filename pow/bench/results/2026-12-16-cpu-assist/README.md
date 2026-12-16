# Six CPU helpers for combined Metal scans

On M1 Max the [six-helper release](chosen/candidate.patch) won 24 of 24 matched visits with Sky off. Both holdouts cleared the required +0.25% lower bound on the two-sided 95% Student interval for paired log throughput ratios.

| Public TESS transition | Control MH/s | Six helpers MH/s | Gain and 95% interval |
|---|---:|---:|---:|
| [24 → 25](chosen/gate-25.jsonl) | 105.510 | 107.869 | +2.236% [+1.482, +2.996] |
| [42 → 43](chosen/gate-43.jsonl) | 97.623 | 99.659 | +2.086% [+1.768, +2.405] |

Each comparison uses 12 pairs, fresh job sequences and alternating order on an exclusive GPU. The control release SHA-256 starts with `5658f432`, the candidate with `d88bccff`. Geometric mean rates cover completed tickets per wall second from the first job through shutdown, including startup, table construction, header rolls and one model change in each 14-second visit. Adjacent opposite-order pairs grouped into six blocks gave lower bounds of +1.314% and +1.663%. Both workers logged 168 audits each, with no mismatches, fallback or submission errors. One candidate submission remained queued at forced shutdown on the first holdout. The second refresh itself took 1.15% longer on average. The gain comes from scanning settled ranges.

These short replays emphasize setup. They do not predict live peak MH/s or qualify six helpers with Sky enabled.

## Four-helper pilot

The [earlier candidate](candidate.patch) copied rank metadata into new vectors and left scheduling at system defaults. The two runs below used identical jobs on transition 33 → 34. Each compared the two binaries in alternating order. Sky-on and Sky-off sessions ran at different times, so the difference between sessions cannot isolate a causal effect of Sky.

| Sky search | Control MH/s | Four helpers MH/s | Gain and 95% interval |
|---|---:|---:|---:|
| [Four threads](gate-34.jsonl) | 96.437 | 96.586 | +0.155% [−1.857, +2.209] |
| [Off](nosky/gate-34.jsonl) | 103.354 | 103.941 | +0.568% [−0.463, +1.611] |

Neither cleared the gate. The control and candidate completed 912 and 822 synthetic Sky batches respectively. One control submission was queued when the no-Sky replay stopped.

## Thread sweep with Sky off

All numbers here are offline measurements on an M1 Max, based on revision `73f9745e182325a7f2d48bd6d1fb4bbb691da26a`. The [Recent fixture](../2026-12-13-combined-pairs/recent) had about 9.23% eligibility. After table construction, a rotated, reversed sweep compared all eight arms over 16 timed headers and one warmup. Each visit covered 536,870,912 nonces in two reservations. Alternate ranges end at the maximum nonce. Every arm matched the control's ticket count and ordered hits. The CPU reference verified the hits. Selection used the highest geometric mean of completed tickets per wall second. The maximum is one short visit. These exploratory intervals do not qualify a release.

| CPU helpers | MH/s | Max MH/s | Relative to Metal alone, 95% CI |
|---:|---:|---:|---:|
| 0 | 162.649 | 167.306 | Control |
| 1 | 162.871 | 167.648 | +0.137% [−1.222, +1.515] |
| 2 | 162.636 | 168.710 | −0.007% [−1.964, +1.988] |
| 3 | 163.315 | 168.515 | +0.410% [−1.008, +1.847] |
| 4 | 165.533 | 170.125 | +1.774% [+0.333, +3.236] |
| 5 | 165.567 | 170.083 | +1.795% [+0.177, +3.438] |
| 6 | 166.016 | 171.180 | +2.071% [+1.011, +3.141] |
| 8 | 165.681 | 173.056 | +1.865% [+0.309, +3.444] |

The [sweep](sweep/discovery.patch) and [six-helper candidate](chosen/candidate.patch) keep the GPU's existing tagged ranks, sample IDs and digests in shared Metal memory. Each scan retains buffer handles for the lifetime of the scoped threads. There is no table copy. Six helpers screened 45.12 million nonces/s on average. Eight screened 56.38 million, yet whole-worker throughput was slightly lower. The trials do not establish a statistically significant difference between six and eight.

### Partial offload

The [partial experiment](partial/discovery.patch) left all Kepler screening on Metal. The CPU finished a prefix of survivors using TESS, the final ticket hash and the target comparison. Each 40-byte record contains a key, nonce and Kepler digest address. Two preallocated shared Metal buffers each held 98,304 records, adding 7.5 MiB. CPU readers waited for the corresponding completed command and joined before the GPU could reuse the buffer. The next GPU dispatch ran concurrently. CPU threads were scoped to a dispatch, so scheduling and joins are in the timings.

All [seven variants](partial/rates.csv) matched ordered hits and counts on 268,435,456 nonces per visit. Their geometric means trailed the GPU-only control by 0.529% to 4.791%. Six helpers each taking 8,192 survivors came closest at 161.476 vs 162.334 MH/s (−0.529%, 95% CI −2.028% to +0.994%). Six taking 16,384 each completed 9.08 million tickets/s on CPU but cost 4.791% overall. This version cannot justify a production change.

### Scheduling

The test host has eight performance and two efficiency cores. A local Mach thread affinity probe returned KERN_NOT_SUPPORTED. [Apple's scheduling guidance](https://developer.apple.com/news/?id=vk3m204o) describes how QoS influences core selection. A pthread test showed that newly created threads did not inherit the requested class. The six-helper candidate sets user-initiated QoS on the combined worker and each helper, and background QoS on each Sky search thread in the Metal launcher. This is a priority preference. The OS chooses physical cores. No Sky batches ran in its performance tests.

## How it works

On Apple silicon, the helpers can take 8,192-nonce tiles from the end of a reserved range. The GPU still scans forward. One atomic cursor freezes the split before the last GPU submission or an overflow replay. The host publishes the CPU suffix last in nonce order, verifies each hit with the existing reference and discards speculative work on cancellation. The suffix stays shorter than one GPU dispatch. The split requires at least eight complete dispatches, two finished pair tables and a fully published TESS triple table. Recovery and partial-table scans keep the GPU path.

The CPU uses NEON to finish the cached BLAKE3 header and generate slot-zero ChaCha8 draws for four nonces at a time. Each live draw adds 32,768 plus the row rank, including repeated draws. Three ranks under 6,000 cannot add an extra tag. Survivors use the reference TESS sampler and the same immutable Metal buffers as the GPU. Byte offsets use pointer-sized arithmetic because 1,024 TESS ranks can exceed 4 GiB. Neither the model nor the lookup tables change during a scoped scan.

## Correctness

The four-helper [candidate](candidate.patch) passed 33 regular tests and 15 serialized device tests. Each of Trained C, RPC 23,729 and HF 15,899 matched on both slots with `exhaustive-dense SLOT 4 6 2147483648`. The pair example matched 5,054 eligible nonces out of 65,536 and 187 out of 2,051 ending at the maximum nonce. After a synthetic model change, the CPU assist matched independent slot evaluation on 6,003 eligible nonces out of 65,539, including 764 reused, 142 refreshed and 93 rebuilt triples. Both workers returned the [same ordered hits](turnover.json) on two complete headers after a separate public model transition, 367 and 383 respectively.

The six-helper release passed 34 miner tests, 15 device tests and nine Sky tests. Each fixture passed both slots again. The [fresh turnover comparison](chosen/turnover.json) matched 366 and 346 hits, in order. No pool traffic entered these tests.

## Excluded discovery runs

The [thread probe](probe.csv) compared 0, 2, 4 and 5 threads over 16 rotated blocks after warmup. Its columns give block, threads, GPU screens, GPU tickets, elapsed seconds, total MH/s, CPU screens, CPU tickets and CPU hits. The probe used an all-zero header tail. The [first warm replay](warm-invalid.jsonl) ran 24 alternating header pairs. **Discard these as performance evidence.** An independent four-lane test found that the initial CPU implementation read message word zero instead of zero padding in round one's BLAKE3 diagonals. The bug was masked by the probe input. The fixed worker uses a zero-padded word, verifies keys and all sample indices for three header patterns, three nonce starts including wraparound and three dataset sizes, and uses fresh qualification jobs. Neither experimental worker connected to a pool.

## Reproduction

Start from the pinned revision. Use separate snapshots for the control, each [discovery patch](sweep/discovery.patch), the [partial probe](partial/discovery.patch) and the two release candidates. Each patch applies independently with `git apply`. Set a separate `CARGO_TARGET_DIR` for every snapshot. Use the [dataset and fixture instructions](../2026-12-15-invminer/README.md#reproduction) and [public training steps](../2026-12-15-tess-refresh/README.md#reproduce). Run from the repository root with Python 3.11 or newer. Set `DATASET`, `MODELS`, `CONTROL`, `FOUR`, `SIX` and `OUT` to absolute paths. Use an exclusive GPU and a fresh output directory. The archive contains only offline data.

Build each release with `cargo build --manifest-path node/Cargo.toml --locked --offline --release -p neb-gpuminer --features metal --bin neb-miner-metal`. For discovery, replace `--bin neb-miner-metal` with `--example combined_pairs`. In each of the two discovery snapshots, run only the corresponding command.

```sh
export NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples
fixture=pow/bench/results/2026-12-13-combined-pairs/recent
"$CARGO_TARGET_DIR/release/examples/combined_pairs" "$DATASET" "$fixture" 0,1,2,3,4,5,6,8 16 2
"$CARGO_TARGET_DIR/release/examples/combined_pairs" "$DATASET" "$fixture" 0,104,208,404,408,416,608,616 16 16
```

The discovery CSVs give block, arm, screened nonces, tickets, seconds, MH/s, CPU screens (CPU tickets for partial work) and hits. Partial arm 608 means six workers with up to 8 × 1,024 survivors each. Zero always means GPU alone. The release replay scripts set their own environment. The four-helper run with Sky uses the local synthetic server. Both no-Sky scripts omit the Sky flags and reject any Sky activity.

```sh
r=pow/bench/results/2026-12-16-cpu-assist
python3 -B "$r/sweep/score.py"
python3 -B "$r/partial/score.py"
python3 -B "$r/turnover.py" "$CONTROL" "$FOUR" "$MODELS"
python3 -B "$r/chosen/turnover.py" "$CONTROL" "$SIX" "$MODELS"
run_pairs() {
    python3 -B "$1/replay.py" "$OUT/$2.jsonl" "$MODELS" "$CONTROL" "$3" "$DATASET" "$4" 12 14 &&
    python3 -B "$1/score.py" --models "$MODELS" "$OUT/$2.jsonl"
}
run_pairs "$r" sky "$FOUR" 34
run_pairs "$r/nosky" no-sky "$FOUR" 34
run_pairs "$r/chosen" six-25 "$SIX" 25 && run_pairs "$r/chosen" six-43 "$SIX" 43
```

The scorers return 1 on a missed gate. To check archived data without mining, invoke each scorer with the adjacent JSONL file. Add `--models "$MODELS"` to verify all job hashes.
