# Kepler rank checks and Metal pair construction on M1 Max

[Suprminer v1.9.94](https://github.com/ocminer/suprminer/releases/tag/v1.9.94) compares the same recorded NEB blocks across releases, grouped by model weight. Its [release commit](https://github.com/ocminer/suprminer/commit/7242e1ed42bc37286889c42e38fc6654d8e5f305) changes only the README. It publishes no CUDA implementation or measured watts for these runs. This experiment applies the comparison method to independent Metal changes. The three public fixtures here differ from Suprminer's blocks.

## Candidate

The [candidate](candidate.patch) uses the dedicated triple-mode scanner. It keeps a 16-bit maximum rank and widens every tagged rank before addition. Three live draws exhaust Kepler's pair coverage. When TESS triples fit, Kepler checks after 4, 8, 10, 12, 14 and 16 draws. Otherwise it checks after 6, 10, 14 and 16. Each check rejects only if the running sum reaches three tags. Two ranks below 16,384 cannot carry into the 32,768 tag bit. The final check, precomputed table bounds, repeated draws, nonce order and CPU verification stay intact.

For both TESS density ranges the builder reads four aligned weights, widens them before adding and reads the cached error mask. It loads the hidden inputs only if the rows have an active output in common. Storage stays unchanged.

## Discovery

Each variant ran on the same inputs as its control in each block, with rotated and reversed order. The [scorer](discovery.py) checks that block zero and all ten timed blocks are complete. It reports geometric mean rate changes and exploratory paired intervals on blocks 1 through 10. These measurements exclude model setup and Sky.

- [Screening](screen.patch) used 67,108,864 nonces per visit. Each block matched completed counts and ordered hits. Mask 0 is production. Other masks read two ranks at a time. Bit 1 keeps the running maximum in a short, bit 2 swaps the second and fourth sample groups. The upper bits select rejection points. In addition to the final check at 16, masks with upper bits 0 check at 4/8/12, 4 at 6/10/14, 8 at 4/8/10/12/14 and 12 at 4/6/10/14. Mask 5 gained 0.77% on [Trained C](screen-trained-C.csv) and 0.73% on [RPC 23,729](screen-rpc-23729.csv). Mask 9 gained 2.60% on [Recent](screen-recent.csv).
- [Table construction](fold.patch) compared full BLAKE3 digests of each output slice. The columns are table, block, mask, start, length, seconds, million entries/s and digest. Table 0 is Kepler pairs, 1 TESS pairs and 3 TESS triples. Mask 1 narrows the hidden XOR and restores the gradient's original high bits. Bit 2 splits accumulators, 4 widens loads, 8 reads precomputed masks and 16 skips input loads when no outputs overlap. An earlier constant sign correction failed the first slice comparison and was discarded. All corrected variants matched. Mask 28 raised Kepler/TESS pair construction rates by 12.13%/4.81% on [Trained C](fold-trained-C.csv) and 15.75%/4.80% on [RPC 23,729](fold-rpc-23729.csv). [Recent](fold-recent.csv) already uses wide loads and cached masks. Mask 16 changed Kepler pairs by −0.08% and TESS triples by +0.16%.

## Verification

The release library, combined worker and Metal combined suites passed 29 regular and 13 device tests. Both slots passed exhaustive comparisons on Trained C, RPC 23,729 and HF 15,899. The CPU checks covered 65,536 ordinary nonces and 2,051 ending at the maximum nonce. [Two warm headers](headers.json) returned the same 404 and 387 hits in the same order. Both workers drained their submission queues. The control is revision `001195b206c7df0ead92a855c7d979cee4ed1562`. The control and candidate SHA-256 prefixes are `31421627` and `639208f5`.

## Qualification

The [replay](replay.py) uses 24 independent header sequences per fixture, alternating order, difficulty 2²⁰, triple mode and four synthetic Sky threads. Each arm starts a fresh worker. Rate includes setup, table construction, verification, header rolls and shutdown. The lower endpoint of the two-sided 95% Student interval on paired log rates must exceed +0.5% on each fixture. Test Trained C and RPC 23,729 for six seconds per visit and Recent for 20 seconds per visit. Stop at the first failure. Keep every completed pair.

The GPU energy window extends from before worker launch to after shutdown. Each arm's aggregate MH/W is total completed tickets in millions divided by total GPU joules. The device-wide IOReport counter includes other GPU users and excludes CPU, DRAM and power supply losses. A sustained rate of 250 MH/s at 5 MH/W permits 50 GPU W.

All three lower bounds exceeded +0.5%. Each rate is the geometric mean of completed combined tickets per wall second. Each GPU efficiency change uses the same paired method on tickets per joule. The counts in the last two columns give control then candidate.

| Fixture | Control MH/s | Candidate MH/s | Throughput change (95% CI) | GPU efficiency change (95% CI) | Sky batches | Queued at close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Trained C](gate-trained-C.jsonl) | 16.293 | 16.469 | +1.079% (+0.772% to +1.386%) | +0.679% (+0.616% to +0.743%) | 790 / 792 | 5 / 1 |
| [RPC 23,729](gate-rpc-23729.jsonl) | 44.333 | 44.895 | +1.270% (+0.927% to +1.614%) | +0.653% (+0.617% to +0.690%) | 792 / 792 | 7 / 11 |
| [Recent](gate-recent.jsonl) | 122.542 | 126.279 | +3.050% (+2.618% to +3.483%) | +2.243% (+1.897% to +2.590%) | 2,636 / 2,640 | 41 / 44 |

Time to the final table fell by 4.29% on Trained C, 6.87% on RPC and 0.57% on Recent. Between the first and last periodic samples after construction on Recent, screening rose from 1.5734 to 1.6224 GN/s. Warm throughput rose from 145.23 to 149.74 MH/s (+3.11%, 95% CI +2.64% to +3.58%). Both builds converted about 9.23% of screens to tickets. The dense visits were too short to give two warm samples.

The candidate triggered the loopback submission queue check twice at zero-based Recent block 11 and once at 23. All three were first visits in their pair. The harness repeated those incomplete pairs with the same hashes, jobs and order. No completed pair was discarded. Neither arm reported backpressure, write errors, mismatches or fallbacks. Queued submissions at shutdown do not measure pool rejection rates.

## One-minute sparse-share diagnostic

The [candidate and control](sustained.jsonl) ran in that order on Recent at difficulty 2³¹. Each started cold with four synthetic Sky threads. Both produced four verified hits and closed with empty submission queues.

| Build | Full MH/s | Warm MH/s | Warm GN/s | GPU W | GPU MH/W | Sky batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate | 138.98 | 146.39 | 1.586 | 30.67 | 4.53 | 323 |
| Control | 132.03 | 139.24 | 1.509 | 28.93 | 4.56 | 325 |

The candidate completed more tickets but drew more power. Its efficiency was slightly lower in this single comparison. Neither build reached 250 MH/s or 5 MH/W. At 9.23% eligibility, 250 MH/s requires about 2.71 GN/s before allowing for setup. These two visits do not establish long-run live efficiency.

## Reproduction

Use separate snapshots of the control revision for each patch. Apply one with `git apply` in the snapshot root. Build each worker with `cargo build --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal --bin neb-miner-metal` using separate target directories. Set `CONTROL`, `CANDIDATE` and `DATASET` to the release binaries and pinned dataset. Run from the repository root with Python 3.11 or newer, an exclusive M1 Max and access to the macOS GPU energy counter. Scoring saved measurements needs no GPU. It returns 1 on a partial or failed gate.

```sh
r=pow/bench/results/2026-12-15-supr94
python3 -B "$r/discovery.py"
python3 -B "$r/replay.py" score "$r"/gate-*.jsonl
python3 -B "$r/check_headers.py" "$CONTROL" "$CANDIDATE"
out=$(mktemp -d)
for f in trained-C rpc-23729 recent; do
  python3 -B "$r/replay.py" "$out/gate-$f.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$f" || break
  python3 -B "$r/replay.py" score-one "$out/gate-$f.jsonl" || break
done
python3 -B "$r/replay.py" score "$out"/gate-*.jsonl
python3 -B "$r/sustained.py" "$out/sustained.jsonl" "$DATASET" "$CANDIDATE" "$CONTROL"
```

For discovery, use the [public fixture setup](../2026-12-15-invminer/README.md#reproduction) and set `NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples` in the environment. Build the `combined_pairs` example from each discovery patch. Pass the dataset and fixture directory followed by these arguments.

| Patch | Fixture | Masks | Timed blocks | Repetitions or table flags |
| --- | --- | --- | ---: | ---: |
| screen | All | 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 | 10 | 4 |
| fold | Recent | 0,1,2,3,16,17,18,19 | 10 | 9 |
| fold | Trained C and RPC 23,729 | 0,1,2,3,4,5,8,9,12,13,16,17,20,21,24,25,28,29 | 10 | 3 |
