# INVminer retry on M1 Max

**Keep the production kernel.** Direct alignment reduced construction time on both fixtures and passed the whole-worker gate on Recent. Trained C missed the gate, so qualification stopped before RPC 23,729. No production binary changed.

## Matched results

| Fixture | Control MH/s | Candidate MH/s | Paired change (95% CI) | Wins | Sky batches | Queued at close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Recent](gate-recent.jsonl) | 130.463 | 132.301 | +1.409% (+0.953% to +1.867%) | 22/24 | 2,670 / 2,670 | 25 / 33 |
| [Trained C](gate-trained-C.jsonl) | 15.423 | 15.470 | +0.306% (−0.825% to +1.449%) | 14/24 | 790 / 792 | 2 / 3 |

The last two columns list control then candidate. For Recent, both arms completed all three tables and recorded 96 audit messages each. At zero-based pair 22 the control reported one pending submission during sampling, with no backpressure or write errors. The incomplete pair restarted with the same headers, binaries and order. All 24 complete pairs are included. Pending writes at loopback shutdown do not measure live pool rejects.

**The measurable gain was in construction.** Recent reached table readiness in 3.528 s versus 3.723 s, a 5.24% reduction (95% CI 5.02% to 5.47%). Warm throughput was 158.007 versus 157.652 MH/s, a change of +0.225% (95% CI −0.397% to +0.852%). Both arms converted 9.23% of screened nonces to completed tickets. The 20-second result depends on how frequently models change. It cannot establish a sustained live speedup.

Trained C built only the pair tables. Readiness improved from 0.600 to 0.558 s, a 7.01% reduction (95% CI 4.83% to 9.15%). Each arm recorded 48 audit messages. No pair restarted. A six-second visit provides too few periodic samples for a warm comparison.

## Why retry

The [first test](../README.md) combined two changes and stopped when Trained C missed the gate. That fixture never built TESS triples. This retry isolates the changes and tests the triple-enabled fixture first. The [INVminer release notes](https://github.com/getrigeos/INVminer-Release/releases/tag/v2.3.0.5) motivated these Metal and CPU experiments.

## Discovery

Both sweeps ran the control and three variants on the same public jobs with four synthetic Sky threads. A second block reversed each fixture's run order. Rates below are geometric means of two visits per arm relative to that sweep's control. Each visit lasted six seconds for Trained C and RPC 23,729 and twelve seconds for Recent. These small samples inform selection only.

| Arm | Change | Trained C | RPC 23,729 | Recent |
| --- | --- | ---: | ---: | ---: |
| 1 | Direct aligned rows | −1.38% | −0.06% | +4.89% |
| 2 | Reordered Kepler draws | −1.16% | −2.14% | +1.36% |
| 3 | Previous combined candidate | −2.79% | −0.47% | +4.36% |
| 4 | Start screening during CPU probes | −7.83% | +0.25% | +1.34% |
| 8 | Remember CPU-confirmed zero errors | −4.88% | +0.06% | +2.58% |
| 12 | Probe overlap and zero cache | −4.57% | −0.01% | +0.15% |

[First sweep](pilot.jsonl) used discovery sequences 170 and 171. Arm 1 changes the shared KEP1 stride from 3,636 to 3,648 bytes. At 16,384 rows the extra 12 bytes cost 192 KiB per row buffer. The first candidate allocated a second full buffer and copied live rows. Arm 1 instead writes a 32-bit nonzero mask into the padding of each live row, reads four aligned signed shorts at a time, widens before adding and restores digest lanes after reduction. Both the exhaustive and cached shaders use the new stride. Arm 2 changes only the order of Kepler rank reads. Arm 3 uses the original extra copy and draw reordering, so this sweep cannot estimate their interaction with direct alignment.

[Second sweep](split.jsonl) used sequences 172 and 173. Arm 4 starts one productive command while the CPU chooses and verifies the probe nonce. It waits for both boundary probes before publication. Arm 8 remembers only exact zero output errors returned by the CPU reference. The cache is local to a verifier thread, with strong references to both the model and dataset. Either identity changing invalidates the flags. Repeated live draws still contribute separately. [CPU verification](verify_zeros.rs) matched all 1,728 digests in a separate test with repeated keys, changed weights and switched datasets. The [timings](zeros.csv) record slot, dataset, cumulative comparisons, seconds for one reference pass and seconds for two cached passes. The cache and probe changes did not advance to qualification.

## Confirmation protocol

Only direct alignment advanced. The [confirmation patch](candidate.patch) uses the fixed-size chunk iterator requested by Clippy and differs from [arm 1](direct.patch) only in iterator spelling and formatting. The [ordered worker checks](headers.json) pin the production and candidate SHA-256 hashes. Both matched all 747 ordered nonces across two complete warm headers on discovery sequence 197. Release tests passed (28 regular, 12 device). Both slots passed exhaustive comparisons on Trained C, RPC 23,729 and HF 15,899. The CPU comparisons covered 65,536 ordinary nonces and 2,051 ending at the maximum nonce.

Each holdout uses 24 matched pairs with alternating order, independent headers, difficulty 2²⁰, triple mode and four synthetic Sky threads. Completed two-slot tickets per wall second include setup, rolls and verification. The gate requires the lower endpoint of the two-sided 95% paired log-ratio interval to exceed +0.5% on every fixture. The order is Recent (20 s), Trained C (6 s), RPC 23,729 (6 s). Stop on the first failure. All completed pairs count. Secondary measurements record the time to the last table-ready message and the rate between the first and last periodic samples after that message. They cannot substitute for the whole-worker gate.

## Replay

Use the [parent build instructions](../README.md#reproduction), baseline `b03b8a7` and separate copies for each patch. For arm 2 apply only the `pow/gpu/combined_pairs.metal` hunk from the [parent candidate](../candidate.patch). Arm 3 uses that entire patch. For arms 4 and 8 use [overlap.patch](overlap.patch) and [zero.patch](zero.patch) respectively. Apply both for arm 12. To repeat the CPU comparison, add `verify_zeros.rs` as a `neb-gpuminer` example in the arm 8 tree. Pass the dataset path and fixture directories in the order Recent, Trained C, RPC 23,729.

The archived scorer exits 1 because Trained C missed the gate. To verify the ordered hits, use the parent checker with discovery sequence 197 in place of 198. From the repository root, use Python 3.11 or newer and an exclusive M1 Max. Set the executable variables to their respective release binaries.

```sh
r=pow/bench/results/2026-12-15-invminer/retry
python3 -B "$r/pilots.py" score "$r/pilot.jsonl" "$r/split.jsonl"
python3 -B "$r/replay.py" score "$r"/gate-*.jsonl
python3 -B "$r/diagnostics.py" "$r"/gate-*.jsonl
out=$(mktemp -d)
python3 -B "$r/pilots.py" builder "$out/pilot.jsonl" "$DATASET" "$CONTROL" "$ARM1" "$ARM2" "$ARM3"
python3 -B "$r/pilots.py" split "$out/split.jsonl" "$DATASET" "$CONTROL" "$ARM4" "$ARM8" "$ARM12"
for f in recent trained-C rpc-23729; do
  python3 -B "$r/replay.py" "$out/gate-$f.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$f" || break
  python3 -B "$r/replay.py" score "$out/gate-$f.jsonl" || break
done
```
