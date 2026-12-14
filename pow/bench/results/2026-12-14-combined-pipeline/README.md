# Pipelined combined Metal scans on M1 Max

A completed pair table lets the worker queue one scan ahead while the CPU checks and reports the previous scan's hits. The Metal queue serializes access to the 80 MiB survivor buffer and indirect dispatch size. The second set of outputs costs 8 MiB for hit nonces and 12 bytes for counters. Each submission retains its range and output index. A cancellation or error drains outstanding commands before any model or buffer can be reused.

The worker reserves at most 16 dispatches up to the next audit. It still checks the CPU reference for every hit and publishes each completed dispatch in nonce order. An overflowing pass and its speculative successor contribute no results. The worker replays the unpublished suffix with bounded splits. A failed verification disables selective mining and sends only the unpublished suffix to the exhaustive path.

## Matched worker replay

The control was the [combined verification build](../2026-12-13-combined-verification/README.md) based on `34f9e3a`. SHA-256 prefixes were `7318880` for control and `6c7b933` for candidate. Both used triple mode, four synthetic Sky threads and public headers at difficulty 2²⁰. Each visit paid for startup, lookup construction, verification, header rolls and shutdown. Rates are geometric means of complete tickets per wall second. Each interval uses the 24 paired log-rate differences and a two-sided Student t critical value with 23 degrees of freedom.

| Fixture | Visit | Control MH/s | Candidate MH/s | Gain (95% CI) | Wins | Queued at forced close, control / candidate |
|---|---:|---:|---:|---:|---:|---:|
| [Trained C](gate-trained-C.jsonl) | 6 s | 14.441 | 14.889 | +3.10% (+1.70% to +4.52%) | 19/24 | 5 / 6 |
| [RPC 23,729](gate-rpc-23729.jsonl) | 6 s | 35.755 | 37.081 | +3.71% (+2.47% to +4.97%) | 23/24 | 8 / 7 |
| [Block 36,529](gate-recent.jsonl) | 20 s | 99.799 | 105.454 | +5.67% (+4.53% to +6.82%) | 23/24 | 36 / 38 |

All lower bounds exceeded +0.5%. Grouping adjacent opposite-order pairs into 12 blocks gave lower bounds of +1.66%, +2.31% and +4.37%. The first two fixtures exceed the TESS triple limit. Both arms finished building triples in every completed visit on the third fixture. Control and candidate completed 4,121 and 4,127 synthetic Sky batches respectively.

Two candidate visits on the third fixture stopped at the harness's submission-queue sample assertion, at zero-based blocks 14 and 17. The final checks for mismatches, fallback, backpressure and write errors passed before that assertion. The first interruption followed a 98.782 MH/s control visit. The second preceded its paired control. Both pairs were restarted at the same header and order after verifying packet and binary hashes. All completed pairs are included. These timings cannot establish live pool credit or stale rates.

## Correctness and discovery

The two releases produced [the same ordered hits](headers.json) on two complete warm headers at difficulty 2²⁰, with 372 and 412 shares respectively. The digests are SHA-256 over little-endian 32-bit nonces from jobs 4 and 5 on discovery seed 169. Device tests cover alternating outputs, cancellation, forced overflow and a partial last dispatch ending at the maximum nonce. CPU checks covered 65,536 and 2,051 nonces. Both slots passed exhaustive comparisons on HF 15,899, Trained C and RPC 23,729.

- [Stage timings](phase.csv) use public block 36,529. Columns are block, mask, screens, diagnostic counter, seconds and million screens/s. Exclude warmup block zero. Mask 0 is the full scanner. Masks 1 through 6 stop after key generation, sample selection, rank lookup, reservation, survivor storage and TESS eligibility respectively. Different endpoints change compiler optimization. These are approximate costs.
- [Rotation and storage](rotate.csv) varied 16-bit swaps, byte permutations, aligned survivor records and SIMD-group reservations. The last column is MH/s. None justified replacing the original shader.
- [Two submissions](pilot.jsonl) compared the control (0) with two full dispatches (1) and two half dispatches (2). [Rolling submissions](roll.jsonl) compared a prototype (3) with control on fresh inputs. Block 168 used difficulty 2³¹. All discovery visits were separate from qualification.

## Sparse-share throughput

The [warm comparison](warm.jsonl) ran at difficulty 2³¹ with Sky disabled. Two workers held their own prepared tables. Only one received work at a time. After three warmup headers per worker, each timed visit ran from sending a header through the request for its replacement after 2³² screens. The arms alternated first position and returned identical ordered results for every header, including four total hits per arm. Both workers closed with empty submission queues, zero mismatches and zero fallbacks.

The candidate won 24 of 24 pairs. The geometric mean rose from 1.647 to 1.692 billion screens/s, **+2.76% (95% CI +2.26% to +3.27%)**. Each pair covers the same header, nonce range and eligibility rules, so the rate ratio also applies to completed tickets. Absolute screen rates include nonces filtered out by the lookup path.

### Three-minute diagnostic with four Sky threads

The [candidate](sustained.jsonl) ran first, then the [control](sustained-control.jsonl) on the same public header sequence at difficulty 2³¹. Each returned 15 shares with an empty submission queue at close. Warm rates use differences between the first and last periodic samples after the triple table was ready.

| Worker | Full MH/s | Warm MH/s | Tables ready | Header rolls | Synthetic Sky batches |
|---|---:|---:|---:|---:|---:|
| Control | 127.82 | 130.92 | 4.60 s | 58 | 955 |
| Candidate | 136.91 | 140.42 | 4.66 s | 62 | 1,002 |

The full-visit difference was +7.11%. This single comparison cannot establish a confidence interval. The candidate's five-second samples declined from about 145 to 135 MH/s during the run. The candidate missed 175 MH/s. With 9.23% of screens yielding tickets, the target would require about 1.90 billion screens/s before accounting for setup.

## Reproduction

Set `CONTROL` and `CANDIDATE` to the two release executables and `DATASET` to the pinned mainnet data. Use an exclusive M1 Max and Python 3.11 or later. Build each executable in a separate Cargo target with `cargo build --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal --bin neb-miner-metal`. The comparison is incremental to the combined verification changes. For the control, use the source after those changes and before the pipeline changes.

```sh
bench=pow/bench/results/2026-12-13-kepler-batches
results=pow/bench/results/2026-12-14-combined-pipeline
python3 -B "$bench/replay.py" score "$results"/gate-*.jsonl
out=$(mktemp -d)
for f in trained-C rpc-23729 recent; do
  python3 -B "$bench/replay.py" "$out/gate-$f.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$f"
done
python3 -B "$bench/replay.py" score "$out"/gate-*.jsonl
python3 -B "$results/warm.py" "$CONTROL" "$CANDIDATE" "$DATASET" "$out/warm.jsonl"
python3 -B pow/bench/results/2026-12-13-combined-verification/long.py "$CANDIDATE" "$DATASET" "$out/sustained.jsonl"
```
