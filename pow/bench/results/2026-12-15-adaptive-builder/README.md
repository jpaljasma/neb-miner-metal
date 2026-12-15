# Adaptive Metal lookup builders on M1 Max

**The adaptive build missed the overall performance gate.** On Recent, the triple table was ready 5.40% sooner (3.587 versus 3.791 seconds, 95% CI 4.80% to 5.99% sooner). The whole-worker improvement had a lower bound of +0.459%. The dense fixtures showed no clear difference. This experiment uses offline jobs and synthetic Sky traffic.

## Selection

With `--combined-triples`, the worker tries to allocate a TESS triple table for 1 through 1,024 live TESS rows, subject to the existing Metal buffer limit. The resulting allocation selects the pipeline for both slots. With a table, the builder widens four signed shorts at a time and reads a precomputed hidden error mask. Without a table, it widens two signed shorts and derives the masks in the SIMD group. The shader specializes at compile time. A change of pipeline forces a fresh CPU audit.

The [alignment retry](../2026-12-15-invminer/retry/README.md) found a construction benefit on the triple fixture. This version keeps one aligned buffer layout for both builders. Its stride increases from 3,636 to 3,648 bytes, costing an extra 192 KiB per 16,384-row buffer. The logical 3,634-byte rows remain unchanged. The mask starts at byte 3,636. Both shaders receive the stride from Rust. An unchanged Kepler table can keep its completed prefix when TESS changes. The CPU verifier and screening order are unchanged.

## Verification

The release library, combined worker and Metal combined suites passed 29 regular and 13 device tests. The switch test ran dense, sparse and dense TESS models with unchanged Kepler weights. The worker selected `short2`, `short4 + hidden masks`, then `short2` again. Each switch preserved the Kepler allocation, advanced its prefix and passed a new audit. A unit test verifies the high mask bit, signed errors, refresh, skipped rows and unchanged logical bytes.

Both slots passed `metal_factorial exhaustive-dense SLOT 4 6 2147483648` on Trained C, RPC 23,729 and HF 15,899. The CPU parity checks covered 65,536 ordinary nonces and 2,051 ending at the maximum nonce. On discovery sequence 196 both workers returned [identical ordered hits](headers.json) for two full warm headers (381 and 338). The SHA-256 values cover each stream of little-endian nonces.

## Measurements

The control is the production release at `b03b8a7`. The [header check](headers.json) and every pair pin both SHA-256 hashes. The candidate uses the adaptive builder in this tree. Each fixture uses 24 matched pairs of independent synthetic jobs at difficulty 2²⁰ with alternating order, four synthetic Sky threads and triple mode. Wall time includes setup, construction, CPU verification and rolls. Recent visits last 20 seconds per arm. Dense visits last six seconds. All three fixtures are measured to cover both branches even if one misses the performance gate. The lower endpoint of the two-sided 95% paired log-ratio interval must exceed +0.5% on every fixture to claim an overall gain.

| Fixture | Control MH/s | Adaptive MH/s | Change (95% CI) | Wins | Sky batches | Queued at close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Recent](gate-recent.jsonl) | 125.995 | 127.611 | +1.282% (+0.459% to +2.112%) | 19/24 | 2,660 / 2,657 | 51 / 31 |
| [Trained C](gate-trained-C.jsonl) | 13.649 | 13.650 | +0.011% (−0.679% to +0.706%) | 14/24 | 772 / 765 | 2 / 1 |
| [RPC 23,729](gate-rpc-23729.jsonl) | 39.598 | 39.825 | +0.574% (−0.451% to +1.610%) | 15/24 | 787 / 785 | 8 / 7 |

Rates are geometric means. The last two columns list control then adaptive. Both arms recorded 96 audit messages on Recent and 48 on each dense fixture. Warm throughput on Recent was 152.853 versus 152.573 MH/s (+0.183%, 95% CI −0.638% to +1.012%). Both converted 9.23% of screened nonces to tickets. The six-second dense visits did not provide two warm samples.

The submission queue check interrupted five incomplete Recent pairs. The candidate triggered it at zero-based indices 4, 14 and 16, and the control at 13 and 16. No backpressure or write error was reported. Unmatched completed visits were control 115.893, candidate 133.195, control 133.817 and control 131.316 MH/s respectively. The harness repeated each incomplete pair with identical jobs, binary hashes and order. All 72 completed pairs are included. Outstanding loopback submissions at shutdown do not measure pool rejects.

## Reproduction

Build the control and candidate in separate target directories with `cargo build --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal --bin neb-miner-metal`. Use Python 3.11 or newer, the pinned dataset and an exclusive M1 Max. Set `CONTROL`, `CANDIDATE` and `DATASET` to their paths. Run from the repository root. The scorer exits 1 when a required fixture misses the gate.

```sh
r=pow/bench/results/2026-12-15-adaptive-builder
python3 -B "$r/replay.py" score "$r"/gate-*.jsonl
python3 -B "$r/../2026-12-15-invminer/retry/diagnostics.py" "$r"/gate-*.jsonl
out=$(mktemp -d)
for f in recent trained-C rpc-23729; do
  python3 -B "$r/replay.py" "$out/gate-$f.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$f" || break
done
python3 -B "$r/replay.py" score "$out"/gate-*.jsonl
```
