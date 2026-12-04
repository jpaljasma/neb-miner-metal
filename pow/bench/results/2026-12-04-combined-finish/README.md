# Metal combined-ticket finish on M1 Max

The GPU finisher increased warm full-batch throughput from **623,765 to 780,098 complete combined tickets/s** across two public holdouts on an Apple M1 Max. The paired gain was **+25.10% [95% CI +23.71%, +26.50%]**. Each ticket includes both exhaustive Kepler and TESS model evaluations, one BLAKE3 combination, and the target decision.

## Measurements

Release builds used Rust 1.100.0 and macOS 26.6.2 on arm64. Each fresh process loaded one trained model pair, then warmed both arms. The host arm forced the stock hash and target code with `host_reference`. The strict Metal arm used `gpu_only`, which surfaces GPU errors. Both arms used the same pinned datasets, scanner configuration, deterministic offline headers, nonce windows and targets. The Metal arm writes the two digests directly into shared buffers. The timer includes GPU submission, synchronization and hit readback. The isolated finish starts with the digest buffers populated.

Each wall comparison used eight paired blocks per fixture, with four ABBA and four BAAB orders. There were four independent isolated-finish blocks per fixture. The absolute rates divide total completed tickets by timed wall seconds. Gains and two-sided 95% Student t intervals use the log ratios of host time to Metal time across whole paired blocks. The public holdout estimate gives each fixture equal representation.

| Timed path | Fixture | Host tickets/s | Metal tickets/s | Paired gain and 95% CI |
|---|---|---:|---:|---:|
| Full scan, 16,384 nonces | Discovery A | 571,576 | 707,568 | +23.84% [+22.42%, +25.28%] |
| Full scan, 16,384 nonces | HF 15,899 | 616,659 | 767,893 | +24.57% [+21.92%, +27.28%] |
| Full scan, 16,384 nonces | RPC 23,163 | 630,838 | 792,351 | +25.63% [+24.02%, +27.26%] |
| Full scan, 16,384 nonces | Both holdouts | 623,765 | 780,098 | +25.10% [+23.71%, +26.50%] |
| Partial scan, 2,051 nonces | Discovery A | 377,408 | 395,973 | +4.84% [−1.39%, +11.48%] |
| Partial scan, 2,051 nonces | HF 15,899 | 391,761 | 436,529 | +11.00% [−4.95%, +29.64%] |
| Partial scan, 2,051 nonces | RPC 23,163 | 367,243 | 407,679 | +11.18% [+4.45%, +18.35%] |
| Partial scan, 2,051 nonces | Both holdouts | 378,939 | 421,414 | +11.09% [+3.29%, +19.49%] |
| Isolated finish | Discovery A | 3,237,362 | 54,053,011 | 16.72× [15.19×, 18.40×] |
| Isolated finish | HF 15,899 | 3,251,861 | 56,057,914 | 17.25× [15.89×, 18.73×] |
| Isolated finish | RPC 23,163 | 3,242,987 | 56,451,916 | 17.43× [15.74×, 19.31×] |
| Isolated finish | Both holdouts | 3,247,418 | 56,254,225 | 17.34× [16.57×, 18.15×] |

At full batch size, the holdouts gained +25.17% [+23.89%, +26.46%] on the rare target (2⁻²⁴ admission probability) and +24.97% [+23.31%, +26.64%] on the hit-producing target (2⁻⁸). Host-first and Metal-first blocks returned +24.71% and +25.50%. The first and second halves returned +24.04% and +26.17%. [Paired per-block times, counts and fingerprints](blocks.csv) · [Scoring script](score.py)

## Correctness

All 5,136 full and partial scan pairs and all 1,536 isolated calls matched the complete ordered hit sets. Spot checks matched both Metal digest streams to the CPU reference at six offsets per fixture, including a dispatch boundary and the last 32-bit nonce. Both arms matched exact-ticket admission, its immediately lower target, and the hit lists from the CPU finisher at dense, all-admit and zero bounds. The strict GPU runs completed without fallback.

The unmodified archived control at `1465ef0ff5394dac1db08758cf222f8e252c197c` ran before the candidate. Its warm full-batch rates were 557,787/s, 623,225/s and 646,215/s on A, HF and RPC. An earlier unmodified stock calibration set the batch counts before paired timings began.

## Full worker comparison

The installed release at `1465ef0` and the candidate ran against the same local work service. Each holdout had eight pairs of fresh processes, with four runs in each order. Each pair received three identical jobs. At a share difficulty of 256 the CPU had a share to verify about every 256 tickets. Timing ran from each job offer through the worker's request for the next job, including CPU verification and submission. Jobs two and three yielded 32,768 steady tickets per process. Rates below are geometric means. Each interval uses eight paired log throughput ratios.

| Trained model pair | CPU finish, tickets/s | Metal finish, tickets/s | Paired gain (95% CI) | Identical shares / test solutions |
|---|---:|---:|---:|---:|
| HF 15,899 | 146,819 | 152,769 | +4.05% (+2.99% to +5.12%) | 1,590 / 24 |
| RPC 23,163 | 154,761 | 164,534 | +6.32% (+2.67% to +10.09%) | 1,499 / 24 |

Both binaries completed 786,432 tickets each across 48 jobs and returned identical ordered submissions. The candidate used Metal on every job. Neither binary reported a mismatch, fallback, full submission queue or write error. Median paired first-job latency changed by −0.13 ms on HF and −3.78 ms on RPC. One candidate startup took 301 ms to send the initial greeting. Startup is recorded separately from steady throughput. These measurements cover local job delivery and submission. Live-pool acceptance and wide-area latency require a pool run. [Worker timings and share counts](worker.csv) · [Metal compatibility checks](../../../../docs/metal-combined-ticket.md)

## Fixtures

Discovery A uses the previously published Kepler A and TESS A weights. HF 15,899 records a public model repository revision. RPC 23,163 records the tip state returned by the public JSON-RPC when the chain was at that height. Both fixed holdout pairs are included as packed 13,000-byte KEP1 weights. The manifest pins each public chain state, protocol weights hash and file SHA-256. [Fixture manifest](fixtures.csv)

The pinned mainnet dataset has SHA-256 `57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174` and BLAKE3 `790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72`. [Official NEB v1.1.0 dataset release](https://github.com/SilasEigen/neb/releases/tag/v1.1.0)

## Reproduce

Run from the repository root in Bash on an otherwise idle Metal system. The example recomputes the headers and both exhaustive digests locally from the published inputs. It needs no pool connection or payout configuration. [Replay example](../../../../node/crates/neb-gpuminer/examples/metal_combined_finish.rs)

```bash
bench=pow/bench/results/2026-12-04-combined-finish
scratch=$(mktemp -d)
dataset="$scratch/neb-datasets.bin"

curl --fail --location -o "$dataset" \
  https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin
printf '%s  %s\n' 57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174 "$dataset" |
  shasum -a 256 -c -

python3 - "$bench" "$scratch" <<'PY'
import csv
import hashlib
import sys
from pathlib import Path

bench, scratch = map(Path, sys.argv[1:])
with (bench / "fixtures.csv").open(newline="") as manifest:
    for row in csv.DictReader(manifest):
        packed = (bench / row["file"]).read_bytes()
        assert len(packed) == 13_000
        assert hashlib.sha256(packed).hexdigest() == row["sha256"]
        fixture = scratch / row["fixture"]
        fixture.mkdir(exist_ok=True)
        name = f"slot-{row['slot']}"
        (fixture / f"{name}.bin").write_bytes(packed)
        (fixture / f"{name}.hash").write_text(row["weights_hash"] + "\n")
PY

cargo build --locked --release --manifest-path node/Cargo.toml \
  -p neb-gpuminer --features metal --example metal_combined_finish
replay=node/target/release/examples/metal_combined_finish
fixtures=(A hf-15899 rpc-23163)
full_scans=(68 72 74)

for i in 0 1 2; do
  "$replay" "$dataset" "$scratch/${fixtures[i]}" parity ab "$((120400+i))" 3
done

for stage in wall finish; do
  blocks=8
  seed_base=1204100
  if [ "$stage" = finish ]; then
    blocks=4
    seed_base=1204600
  fi
  for ((block=0; block<blocks; block++)); do
    order=ab
    if ((block % 2)); then order=ba; fi
    for offset in 0 1 2; do
      i=$(((block+offset)%3))
      fixture=${fixtures[i]}
      repeats=${full_scans[i]}
      if [ "$stage" = finish ]; then repeats=64; fi
      "$replay" "$dataset" "$scratch/$fixture" "$stage" "$order" \
        "$((seed_base+100*i+block))" "$repeats" > "$scratch/$stage-$fixture-$block.csv"
    done
  done
done

python3 "$bench/score.py" "$scratch"
```

The example records wall nanoseconds, repeat counts and matching input and hit fingerprints. The checked-in CSV groups mutually exclusive rare and dense rows by block, stage and target. The isolated rows use the dense target. The scorer recomputes the published intervals from those block totals.
