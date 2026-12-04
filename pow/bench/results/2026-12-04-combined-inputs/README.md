# Metal input preparation for combined tickets on M1 Max

At share difficulty 65,536, the M1 Max worker completed **10.53% and 14.77% more combined tickets/s** on two held-out trained model pairs. CPU cycles per ticket fell by **90.54% and 90.55%**, respectively. These offline measurements include both models, CPU share verification and submission over loopback. The machine had 64 GB of unified memory.

## Full worker

| Share difficulty | Trained pair | Release tickets/s | Candidate tickets/s | Paired throughput change (90% CI) | CPU cycles/ticket change |
|---:|---|---:|---:|---:|---:|
| 65,536 | C | 1,093,923 | 1,209,116 | +10.53% (+8.70% to +12.39%) | −90.54% |
| 65,536 | RPC 23,729 | 1,089,802 | 1,250,752 | +14.77% (+11.80% to +17.82%) | −90.55% |
| 256 | C | 136,527 | 134,341 | −1.60% (−4.06% to +0.92%) | +0.38% |
| 256 | RPC 23,729 | 152,673 | 153,338 | +0.44% (−0.97% to +1.87%) | −0.20% |

The release at `3e36002` and the candidate both finished tickets on Metal. The candidate also prepared inputs on Metal at difficulty 65,536. At 256 the logs confirmed that both workers used CPU-prepared inputs. Each throughput interval at 65,536 cleared the specified +0.25% lower bound. The two bypass intervals spanned zero. These jobs ran locally and provide no measurement of pool acceptance.

Why the cutoff? On two earlier model pairs, always preparing inputs on Metal reduced CPU cycles per ticket by 7–8% at difficulty 256. Full-worker throughput changed by +0.90% (90% CI −2.13% to +4.03%) and −0.01% (−1.64% to +1.64%). Moving input preparation off the CPU did not establish a throughput gain with that many shares to verify. The lower-share-frequency replay improved by +8.86% and +12.07%, which motivated testing the automatic policy on fresh weights and headers.

For each row, 12 pairs of fresh worker processes ran in balanced order, six release-first and six candidate-first. Both workers in a pair received the same four jobs. The first job warmed the model and pipelines. Steady throughput counts complete 16,384-nonce batches in jobs two through four, ending with the batch that found each first test solution. Each binary submitted the same **6,308 verified shares and 192 test solutions** across all 192 distinct jobs, with no mismatches, fallback or submission failures. Darwin's per-process resource counters supplied CPU cycles and retired instructions over the steady jobs. Rates are geometric means. Intervals use paired log ratios with a two-sided Student t interval (11 degrees of freedom). [Per-process measurements](worker-blocks.csv) · [Recompute the intervals](score-worker.py) · [Weights and checksums](worker-fixtures.csv)

To replay the full workers on an otherwise idle M1 Max, use the `3e36002` and candidate release executables and the pinned mainnet dataset. This command runs one paired round per fixture and target regime. The public seed generates fresh headers, so share counts can differ from the table. The scorer reproduces the published intervals directly from the archived measurements.

```sh
bench=pow/bench/results/2026-12-04-combined-inputs
python3 "$bench/replay-worker.py" --control "$control" --candidate "$candidate" \
  --dataset "$dataset" --fixture both --target both --round 1
python3 "$bench/score-worker.py"
```

## Warm scanner

The warm scanner comparison forces each input path on the same resident models. Timing covers both exhaustive slot digests, the combined ticket hash, the full 256-bit target comparison and return of the ordered hits.

| Trained pair | Nonces per call | Stock tickets/s | Prepared tickets/s | Paired gain | Two-sided 90% CI |
|---|---:|---:|---:|---:|---:|
| HF 15,899 | 16,384 | 1,149,428 | 1,310,498 | +13.94% | +10.02% to +18.00% |
| RPC 23,163 | 16,384 | 1,194,399 | 1,348,596 | +12.90% | +12.17% to +13.64% |
| HF 15,899 | 2,051 | 614,846 | 880,113 | +43.26% | +40.30% to +46.29% |
| RPC 23,163 | 2,051 | 644,122 | 939,801 | +45.86% | +42.14% to +49.68% |

The stock scanner at `3e36002` already writes both digest streams into their final shared Metal buffers. It generates the nonce key, slot-specific ChaCha8 indices and compacted live-row lists on the CPU for each slot. The new Metal pass computes one BLAKE3 header key per nonce. Both slots and the finisher read that key. Each slot generates indices with its own ChaCha8 counter and dataset size. A per-model bitmap identifies live rows for the compact kernel. The input pass and the existing digest kernel execute consecutively in one command buffer per slot. The official CPU engine also uses one header key for both slots and the final ticket. [Official combined CPU engine](https://github.com/SilasEigen/neb/blob/7605ba5132e09aa5412c89274e770b1d2682db9d/node/crates/neb-engines/src/engine.rs#L423-L463)

The worker selects GPU preparation on M1 Max for little-endian job targets at or below ⌊(2²⁵⁶−1)/65,536⌋. Easier targets use CPU preparation and the existing Metal finisher. A change in share difficulty takes effect even with identical model weights. Model probes and periodic audits use the actual job's selected path as they exercise synthetic target boundaries. The first qualifying job allocates the optional pipelines and buffers. If GPU input preparation fails, the worker retries the same range with CPU-prepared inputs. If the optional finisher fails, it retries the existing digests with the established Metal finisher before falling back to the CPU.

## Paired replay

The as-built stock scanner ran before candidate testing. Its four-call, full-size calibration measured 1,169,290 tickets/s on discovery A, 1,221,604 on HF and 1,226,637 on RPC. Two independent discovery blocks on A found full-size gains of 12.07% and 11.64%. The two public holdouts then ran eight prespecified blocks each, in fresh processes with four ABBA and four BAAB orders per fixture. The fixture order alternated. Both arms shared immutable prepared models and warmed before timing, using the normal worker's matrix pipeline selection.

Each block compared identical headers, targets and nonce ranges across arms. There were 16 full-size calls and 32 partial calls per arm. Share admission probabilities were roughly 2⁻⁸ and 2⁻²⁴. Within a fixture, eight paired log ratios of total stock time to total prepared time give the geometric mean gain and Student t interval (7 degrees of freedom). The absolute rates divide total tickets by total measured wall seconds. Each full-size lower confidence bound exceeded the prespecified +0.25% threshold and partial throughput increased on both fixtures. Model setup, wire delivery and worker-side share verification are outside these replay timings. [Elapsed times and public replay seeds for every block](kernel-blocks.csv)

The 768 timed holdout call pairs returned identical ordered hit lists across 5,244,416 tickets per arm, with 3,269 matches on HF and 3,312 on RPC. Across all three model pairs, both slot outputs at each of 2,051 consecutive nonces matched the legacy exhaustive scanner. Six offsets per slot and fixture also matched the independent C digest, including the 2,048 dispatch boundary and the final 32-bit nonce. Cases covered equality, the immediately lower target, dense, all-admit and zero targets, changed headers at the same nonce range, overlapping ranges, reversed scanner order and swapped dataset-to-slot assignments. Mixed CPU/Metal slots matched CPU-constructed tickets in both traversal orders. An injected missing compact-row bitmap exercised same-range CPU input replay and strict-mode failure.

The fresh control calibration and paired replay use the pinned dataset and trained KEP1 weights in the earlier finisher study. Follow its fixture preparation steps, then build the example with the feature below. Run on an otherwise idle M1 Max. Use `ab` for ABBA and `ba` for BAAB. In each row of the CSV, the two batch sizes share one invocation. [Dataset and public fixture instructions](../2026-12-04-combined-finish/README.md#reproduce) · [Weight and file hashes](../2026-12-04-combined-finish/fixtures.csv)

```sh
cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer \
    --features metal-input-replay --example metal_combined_finish
replay=node/target/release/examples/metal_combined_finish
"$replay" "$dataset" "$scratch/hf-15899" inputs-parity ab 294121 2
"$replay" "$dataset" "$scratch/hf-15899" inputs-wall ba 299080 16
```
