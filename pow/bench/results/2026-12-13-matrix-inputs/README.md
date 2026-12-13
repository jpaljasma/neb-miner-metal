# M1 Max Metal throughput with four Sky Search threads

Loading inputs directly into SIMD-group matrix registers and using 128 threads per nonce improved steady combined worker throughput on both held-out model pairs. The control was the [previous release code](https://github.com/jpaljasma/neb-miner-metal/commit/f1b3d4828ce5088f8218e57fb68593358a97181f).

| Model pair | Control tickets/s | Direct inputs tickets/s | Paired gain (95% CI) | Faster pairs |
|---|---:|---:|---:|---:|
| Trained C | 1,301,555 | 1,486,881 | +14.24% (+10.90% to +17.68%) | 24/24 |
| RPC 23,729 | 1,331,884 | 1,557,796 | +16.96% (+12.94% to +21.13%) | 23/24 |

## What changed

Each lane reads two adjacent signed bytes from each half of the 16-sample input and zero-fills missing rows. Each SIMD group reuses those columns across all active output tiles. This removes the 4 KiB input buffer and 11 threadgroup barriers per active nonce. With four SIMD groups instead of eight, the [matrix kernel](../../../gpu/kep1.metal) uses 1,696 bytes of threadgroup memory, down from 5,920. The M1 Max device check and scalar and integer fallbacks are unchanged.

## Selection and confirmation

The [2×2 screen](matrix.jsonl) used eight matched blocks on HF 15,899. Each build occupied each position twice. Direct loads alone (`d`) gained 14.38% at 256 threads. Using 128 threads with staged inputs (`h`) gained 12.82%. Both changes together (`dh`) gained 16.42%. Only that combination advanced to the [independent confirmation runs](confirm.jsonl).

Each pair ran the same six jobs in fresh release processes on macOS 26.6.2 with rustc 1.100.1. A loopback service supplied public weights, GPU-prepared work at difficulty 65,536 and continuous synthetic Sky batches of eight 384-point curves. Each worker ran four Sky Search threads and completed at least one batch. The control completed 191 batches and the candidate completed 165 over their respective runtimes. Sky work was available throughout each run. Live pool timing, sustained thermal behavior and real Sky throughput remain unmeasured.

The first job warmed the model. The next five timed complete 16,384-nonce batches through each job's first test solution, including CPU verification and loopback submission. Each arm ran first 12 times per model pair. Both arms completed 34,390,016 timed tickets each and returned the same ordered 609 verified shares and 288 test solutions across all jobs. The replay rejects incomplete batches, verification errors, failed submissions and GPU fallbacks.

Rates are geometric means. For each model pair, the two-sided 95% Student t interval uses 24 paired log time ratios (control divided by candidate), transformed back to percentages. Both lower bounds had to exceed +0.5%. Grouping adjacent opposite-order pairs gives lower bounds of +10.88% and +11.56%. Including the warm-up job gives gains of +11.14% and +13.95%.

## Reproduce

Use Python 3.11 or later. Build in each checkout using `cargo build --release --locked --manifest-path node/Cargo.toml -p neb-gpuminer --features metal --bin neb-miner-metal`. Set `CONTROL` and `CANDIDATE` to the respective absolute executable paths and `DATASET` to the [pinned dataset](../2026-12-04-combined-finish/README.md#reproduce). From the candidate checkout, score the archived data, then run a fresh replay with exclusive use of the GPU.

```sh
bench=pow/bench/results/2026-12-13-matrix-inputs
python3 -B "$bench/score.py"
run_dir=$(mktemp -d)
ln -s "$CONTROL" "$run_dir/stock"
ln -s "$CANDIDATE" "$run_dir/dh"
python3 -B "$bench/replay.py" holdout "$run_dir" "$DATASET" "$run_dir/holdout.jsonl"
python3 -B "$bench/score.py" --holdout "$run_dir/holdout.jsonl"
```

For ticket parity, the [kernel replay](../2026-11-29-dense/README.md#reproduce-on-your-mac) used `exhaustive-dense SLOT 4 6 2147483648` for both slots of all three model pairs, with header bytes 0 through 79. All 589,824 measured tickets matched byte for byte across integer, scalar FP16 and matrix paths. CPU spot checks and partial batches ending at the maximum nonce also passed.
