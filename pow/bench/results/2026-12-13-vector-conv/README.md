# Paired convolution loads and direct final-layer reads on M1 Max

The [KEP1 kernel](../../../gpu/kep1.metal) gained over 6% on both held-out pairs versus `47dc8ed`, the direct-input build. Each lower bound cleared the +0.5% gate.

| Holdout | Control tickets/s | Candidate tickets/s | Paired gain (95% CI) | Faster pairs |
|---|---:|---:|---:|---:|
| Trained C | 1,511,349 | 1,604,467 | +6.16% (+2.82% to +9.61%) | 22/24 |
| RPC 23,729 | 1,569,963 | 1,668,935 | +6.30% (+3.93% to +8.73%) | 22/24 |

## Changes and selection

Two eight-block screens used HF 15,899 with separate seeds. Every build ran twice in each position. Each percentage compares with the control in that screen.

| Screen | Direct final layer (`t`) | Second factor alone | Both |
|---|---:|---:|---:|
| [Hidden errors](matrix.jsonl) | +3.22% | Private error tiles (`e`) −1.08% | +0.05% |
| [Convolution](vector.jsonl) | +4.08% | Paired loads (`v`) +5.07% | +7.79% |

Only `tv` advanced. It keeps hidden errors shared and removes the 34 × 16-byte final-layer buffer. A single SIMD group reads the two signed errors and each lane's input directly from the padded row. [Interleaved reductions](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/) let a lane accumulate both outputs before folding them separately. Metal reported 1,152 bytes of static threadgroup storage, down from 1,696 (−32.1%).

The [CUDA vectorized load technique](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/) maps to 660 aligned `short2` reads per sample in place of 1,320 scalar short reads. Both paths read the same number of convolution bytes. The kernel widens to `int2` before adding and uses two shuffles to restore the eight digest lanes. These are source-level operation counts. Hardware cycles and total GPU bandwidth were not measured.

## Verification and reproduction

The [confirmation data](confirm.jsonl) follow the [four-thread Sky replay protocol](../2026-12-13-matrix-inputs/README.md) with fresh deterministic jobs. Each arm completed 32,636,928 timed tickets. Across all six jobs per process, both returned identical ordered results with 589 verified shares and 288 test solutions. Every process completed synthetic Sky work. The control completed 166 batches and the candidate 157 over different runtimes. Live pool throughput remains unmeasured for the new kernel.

Each fixture used 24 paired comparisons with alternating order. The first of six jobs warmed the model. The two-sided 95% interval uses the mean paired log time ratio over the remaining five jobs and Student t with 23 degrees of freedom. Rates are geometric means. Grouping adjacent opposite-order pairs gives lower bounds of +2.25% and +3.36%. Including warm-up gives point estimates of +5.09% and +4.04%.

Both slots of all three fixtures passed the [kernel replay](../2026-11-29-dense/README.md#reproduce-on-your-mac) with header bytes 0 through 79 and `exhaustive-dense SLOT 4 6 2147483648`. All 589,824 measured tickets matched integer and scalar FP16 outputs byte for byte. CPU spot checks, partial batches ending at the maximum nonce and 30 release tests passed.

Build both revisions in separate targets using `cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer --features metal --bin neb-miner-metal`. Set `CONTROL` and `CANDIDATE` to absolute executable paths and `DATASET` to the [pinned dataset](../2026-12-04-combined-finish/README.md#reproduce). Use Python 3.11 or later and exclusive GPU access for fresh runs.

```sh
bench=pow/bench/results/2026-12-13-vector-conv
python3 -B "$bench/bench.py" score
run_dir=$(mktemp -d)
ln -s "$CONTROL" "$run_dir/stock"
ln -s "$CANDIDATE" "$run_dir/tv"
python3 -B "$bench/bench.py" holdout "$run_dir" "$DATASET" "$run_dir/holdout.jsonl"
python3 -B "$bench/bench.py" score --holdout "$run_dir/holdout.jsonl"
```
