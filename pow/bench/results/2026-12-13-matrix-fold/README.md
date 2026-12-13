# Combined Metal worker throughput on M1 Max

Keeping each 8×8 matrix product in registers improved steady combined tickets per second on both held-out model pairs. Both two-sided 95% confidence intervals cleared the required **+0.5% lower bound**. The control was [`02ae388`](https://github.com/jpaljasma/neb-miner-metal/commit/02ae38871ab9febbdd16b777be79dfcf62edbf19). The candidate changes [the KEP1 matrix kernel](../../../../pow/gpu/kep1.metal).

| Holdout | Control tickets/s | Register fold tickets/s | Paired gain (95% CI) | Faster pairs |
|---|---:|---:|---:|---:|
| Trained C | 1,197,033 | 1,263,009 | +5.51% (+2.60% to +8.50%) | 20/24 |
| RPC 23,729 | 1,235,546 | 1,327,580 | +7.45% (+4.66% to +10.31%) | 20/24 |

## What changed

Each SIMD lane holds two adjacent elements of a matrix product. The kernel clips each element and folds its weight-dependent salt into a pair of running sums. Two shuffles after the tile loop route these sums into the eight digest lanes. This removes a threadgroup store and two SIMD barriers per tile and cuts threadgroup storage from 6,944 to 5,920 bytes. The lane layout follows the Apple GPU mapping used by [MLX Steel](https://github.com/ml-explore/mlx/blob/52a6c234ab35ddf46c8bd1517b849b59b610d078/mlx/backend/metal/kernels/steel/gemm/mma.h#L49-L56). The existing matrix path is restricted to M1 Max with 32-lane SIMD groups.

## Selection

Two separate 2×2 experiments used HF 15,899 with eight matched blocks each. In each four-block cycle every variant occupied every position once. The first experiment explored zero skipping inspired by the [NEB v1.2.0 CUDA table kernel](https://github.com/SilasEigen/neb/blob/9ee2cdc19d1665cdfcb6b55f4e2ec24766d75c63/pow/gpu/nebhash2_table_cuda.cu#L130-L147). The second crossed register folding with packed input stores. Percentages compare each cell with its own experiment's control.

| Experiment | Factor A alone | Factor B alone | Both |
|---|---|---|---:|
| [Empty upper tile](discovery.jsonl) | Skip the upper product for ≤8 live samples (`s`) −8.05% | Always load four adjacent bytes together (`v`) +1.19% | −9.48% |
| [Matrix storage](matrix.jsonl) | Register fold (`r`) +11.04% | Stage four FP16 inputs together (`p`) +4.47% | +9.42% |

Only the register fold advanced to confirmation. The discovery rows are excluded from both holdout intervals.

## Confirmation

On macOS 26.6.2 with rustc 1.100.1, each process ran the release worker against a loopback work service at share difficulty 65,536 with GPU-prepared inputs. Each pair received six identical jobs using the same [public weights](../2026-12-04-combined-inputs/worker-fixtures.csv). The first warmed the pipeline and model. The next five count complete 16,384-nonce batches through the first test solution per job, including CPU verification and local submissions. Orders alternate within each fixture. Each arm ran first 12 times per fixture.

Each arm completed 33,505,280 timed tickets. Across all six jobs per process the workers returned identical ordered shares (638) and test solutions (288), with zero verification mismatches, fallbacks or failed submissions. The [raw paired measurements](confirm.jsonl) include a SHA-256 of the matched per-job nonces and counts. Rates are geometric means. The interval uses the mean paired log time ratio (control over candidate) ± Student t with 23 degrees of freedom times its standard error, transformed back to percentages. Grouping adjacent opposite-order pairs into 12 blocks still gives lower bounds of +2.88% and +4.05%.

The desktop was active during measurement. These intervals describe repeated local jobs on this Mac. Pool latency, live acceptance and sustained thermal behavior require separate measurements. Including the first job reduces the point estimates to +4.82% and +3.85%.

## Correctness and replay

The existing `metal_factorial` example compared integer, scalar FP16 and matrix tickets byte for byte on both slots of all three fixtures. Six blocks of 16,384 per slot gave 589,824 matching tickets, plus CPU spot checks and ranges ending at the maximum nonce. Each fixture used the packed weights and hash from its manifest, an 80-byte header containing bytes 0 through 79, and `exhaustive-dense SLOT 4 6 2147483648`. [Kernel replay instructions](../2026-11-29-dense/README.md#reproduce-on-your-mac)

Run from the repo root with Python 3.11 or later. For fresh data, build the control and candidate in their respective checkouts with `cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer --features metal --bin neb-miner-metal`. Set `CONTROL` and `CANDIDATE` to the two executable paths and `DATASET` to the [pinned mainnet dataset](../2026-12-04-combined-finish/README.md#reproduce). The replay requires a new output file.

```sh
bench=pow/bench/results/2026-12-13-matrix-fold
python3 "$bench/score.py"
run_dir=$(mktemp -d)
python3 "$bench/replay.py" "$CONTROL" "$CANDIDATE" "$DATASET" "$run_dir/holdout.jsonl"
python3 "$bench/score.py" --holdout "$run_dir/holdout.jsonl"
```
