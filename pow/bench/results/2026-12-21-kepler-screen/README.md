# Kepler screening on M1 Max

The candidate completed 0.81% more combined tickets per second than `396528d` across 16 model pairs (geometric mean). Chrome Helper also submitted Metal work, so the timing is provisional. This replay starts with prepared tables. It excludes construction, pool traffic, CPU helpers and Sky work.

| Live Kepler rows | Model pairs | Geometric mean gain |
|---|---:|---:|
| 3,737 and 4,014 | 4 | 1.64% |
| 4,015 through 6,209 | 12 | 0.54% |

The ordinary screen reduces ranks in independent groups and interleaves digest reads. At up to 4,014 live Kepler rows it also checks for rejection after draw six. In discovery, that extra check helped at 4,014 rows but lost throughput at 4,122. Neither threadgroup size won consistently, so both paths keep 128 threads. Narrower accumulators slowed several models. Constant-address rank reads gave mixed results. Neither change shipped in this candidate.

## Paired comparison

The [driver](../../kepler_screen.py) alternates which binary runs first. Each model pair has one warmup pair (block zero) and 64 measured pairs. The two builds matched on screened counts, completed counts and ordered result fingerprints in every pair. The candidate won 897 of 1,024 measured pairs.

The [per-model results](score.txt) use two-sided 90% Student-t intervals on paired log throughput ratios. All 16 lower bounds exceeded +0.15%. The smallest was +0.169% at 4,394 Kepler and 837 TESS rows. These intervals describe variation within this run. They cannot rule out bias from GPU contention.

[Raw visits](visits.csv) · [Baseline revision, seed and test binary hashes](run.json)

## Repeat with fresh headers

Use the [pinned dataset](../2026-12-04-combined-finish/README.md#reproduce), Python 3.11 or later and an idle M1 Max. From the repository root at the revision containing this report:

```sh
NEB_MAINNET_DATASET="$PWD/build/neb-datasets.bin" NEB_COMBINED_PAIRS=1 \
  python3 pow/bench/kepler_screen.py --base 396528d2ba7ff95f3a77cdd608499a5149b0bc14
```

The driver builds both revisions in separate targets and writes a fresh run under `build/kepler-screen/`. Use `--smoke` for an unscored parity check.
