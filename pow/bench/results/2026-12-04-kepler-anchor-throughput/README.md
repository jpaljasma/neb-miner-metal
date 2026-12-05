# Kepler 64-anchor scanner throughput on M1 Max

The experiment compared the 64-anchor scanner at commit `7a26d14` with seven variants on the same M1 Max. Each mask in [the measurements](measurements.csv) combines three independent changes: bit 0 increases selector threadgroup width from 128 to 256, bit 1 splits the last ChaCha diagonal, and bit 2 reserves an output slot with an atomic increment from each eligible thread. Mask 0 is the baseline. Mask 6 was fastest in discovery.

| Phase | Work height | Nonces per dispatch | Paired headers | Baseline MH/s | Mask 6 MH/s | Gain (two-sided 90% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Eight combinations, shuffled within header | 23,760 | 4,194,304 | 16 | 28.76 | 29.65 | +3.09% (−0.88%, +7.22%) |
| Independent confirmation | 23,758 | 4,194,304 | 40 | 28.08 | 29.56 | +5.25% (+2.87%, +7.67%) |
| Steady-state confirmation, fresh headers | 23,758 | 16,777,216 | 40 | 32.99 | 34.13 | +3.46% (+2.74%, +4.19%) |

Each observation covers eight contiguous dispatches on a prepared model. All arms in a block used the same header, target and nonce range. The confirmation arms ran in balanced randomized order. The harness checked the known oracle fixtures and required identical evaluated counts and returned share nonces in each block. Timing includes command submission, completion and host handling of results. It excludes model setup, pool delivery and header generation.

To recompute the interval, omit header 0 (warmup). Within each phase and header, divide completed tickets by wall seconds for each arm. Take the natural log of the candidate-to-baseline rate ratio. Compute a two-sided 90% Student t interval for the mean of those paired logs, then convert each endpoint with `100 * (exp(x) - 1)`. Each header contributes one observation.
