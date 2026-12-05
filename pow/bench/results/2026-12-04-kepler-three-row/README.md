# Three-live-row recovery on low-eligibility Kepler jobs

At height 23,760, the Kepler model had 5,466 live rows out of 13,404. The two-pass miner could complete 1.5774% of screened nonces using up to two live rows. The 64-anchor variant also completes some nonces with exactly three live rows. The selector identifies a suitable third row and the finisher reconstructs its digest from the pair table and an exact final-layer correction.

The device tests use the publicly reconstructed block headers and model weights. [Fixture provenance](../../../../node/crates/neb-gpuminer/tests/fixtures/kepler-anchor/README.md)

## Measurements on the 64 GB M1 Max

The comparison used release `bd99767` and a 64-anchor prototype. Both received the same trained weights, headers, nonce ranges and targets within each pair. The setup-inclusive geometric mean was **+0.23% across two full-worker comparisons**. The individual changes had opposite signs. This small sample does not establish a worker speedup at 90% confidence.

| Worker run | Two-pass, M tickets/s | 64-anchor, M tickets/s | Change including setup |
|---|---:|---:|---:|
| Release ran first | 20.30 | 19.73 | −2.78% |
| Prototype ran first | 20.29 | 20.97 | +3.33% |

Each fresh worker processed three complete 2³²-nonce headers over loopback. Elapsed time covers model preparation, pair-table growth, CPU share verification and submission. A parked wait between headers to read the settled counters was excluded in both arms. On the two fully warmed headers the candidate retained all 140 release shares and found 11 additional shares that passed the independent C reference. Across all six jobs the oracle checked all 337 distinct reported shares, including 15 genuine three-row shares. [Worker timings and counts](worker.csv)

The release implementation also ran these jobs through the normal worker entry point. It activated automatically on both runs and reproduced the prototype’s warmed ticket counts and all 151 warmed share nonces. The overflow test forced a retry of the original range and matched the two-pass reference output.

| Sustained scanner replay | Two-pass, M tickets/s | 64-anchor, M tickets/s | Paired change (90% CI) |
|---|---:|---:|---:|
| Kepler 23,760 | 32.40 | 31.58 | −2.51% (−3.88% to −1.30%) |
| Kepler 23,758 | 32.51 | 31.58 | −2.86% (−3.54% to −2.21%) |

Each sustained comparison used 16 independently derived headers, balanced run order and 256 matched dispatches per arm. On 23,760, three-row recovery completed 7.07% more tickets in the same raw nonce range. Each range took longer to process. A shorter trial on the same weights gave +1.14% (90% CI −4.79% to +7.35%). The 64-anchor route was selected as an explicit exception to the +0.25% throughput gate for this Kepler regime. [Scanner measurements](scanner.csv)
