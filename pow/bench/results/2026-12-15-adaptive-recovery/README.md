# Adaptive Kepler eligibility recovery on M1 Max

Both dense-model performance holdouts passed the +0.25% gate. The [selector](../../../../node/crates/neb-gpuminer/src/metal_recovery.rs) runs once per eligible Kepler table. It leaves the ordinary Metal source, three counters and 40-byte survivor layout in place on the default path.

| Whole-worker holdout | Eligible, control → candidate | Control MH/s | Candidate MH/s | Change | Two-sided 95% CI | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [RPC 23,729](rpc-23729.jsonl) | 2.1231% → 2.5975% | 37.525 | 40.955 | +9.139% | +7.988% to +10.303% | 24/24 |
| [HF 15,899](hf-15899.jsonl) | 1.2417% → 1.4518% | 20.708 | 22.641 | +9.332% | +7.371% to +11.329% | 23/24 |

The control is revision `a6f066bfe98df1275ae382beefcdf3856bf6f920`. The candidate adds the adaptive path to that revision. Each record contains SHA-256 digests for both binaries and the synthetic jobs. The two fixtures were used in discovery. Confirmation uses fresh headers on those models. The results measure the entire worker, including setup and rolls, over six-second loopback visits on an exclusive GPU. Each interval uses all 24 paired log rate ratios in alternating order. No pool throughput or peak is inferred.

All visits used four Sky threads. RPC completed 738 control and 740 candidate Sky batches. HF completed 681 and 677. Each arm completed 48 audits per fixture. Across visits, RPC had 8 and 13 submissions queued at shutdown, and HF had 2 and 10. The harness rejects in-run pressure, submission errors, mismatches, fallbacks and disabled scanners.

## Selection and correctness

In triples mode, wait for both pair tables to finish. Keep any TESS triple allocation on its existing path. For a dense 13,404-row Kepler model with 4,096–6,000 live rows, count anchors whose entire convolution contribution is zero. Require at least 5% anchors. Then sample 32,768 triples of live ranks with replacement, counting triples that include an anchor and have no hidden output common to all three rows. The expected relative eligibility gain is the sampled fraction times the probability of exactly three live draws divided by the probability of zero through two. Require at least 15% projected extra tickets to offset slower screening. This heuristic cannot guarantee a speedup on an unseen model. The +0.25% threshold applies to measured worker throughput.

The [recovery kernels](../../../gpu/kepler_recovery.metal) subtract the final layer from existing digests. For each remaining weight, one or more rows contribute zero. Adding the three pairs, subtracting the three singles and adding the empty digest reconstructs that weight exactly, including clipping and salting. Recompute the final layer from the signed row products. Every actual triple is checked independently of the estimate. The cache is tied to one model and rank order. It becomes available only after the builder completes. A failed allocation or build retains ordinary screening.

The separate recovery scanner reserves 160 MiB for two survivor queues, two 8 MiB hit arrays, and small counters. Its pipeline can stay allocated after a model switch. For n live rows the model-specific residual table uses 32 × (n(n+1)/2 + n + 1) bytes, plus 64 × (n+1) bytes of final products, 4 × n mask bytes and 26,808 tag bytes. No extra threadgroup arrays or CPU builder threads are needed.

The release library, combined worker and Metal combined suites passed 31 regular and 14 serialized device tests. The turnover test covers Trained C → RPC → HF → Trained C, CPU selection, equality and predecessor targets, forced overflow replay and 65,539 nonces ending at the maximum. Exhaustive parity passed on both slots of Trained C, RPC and HF. The Recent example also checked 65,536 ordinary and 2,051 end-of-range nonces.

The [complete-header checks](headers.jsonl) used two warm headers per fixture. Trained C and Recent were correctness controls with recovery off. Both returned exactly the same ordered hits as the original worker. No speed improvement is claimed for these controls. RPC retained all 169 original hits and returned 222 in total. HF retained all 101 and returned 129. The test verifies ordering, uniqueness and set inclusion before storing counts and hashes.

## Replay

Build the control and candidate from separate source trees with distinct Cargo target directories. In each tree run `cargo build --manifest-path node/Cargo.toml --release --locked -p neb-gpuminer --features metal --bin neb-miner-metal`. Set `CONTROL` and `CANDIDATE` to the corresponding binaries and `DATASET` to the pinned mainnet data. Run from the repository root on an exclusive M1 Max with Python 3.11 or later. These scripts do not pause live workers.

```sh
r=pow/bench/results/2026-12-15-adaptive-recovery
out=$(mktemp -d)
for f in rpc-23729 hf-15899; do
    python3 -B "$r/replay.py" score "$r/$f.jsonl" || break
    python3 -B "$r/replay.py" "$out/$f.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$f" || break
    python3 -B "$r/replay.py" score "$out/$f.jsonl" || break
done
python3 -B "$r/check_headers.py" "$CONTROL" "$CANDIDATE" "$DATASET"
```

The harness checks every saved pair before resuming. Exit 21 indicates a submission sample in an incomplete visit. Retry that pair with the same binaries, header sequence and order. Exit 8 indicates a missed gate.
