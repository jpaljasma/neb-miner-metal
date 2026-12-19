# Dense Kepler recovery on M1 Max

The bitmap improved throughput on both dense public replays. K82 delivered fewer shares in the first second after a header roll. To enable recovery, pass `--combined-triples --kepler-bitmap` to `start-neb.command`. The launcher sets `NEB_METAL_KEPLER_BITMAP=1` for the worker at startup.

| Kepler rows | Stock MH/s | Bitmap MH/s | Change, two-sided 95% CI | Shares, stock → bitmap | First second after roll |
|---:|---:|---:|---:|---:|---:|
| 6,483 (K27) | 3.738 | 3.967 | +6.13% [+5.51%, +6.76%] | 101 → 112 | 28 → 32 |
| 6,209 (K82) | 5.940 | 6.175 | +3.97% [+2.90%, +5.05%] | 153 → 162 | 48 → 44 |

Eight matched pairs per model. Each visit started a fresh worker, built tables, screened two complete nonce ranges, and shut down. The rates above are geometric means of completed combined tickets per elapsed second from first job through process exit. Dense synthetic models deliberately stress low eligibility. These rates do not estimate a live peak.

The candidate won every pair. The lower bounds of the paired log-rate intervals exceed +0.25% on each model. Grouping adjacent pairs gives lower bounds of +5.80% and +3.08%. Both orders showed a positive gain. The second header preserved every stock hit in order. First-header coverage can differ during table publication. Median first submission after the roll moved from 165.3 to 174.4 ms on K27 and 161.4 to 163.7 ms on K82. A longer test with fixed job lifetimes is needed to evaluate stale-share effects.

The replays used the standard CPU helper settings and four Sky threads on a continuous loopback feed. Stock completed 25 Sky batches and the candidate completed 28. All 528 received shares passed independent CPU verification of both slots and the combined ticket. The workers passed 128 audits with no mismatches, fallbacks, write errors, backpressure or unsent submissions. The first two setup attempts required a completed Sky batch before shutdown. The timing harness subsequently recorded started and finished batches separately. Every scored visit finished at least one. GPU competition interrupted a later visit after one clean pair had finished. That pair was retained, and the incomplete pair restarted with the same jobs.

## How the bitmap works

Pack the 1,360 nonzero convolution flags per row into 43 words. The GPU emits one bit per unordered row pair, including the diagonal. A set bit means that those rows have no nonzero convolution weight in common. A triple qualifies when any pair is disjoint and no hidden output receives a contribution from all three rows. Each nonfinal weight then has at most two contributors. Add all three pair residuals and the empty residual, subtract all three singles, and recompute the last layer. Keep the row multiplicities.

The bitmap uses 2.51 MiB on K27 and 2.30 MiB on K82. The residual table adds 641.61 and 588.54 MiB respectively. The GPU handles the prefix, while CPU helpers keep the ordinary pair rule on their disjoint suffix. Overflow discards the speculative result and replays both halves in order. The device audit derives eligibility independently from the packed rows.

## Factorial screen

The four mask bits select split Kepler reductions (1), bitmap recovery (2), reduced first-pass buffer bindings (4) and signed TESS minima (8). Mask 2 had the best geometric mean relative to stock across both models. It recovered 11.70% and 9.38% more eligible tickets during discovery. Each 16-arm block used one header, a rotated order and the same two dispatches. Block zero warmed every pipeline. The two fresh confirmations used 24 alternating pairs of six dispatches each.

| Prepared tables | Stock MH/s | Bitmap MH/s | Change, two-sided 95% CI |
|---|---:|---:|---:|
| K27 | 7.197 | 7.711 | +7.15% [+6.98%, +7.32%] |
| K82 | 11.212 | 11.871 | +5.88% [+3.98%, +7.82%] |

Every GPU bitmap word matched its CPU counterpart. All 16 variants matched the CPU selection and ordered hits for their respective eligibility rules over 131,075 nonces ending at the maximum, including overflow replay, exact-target and predecessor probes. Among the extra tickets, 7 on K27 and 10 on K82 needed TESS triples too.

## Reproduction

Run `python3 score.py` in this directory to check [dispatch measurements](dispatch.csv) and [worker visits](worker.jsonl). The [fixture generator](fixtures.py) uses the public Recent model and the masks from the [earlier dense replays](../2026-12-16-dense-kepler/README.md).

The patches are alternatives against revision `ef58882`, which has the same tree as `f636933` on main. Apply each to a separate clean archive. The [worker patch](bitmap.patch) contains the measured configuration. The final source adds an opt-in switch and a 5% projected coverage floor before allocating residuals. This heuristic accounts for the observed screening cost. The full paired results above precede those two controls. The [factorial patch](factorial.patch) builds the research examples. Run only with exclusive GPU access and separate Cargo targets.

```sh
python3 "$study/fixtures.py" "$fixtures"
cargo build --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer \
  --features metal-bench,metal-input-replay --example combined_pairs --example watch_oracle
NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples BENCH_SEED=39 \
  "$CARGO_TARGET_DIR/release/examples/combined_pairs" "$dataset" "$fixtures/k27" \
  0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 16 2
```

Use seed 47 for K82. For confirmation use seeds 93 and 118 with `0,2 24 6`. For untimed parity set `CHECK_BITMAP=1` with all arms and `0 1`. Build the stock and worker archives with `--features metal --bin neb-miner-metal` in release mode. Run `python3 "$study/replay.py" "$stock" "$candidate" "$dataset" k27 101` for one pair. K27 uses blocks 101–108 and K82 uses 201–208. The loopback replay uses the repository's original Sky acceptance check.

The opt-in build passed 36 regular tests and 16 serialized device tests, including a default-off check followed by bitmap activation, forced queue overflow and dense-to-ordinary turnover. A separate one-header smoke test activated recovery on both dense fixtures. With the setting unset on K27 the worker retained the original path. The CPU verified all 28 submissions across these three visits. These checks are separate from the paired throughput estimates.
