# Kepler screening and combined table construction on M1 Max

The control is the Apple silicon release from `2e9f3dff`. Both workers ran with combined lookups, TESS triples enabled and four synthetic Sky threads. Each row includes all 24 matched pairs in alternating order. The rate is the geometric mean of completed two-slot tickets per wall second, including setup, header changes, share verification and shutdown. The interval uses paired log rates and a two-sided Student t critical value with 23 degrees of freedom.

| Public model | Seconds per visit | Release MH/s | Candidate MH/s | Gain (95% CI) | Queued at close, release / candidate |
|---|---:|---:|---:|---:|---:|
| [Trained C](gate-trained-C.jsonl) | 6 | 8.65 | 10.67 | +23.35% (+20.45% to +26.32%) | 1 / 5 |
| [RPC 23,729](gate-rpc-23729.jsonl) | 6 | 25.42 | 29.01 | +14.14% (+10.45% to +17.95%) | 6 / 9 |
| [Block 36,529](gate-recent.jsonl) | 20 | 64.66 | 72.55 | +12.20% (+10.29% to +14.15%) | 15 / 28 |

All 72 pairs favored the candidate. All lower bounds exceeded +0.5%. Combining adjacent opposite-order pairs into 12 blocks gave lower bounds of +20.40%, +9.57% and +9.98%. The first two fixtures exceed the TESS triple limit and exercise the pair path. Both builds completed the triple cache on every block 36,529 visit. The harness required zero mismatches, fallbacks, backpressure and write errors. A forced socket close can leave messages queued. These tests measure completed tickets, not pool credit.

Background rendering varied. The third holdout paused after 14 completed pairs. An interrupted visit had no completed pair. The remaining ten pairs resumed from the same binary hashes and the next scheduled header. The initial 14 averaged 57.08 and 64.30 MH/s respectively, and the final ten averaged 76.99 and 85.91 MH/s. The absolute rates depend on other GPU users as well as model sparsity.

## Continuous combined mining

On the same public models, the [two-minute visit](continuous.jsonl) averaged 101.89 MH/s including startup and 106.50 MH/s warm. The [five-minute visit](extended.jsonl) completed 36,397,251,584 tickets in 300.068 seconds, or **121.30 MH/s** including startup. The tables finished at 5.67 seconds. Periodic samples after completion averaged 123.63 MH/s. The five-minute worker completed 91 header rolls and 1,644 synthetic Sky batches. Two and four messages respectively were queued at forced shutdown.

The five-minute visit exceeded 105 MH/s on this fixture. These are individual diagnostics with different header sequences and varying background load. The 95% improvement intervals above apply to matched short visits only. They do not establish an absolute 105 MH/s lower bound or a live pool rate.

### Kepler in isolation

The [single-slot benchmark](kepler.rs) uses the existing Kepler scanner. It completes eight full nonce ranges on each model with independent headers, charging startup to the cumulative rate. It has no Sky load. On [36,529](kepler-36529.csv), the scanner completed 3,332,115,108 tickets over 24.01 seconds, or **138.79 MH/s**. The [23,759 weights](kepler-23759.csv) produced 535,444,589 over 18.84 seconds, or **28.43 MH/s**. All 250 returned hits passed the CPU reference. These diagnostics show model sensitivity. They do not measure a single-slot improvement or predict pool throughput.

For a model with 4,014 live Kepler rows out of 13,404, the probability of at most two live draws in 16 is about 10.01%. With 5,466 live rows that falls to 1.58% before any three-row recovery. Combined mining further requires the independent TESS digest. The full lookup path for the public 36,529 model pair completes about 9.23% of screened nonces. It would need about 1.138 billion screens per second to sustain 105 million tickets per second with full tables.

### Correctness

The release library, combined worker and Metal combined suites passed 28 regular and 11 explicitly enabled tests. Device checks forced repeated overflow splits with a 512-record staging buffer, verified a range ending at the maximum nonce, varied both ends of the cached prefix and compared a 16,777,216-nonce dispatch against four smaller ranges. The turnover test matched 6,003 eligible nonces against the CPU and covered 764 reused and 235 rebuilt triples. The independent exhaustive comparison passed both slots on HF 15,899, Trained C and RPC 23,729.

## What changed

The combined worker with `--combined-triples` uses a dedicated Kepler pass. A surviving nonce reserves one record directly. The second pass uses the compacted count to dispatch TESS. The CPU caches the BLAKE3 chaining value and first-round columns for the most recent 76-byte header prefix. It supplies the nonce range, target and published table bounds for every dispatch. Both slot digests and the final BLAKE3 ticket still depend on the selected samples and key.

The Kepler pair eligibility estimate sizes the dispatch. While building tables the maximum is 4,194,304 nonces. After publication it rises to 16,777,216. The host halves that size until expected survivors fit within 90% of the buffer or the entire range fits. The two work buffers now use 80 MiB for records and 8 MiB for hits, down from 160 and 16 MiB. This saves 88 MiB independently of the model tables. There are no additional CPU threads.

The estimate only affects scheduling. The GPU counts every survivor, bounds writes and skips the second pass if the count overflows. The host discards that attempt and splits the same range in nonce order. Only the completed subranges contribute hits or counts. Audit spacing is bounded by 268,435,456 screened nonces, even when the batch grows. The worker still verifies each reported share on the CPU.

Cached pairs now build in slices of up to 262,144 and TESS triples in slices of up to 524,288. The builder reads adjacent signed shorts, widens before addition and restores the eight digest lanes after folding each weight. Only completed slices become visible. Larger slices can delay response to replacement jobs, so measure stale shares during a live test.

## Discovery

The initial CSV columns are block, mask, screened, evaluated, seconds and tickets per second. Each arm swept 33,554,432 nonces on the same header. The harness checked ordered hit lists and counts against the other arms. Block zero is warmup. These timings exclude setup. The unqualified filenames use HF 15,899 and the recent files use public block 36,529. The initial discovery screens used pairs only.

- [First screen](discovery.csv), [recent](recent-screen.csv) and [RPC 23,729](rpc-screen.csv) used bit 0 for deferring the last ChaCha diagonal, bit 1 for direct reservations, bit 2 for delaying rejection until all rank loads and bit 3 for specializing the Kepler row count. Delaying rejection reduced throughput.
- [Split diagonal](split.csv) and [recent](split-recent.csv) used bit 2 to consume two outputs at a time and bit 3 for a SIMD mask with population counts. Results varied by model.
- [Batch size](batch.csv) and [recent](batch-recent.csv) kept bits 0 and 1 and multiplied the 4,194,304 range by 2 raised to the upper two bits. On the recent weights, mask 0 averaged 111.71 MH/s geometrically and mask 10 reached 129.83 MH/s. The worker bounds its staging memory separately.
- [BLAKE3](hash.csv) and [recent](hash-recent.csv) used the largest batch. Bit 2 moved three more nonce-independent operations to the CPU. The gain was inconsistent, so the candidate keeps the existing column calculation and reuses it across batches.

The first [pilot](pilot.jsonl) compared the release and a candidate with batching, header reuse and direct reservations on the same header sequence. The latter took 8.32 seconds to finish the tables and averaged 74.62 MH/s versus 76.31 for the release. Adding vector loads and larger build slices brought completion to 5.36 and 5.08 seconds in two exploratory visits. The paired worker gate tests the complete change.

## Additional screening experiments

After the worker gate, a second experiment tested the qualified scanner against 15 alternatives. The candidate for release remains mask 0. The other masks combined four changes.

| Bit value | Change |
|---|---|
| 1 | Separate aligned 32-byte keys from 8-byte nonce and index records |
| 2 | Wait for eight Kepler ranks before the first rejection check |
| 4 | Use the Metal vector rotate intrinsic in place of shifts and OR |
| 8 | Dispatch 256 Kepler threads per group instead of 128 |

The [HF 15,899](screen-discovery-hf-15899.csv) and [36,529](screen-discovery-recent.csv) screens rotated all 16 masks over 16 headers with two dispatches each. Mask 5 looked promising on the triple fixture. The confirmation alternated mask 0 and mask 5 on 24 fresh headers per fixture, with six dispatches of 16,777,216 nonces per visit. All masks returned identical counts and ordered hit lists within each block. Both passes used prepared tables. The rates below exclude setup and Sky work.

| Public model | Mask 0 billion screens/s | Mask 5 billion screens/s | Paired gain (95% CI) |
|---|---:|---:|---:|
| [Trained C](screen-confirm-trained-C.csv) | 2.186 | 2.186 | −0.02% (−0.79% to +0.76%) |
| [RPC 23,729](screen-confirm-rpc-23729.csv) | 2.108 | 2.130 | +1.04% (−0.22% to +2.31%) |
| [Block 36,529](screen-confirm-recent.csv) | 1.641 | 1.658 | +1.02% (+0.40% to +1.64%) |

None of the three lower bounds cleared +0.5%. The screening changes were dropped. More survivors mean more TESS and final hash work. On 36,529 the qualified scanner completed 151.48 MH/s despite the lower screening rate. Each CSV row records block, mask, screened nonces, completed tickets, elapsed seconds, billion screens/s and MH/s. Exclude warmup block 0. Apply the same paired log calculation to screened nonces per second.

## Reproduction

Run from the repository root with exclusive GPU access. Use Python 3.11 or newer. Set `DATASET` to the pinned mainnet file, `CONTROL` to the Apple silicon executable from the [published release](https://github.com/jpaljasma/neb-miner-metal/releases/tag/metal-2026.12.13) and `CANDIDATE` to the optimized executable. Build with a separate Cargo target directory. The same public fixtures and local Sky server run on both sides. The replay has no pool connection.

```sh
bench=pow/bench/results/2026-12-13-kepler-batches
python3 -B "$bench/replay.py" score "$bench"/gate-*.jsonl
out=$(mktemp -d)
cargo build --locked --release --manifest-path node/Cargo.toml --target-dir "$out/target" \
  -p neb-gpuminer --features metal --bin neb-miner-metal
CANDIDATE="$out/target/release/neb-miner-metal"
for f in trained-C rpc-23729 recent; do
  python3 -B "$bench/replay.py" "$out/gate-$f.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$f"
done
python3 -B "$bench/replay.py" score "$out"/gate-*.jsonl
python3 -B pow/bench/results/2026-12-13-combined-cache/diagnostic.py \
  "$CONTROL" "$CANDIDATE" "$DATASET" "$out/continuous.jsonl" 231 120 triples
python3 -B pow/bench/results/2026-12-13-combined-cache/diagnostic.py \
  "$CONTROL" "$CANDIDATE" "$DATASET" "$out/extended.jsonl" 232 300 triples
```

For the single-slot comparison use a clean scratch copy of the source with the changes applied. Copy the example into that checkout before building. The CSV columns are header ordinal, screens, completed tickets, CPU-checked hits, seconds, MH/s, cumulative seconds and cumulative MH/s.

```sh
cp "$bench/kepler.rs" node/crates/neb-gpuminer/examples/kepler_smoke.rs
cargo build --locked --release --manifest-path node/Cargo.toml --target-dir "$out/target" \
  -p neb-gpuminer --features metal --example kepler_smoke
for model in pow/bench/results/2026-12-13-combined-pairs/recent/slot-0.bin \
             node/crates/neb-gpuminer/tests/fixtures/kepler-anchor/23759.weights; do
  "$out/target/release/examples/kepler_smoke" "$DATASET" "$model"
done

export NEB_MAINNET_DATASET="$DATASET" NEB_COMBINED_PAIRS=1
for mode in regular ignored; do
  extra=()
  if [ "$mode" = ignored ]; then extra=(--ignored); fi
  cargo test --locked --release --manifest-path node/Cargo.toml --target-dir "$out/target" \
    -p neb-gpuminer --features metal --lib --test combined_worker --test metal_combined \
    -- --test-threads=1 "${extra[@]}"
done
```

For the exhaustive comparison use the [fixture manifest](../2026-12-04-combined-inputs/worker-fixtures.csv) and the [matrix procedure](../2026-12-13-matrix-fold/README.md). Run `metal_factorial DATASET FIXTURE_DIR exhaustive-dense SLOT 4 6 2147483648` with slots 0 and 1 on each fixture.
