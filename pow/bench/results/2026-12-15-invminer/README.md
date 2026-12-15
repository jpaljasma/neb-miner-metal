# M1 Max split screening and aligned builders

**Rejected.** The [candidate](candidate.patch) built tables faster in isolation but missed the whole-worker gate on Trained C. Keep the production scanner and builder.

The [INVminer v2.3.0.5 release notes](https://github.com/getrigeos/INVminer-Release/releases/tag/v2.3.0.5) describe earlier exits, cache-aware subchunks and aligned cold tables. This experiment tests independent Metal implementations against `b03b8a7acb02337ac2d971fd258e8cc676e6c12a`. The baseline already tags live ranks, sums their tags and supports direct sparse reservations. The tests leave the CPU verifier unchanged. NVIDIA instruction scheduling and AVX2 do not translate directly to M1 Max.

See the [independent retry](retry/README.md) for a direct shared-buffer implementation and separate measurements of construction and warm throughput.

## Discovery

Each baseline is mask 0. The percentages below are geometric means of matched throughput ratios, excluding warmup block 0. All discovery jobs use public weights. The GPU was exclusive throughout timing.

- [Split screen](screen.patch) tested all 16 combinations. Bit 1 sets 32 threads instead of 128, bit 2 changes Kepler group order to 0, 3, 2, 1, bit 4 defers the maximum reduction and bit 8 checks for early rejection only after eight draws. Each arm screened 67,108,864 nonces per block for ten timed blocks on each fixture. Counts and ordered hits matched within each block. Mask 2 gained 0.10% on [Trained C](screen-trained-C.csv), 2.06% on [RPC 23,729](screen-rpc-23729.csv) and 1.11% on [Recent](screen-recent.csv). Deferring rejection cost 6.9–9.0% across matched settings.
- [Builder screen](builders.patch) tested ten valid combinations on Recent. Bit 1 pads the builder stride from 3,636 to 3,648 bytes, bit 2 stores the hidden error mask in that padding, bit 4 uses four aligned signed shorts widened to 32 bits before summation, and bit 8 folds all-zero outputs analytically. Bits 2 and 4 require bit 1. For each of twelve timed blocks, each arm built 524,288 entries. Every [slice digest](builders.csv) matched. Mask 7 gained 12.84% for Kepler pairs and 5.78% for TESS triples. Mask 5 gained 8.42% and 6.03%. These timings exclude packing and hidden table setup after warmup. They measure builder speed only.

## Worker tests

The candidate combines screen mask 2 and builder mask 7. It retains the original row layout for exhaustive scans and allocates an extra 3,648 bytes per source row during construction. Only live rows are copied. The precomputed mask records which of the 32 signed hidden errors are nonzero. Each weight keeps its original salt and digest lane. Threadgroup storage is unchanged.

The [pilot](pilot.jsonl) used sequence 186, difficulty 2²⁰, four synthetic Sky threads and one visit per arm per fixture. Timings include setup and rolls. Arm 0 is the control and arm 1 the candidate.

| Fixture | Seconds per arm | Control MH/s | Candidate MH/s |
| --- | ---: | ---: | ---: |
| Trained C | 6 | 15.428 | 15.064 |
| RPC 23,729 | 6 | 42.461 | 42.253 |
| Recent | 14 | 116.074 | 117.582 |

The Recent triple table completed in 3.70 s versus 3.87 s. After construction the two periodic samples gave 155.88 versus 156.58 MH/s. This single pilot cannot establish a sustained gain.

The release library, combined worker and Metal combined suites passed 28 regular and 12 device tests. Both slots passed exhaustive comparisons for Trained C, RPC 23,729 and HF 15,899. CPU parity checks covered 65,536 ordinary nonces and 2,051 ending at the maximum nonce. On sequence 198 both releases returned [identical ordered hits](headers.json) for two complete warm headers (386 and 373). SHA-256 covers little-endian 32-bit nonce streams.

## Qualification

The [worker harness](../2026-12-13-kepler-batches/replay.py) uses fresh synthetic headers, alternating run order, four active Sky threads and completed tickets per wall second. The gate requires the lower endpoint of a two-sided 95% Student interval on 24 paired log rate ratios to exceed +0.5% on each fixture. Stop after the first failed fixture. Keep every completed pair.

On [Trained C](gate-trained-C.jsonl), the geometric means were 15.585 MH/s for the control and 15.511 MH/s for the candidate. The paired change was **−0.477%** (95% CI **−1.730% to +0.792%**). The candidate won 11 of 24 pairs. All pairs completed without retries. The control and candidate processed 791 and 787 synthetic Sky batches respectively, with 48 audits each and one and two queued submissions at shutdown. The lower bound missed the gate, so RPC 23,729 and Recent received discovery runs only.

## Reproduction

Use separate clean copies of the baseline for each patch, separate Cargo target directories and an exclusive M1 Max. Set `DATASET` to the pinned mainnet dataset. Apply [candidate.patch](candidate.patch) only to the candidate copy. Build both workers with `cargo build --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal --bin neb-miner-metal`. Set `CONTROL` and `CANDIDATE` to the resulting executables. Run from the repo root with Python 3.11 or newer.

```sh
results=pow/bench/results/2026-12-15-invminer
python3 -B "$results/discovery.py"
# The archived result exits 1 because it missed the gate.
python3 -B "$results/replay.py" score "$results/gate-trained-C.jsonl"
python3 -B "$results/check_headers.py" "$CONTROL" "$CANDIDATE" "$DATASET"
out=$(mktemp -d)
for f in trained-C rpc-23729 recent; do
  python3 -B "$results/replay.py" "$out/gate-$f.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$f" || break
  python3 -B "$results/replay.py" score "$out/gate-$f.jsonl" || break
done
```

For discovery set `RECENT=pow/bench/results/2026-12-13-combined-pairs/recent`. For the other two fixtures, use the [public manifest](../2026-12-04-combined-inputs/worker-fixtures.csv) to place each slot's weights and hex weights hash in `slot-N.bin` and `slot-N.hash` in its own directory. Set `FIXTURE` to each directory in turn, including Recent.

```sh
export NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples
# With screen.patch
cargo run --manifest-path node/Cargo.toml --release --locked -p neb-gpuminer --features metal --example combined_pairs -- "$DATASET" "$FIXTURE" 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 10 4
# With builders.patch on a fresh baseline
cargo run --manifest-path node/Cargo.toml --release --locked -p neb-gpuminer --features metal --example combined_pairs -- "$DATASET" "$RECENT" 0,1,3,5,7,8,9,11,13,15 12 9
```
