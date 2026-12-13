# Two-slot lookup screening on M1 Max

[NEB 1.1.0](https://github.com/SilasEigen/neb/releases/tag/v1.1.0) activated [combined tickets](../../../../spec/combined-ticket.md) at height 30,420. The old single-slot miner could select nonces with up to two live samples in one slot. The combined worker disabled that path and computed both digests exhaustively. Comparing historical selective rates with the exhaustive combined rate mixes two changes.

## Results

The release worker passed the +0.5% lower-bound requirement in both 24-pair tests. [Raw measurements](confirm.jsonl) include all completed pairs. All 48 favored lookups.

| Public model pair | Exhaustive MH/s | Selective MH/s | Paired gain (95% CI) |
|---|---:|---:|---:|
| Trained C | 1.45 | 6.02 | +315.06% (+295.62% to +335.45%) |
| RPC 23,729 | 1.58 | 21.11 | +1,238.72% (+1,215.27% to +1,262.59%) |

Grouping adjacent opposite-order pairs gave lower bounds of +286.21% and +1,209.92%. These jobs test speed on fixed models. A new model can change joint eligibility substantially. Three incomplete blocks were restarted. The first error lacked a retained diagnostic. The next two stopped when a forced socket close left outbound messages queued. The revised harness reports the gap at shutdown and checks for backpressure and write errors. Across completed runs the shutdown gaps totaled seven messages with lookups and one with the control. The separate complete-range test below drains all submissions.

The [HF 15,899 kernel screen](discovery.csv) used 33,554,432 nonces per arm and header. The columns are block, arm, screened, completed, seconds and tickets/s. The later [parity rerun](hf-15899.csv) uses the same headers. The release pair kernel matched CPU selection over 270,348 screened nonces across four fixtures and matched equality and predecessor checks on all 7,972 eligible tickets. A device test swaps only the TESS weights, checks that the partial Kepler table survives and supplies an incorrect ticket to exercise the audit.

### Recent public weights

The [RPC snapshot](recent/source.json) contains model metadata for both slots from the same block at height 36,529. Each public weight file was checked against its domain-separated BLAKE3 hash. The 4,014 live Kepler and 742 live TESS samples imply roughly 7.70% joint eligibility with both pair tables complete. In a [four-header loopback run](clean.json), the release candidate screened 17,179,869,184 nonces and completed 1,308,696,124 combined tickets at **75.78 MH/s** including setup. All 71 CPU-verified shares and four roll requests arrived. These figures describe a replay of one model pair with synthetic Sky work. The controlled confidence intervals apply only to the two holdouts above.

A separate [20-second replay](recent.jsonl) on the same public weights yielded 1.62 MH/s for the exhaustive control and 76.85 MH/s with pairs. Both recent runs used a share difficulty of 16,777,216.

The [pair kernel](recent.csv) reached 83.59 MH/s warm. An [offline variant](triples.csv) added a complete TESS three-row table and reached 94.48 MH/s. It spent another 40 seconds building 2.04 GiB of entries. The extra work would need roughly six minutes of unchanged TESS weights to break even at those rates. The rates come from separate runs on identical headers. This comparison has no independent confidence gate. A complete Kepler triple table for these weights would require 321 GiB. The release uses pairs only.

## Implementation

With `--combined-pairs`, the pool launcher sets `NEB_COMBINED_PAIRS=1` for the worker. The opt-in path requires the M1 Max selective scanner, the usual ordered datasets, difficulty at least 65,536, at most 6,000 active rows per dataset and estimated joint eligibility of at least 0.5%. These are dispatch heuristics. The performance gate below is a separate statistical test.

Each slot retains its exact empty, singleton and triangular pair digests, including repeated samples. An unchanged model keeps its table across headers. On weight turnover the existing scanner compares packed rows byte for byte and can remap unchanged pairs from the previous table. GPU commands build up to 65,536 additional entries per slot per iteration. Exhaustive mining continues until the two ready prefixes cover an estimated 0.4% of nonces. A complete table for a slot with n live rows takes 32 × n × (n + 1) / 2 bytes.

The [selector](../../../gpu/combined_pairs.metal) runs the Kepler stream first. Each SIMD group reserves space with a single atomic operation, then writes the selected keys, nonces and digest addresses into a shared buffer. This adapts [NVIDIA's warp-aggregated filtering](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/) to Metal. A second encoder in the same command buffer evaluates the TESS stream for those keys. Only a nonce with two available digests contributes to the ticket counter. The [same BLAKE3 finish](../../../gpu/combined.metal) checks the full little-endian target. Each batch holds up to 4,194,304 screened nonces with 160 MiB for compacted records and 16 MiB for the worst-case hit list.

The [worker](../../../../node/crates/neb-gpuminer/src/lib.rs) independently checks each hit on CPU. It selects eligible audit nonces with CPU ChaCha8, checks both sides of the exact target boundary at startup, at table completion and every 64 selective batches, and retries the reservation exhaustively on a fault. Exhaustive APIs retain their original coverage. A selective range intentionally leaves out nonces where either digest is unavailable. The two miners can return different valid shares on the same header.

## Selection and confirmation

The discovery fixture was HF 15,899. For each of eight headers the benchmark rotated all four variants over identical nonce ranges. Bit 0 splits the passes, bit 1 exits after the third live row. All arms must return identical eligible counts and sorted hits. The combined variant advanced to the [worker replay](worker.py).

Each paired block starts two release processes in alternating order. The control uses `bb72e25`. Both receive the same sequence of synthetic headers, the pinned dataset, public weights, a share difficulty of 1,048,576 and local four-thread Sky work. The server supplies another header on each rollover. Elapsed time runs from the first job through process exit after a six-second socket deadline. It includes table preparation, CPU share checks and shutdown. Throughput is completed combined tickets divided by elapsed time. A forced disconnect can strand an outbound message. The data record messages pending at close separately from backpressure and write errors. Earlier rows without that field required zero outstanding messages. Only complete pairs enter the analysis. The two-sided 95% interval uses the mean paired log throughput ratio and Student t with 23 degrees of freedom. Each lower endpoint must exceed +0.5%.

## Replay

Use Python 3.11 or newer from the repository root. Build each release with a separate Cargo target using `cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer --features metal --bin neb-miner-metal`. Set `CONTROL`, `CANDIDATE` and `DATASET` to absolute paths. Run with exclusive GPU access.

```sh
bench=pow/bench/results/2026-12-13-combined-pairs
python3 -B "$bench/worker.py" score "$bench/confirm.jsonl"
dir=$(mktemp -d)
ln -s "$CONTROL" "$dir/stock"
ln -s "$CANDIDATE" "$dir/pair"
for fixture in trained-C rpc-23729; do
  python3 -B "$bench/worker.py" "$dir" "$DATASET" "$dir/$fixture.jsonl" "$fixture" 1 24
done
python3 -B "$bench/worker.py" score "$dir/trained-C.jsonl" "$dir/rpc-23729.jsonl"
```

For the kernel test, supply a fixture directory with `slot-0.bin`, `slot-1.bin` and matching `.hash` files from the [fixture manifest](../2026-12-04-combined-inputs/worker-fixtures.csv). The [example](../../../../node/crates/neb-gpuminer/examples/combined_pairs.rs) checks all eligible nonces in 65,536 draws plus a 2,051-nonce tail ending at the maximum nonce. It tests exact ticket equality and the immediate predecessor using CPU table digests.

```sh
NEB_COMBINED_PAIRS=1 cargo run --locked --release --manifest-path node/Cargo.toml \
  -p neb-gpuminer --features metal --example combined_pairs -- "$DATASET" "$FIXTURE"
```
