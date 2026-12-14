# Combined Metal startup and share verification

The M1 Max control was the release build at `34f9e3a`. The candidate builds larger pair slices, checks for replacement work after each slice and waits for a useful intersection of the two tables before reserving a range. Models outside the lookup domain still use the exhaustive worker. The dedicated scanner uses the Metal rotate intrinsic and allows all TESS rank loads to proceed before testing eligibility. The builder unrolls the convolution and hidden lookup loops and skips a shuffle when no hidden output needs a dense sum.

One extra CPU thread checks the TESS digest while the worker checks Kepler. Both use the C reference on the same job and nonce. The worker waits for both results before checking the target. Thread or channel failure falls back to serial verification.

## Matched worker replay

Each row contains all 24 alternating pairs, including setup, verification, extranonce rolls and shutdown. Throughput is the geometric mean of completed two-slot tickets per wall second. Each interval uses a two-sided paired Student t interval on log rate ratios with 23 degrees of freedom. All three lower bounds exceed +0.5%.

| Public fixture | Visit | Control MH/s | Candidate MH/s | Gain (95% CI) | Pairs won | Unsent at forced close, control / candidate |
|---|---:|---:|---:|---:|---:|---:|
| [Trained C](gate-trained-C.jsonl) | 6 s | 12.813 | 13.329 | +4.03% (+2.60% to +5.48%) | 23 | 2 / 1 |
| [RPC 23,729](gate-rpc-23729.jsonl) | 6 s | 37.878 | 39.135 | +3.32% (+2.28% to +4.36%) | 21 | 8 / 5 |
| [Block 36,529](gate-recent.jsonl) | 20 s | 103.799 | 111.453 | +7.37% (+6.50% to +8.26%) | 24 | 46 / 38 |

Grouping consecutive opposite-order pairs into 12 blocks gave lower bounds of +2.10%, +1.94% and +6.14%. The first two fixtures exceed the TESS triple limit. Both arms finished the triple table on all completed visits to the third fixture. The local four-thread Sky server completed 4,253 control and 4,248 candidate batches.

An initial control visit on block index 6 of the third fixture stopped at the harness's submission-queue sample assertion. Its final pressure, mismatch, fallback and write-error checks passed. That visit had no matched candidate. The replay preserved the six completed pairs and resumed at the same header and order after checking the binary and packet hashes. All completed pairs passed the unmodified replay checks. The forced-close counts above include messages still queued when the harness ended a visit.

The short visits include a high synthetic share load and a fresh table build every time. Their relative gains cannot be applied directly to a live pool rate. The replay has no upstream pool and cannot measure stales.

## Three-minute diagnostic

At synthetic share difficulty 2³¹ on the same public model and header stream, both workers returned 15 shares and closed with empty queues. The [candidate](sustained.jsonl) ran first, followed by the [control](sustained-control.jsonl). Warm rates use the first and last periodic samples after the tables became ready.

| Worker | Full visit MH/s | Warm MH/s | Tables ready | Header rolls | Synthetic Sky batches |
|---|---:|---:|---:|---:|---:|
| Control | 144.83 | 148.35 | 4.58 s | 65 | 1,005 |
| Candidate | 145.90 | 149.47 | 4.50 s | 66 | 1,002 |

The observed full-visit difference was +0.74%. One pair cannot establish the 95% improvement gate for sustained throughput. The candidate missed 175 MH/s. Its warm pass completed 9.23% of 1.619 billion screens per second. At that eligibility it would need 1.896 billion screens per second to reach the target.

## Correctness and discovery

On two complete headers after the triple table was ready, the candidate and control returned the [same ordered nonces](headers.json) for all 372 and 366 hits. The replay used the recent fixture, discovery seed 155, jobs 4 and 5 and a share difficulty of 2²⁰. The digests in that file are SHA-256 over consecutive little-endian 32-bit nonces. CPU comparisons covered 65,536 nonces and a 2,051-nonce range ending at the maximum nonce. Exhaustive comparisons covered both slots on HF 15,899, Trained C and RPC 23,729.

Both discovery screens used 16 rotated headers after warmup block zero. Columns are block, mask, screened, completed, seconds and MH/s. All masks returned identical counts and ordered hits within each block.

- [Screen 1](test1.csv) varied Kepler width 128 or 1,024 (bit 0), threadgroup rank staging (bit 1), testing TESS eligibility after all loads (bit 2) and a separate high-word hash comparison (bit 3). Staging at width 128 cost about 75% of throughput.
- [Screen 2](test2.csv) varied width 128 or 64 (bit 0), materializing nonce keys in a separate pass (bit 1), delaying the TESS test (bit 2) and native rotate (bit 3). The separate key pass cost about 29%. Mask 12 reached 154.61 MH/s versus 151.79 for the control with prepared tables.
- [Pilot](pilot1.jsonl) varied concurrent CPU verification (bit 0), waiting for a useful prefix (bit 1), 1,048,576-entry pair slices (bit 2), delaying the TESS test (bit 3) and builder loop changes (bit 4). All discovery visits were excluded from confirmation.

## Reproduction

Use an exclusive M1 Max and Python 3.11 or newer. Run from the repository root with `DATASET` pointing to the pinned mainnet file. Set `CONTROL` and `CANDIDATE` to separate release binaries built with `cargo build --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer --features metal --bin neb-miner-metal`. The raw files include both SHA-256 hashes.

```sh
bench=pow/bench/results/2026-12-13-kepler-batches
results=pow/bench/results/2026-12-13-combined-verification
python3 -B "$bench/replay.py" score "$results"/gate-*.jsonl
out=$(mktemp -d)
for f in rpc-23729 trained-C recent; do
  python3 -B "$bench/replay.py" "$out/gate-$f.jsonl" "$CONTROL" "$CANDIDATE" "$DATASET" "$f"
done
python3 -B "$bench/replay.py" score "$out"/gate-*.jsonl
python3 -B "$results/long.py" "$CANDIDATE" "$DATASET" "$out/sustained.jsonl"
python3 -B "$results/long.py" "$CONTROL" "$DATASET" "$out/sustained-control.jsonl"
```
