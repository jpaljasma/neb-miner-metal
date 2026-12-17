# Dense Kepler pair lookups on M1 Max

## Whole-worker holdouts

The dense lookup change passed the +0.25% gate against both the six-helper release and the GPU-only build. Each lower bound is from a two-sided 95% Student interval on eight paired log throughput ratios. The candidate won every pair. All three binaries used triples with Sky off on an exclusive GPU.

| Kepler live rows after turnover | Main MH/s | GPU-only MH/s | Candidate MH/s | Gain over main [95% CI] | Gain over GPU-only [95% CI] |
|---|---:|---:|---:|---:|---:|
| [6,209](gate-k82-6209.jsonl) | 39.556 | 39.642 | 43.583 | +10.182% [9.677, 10.689] | +9.943% [9.463, 10.425] |
| [6,483](gate-k27-6483.jsonl) | 39.624 | 39.630 | 41.696 | +5.229% [4.845, 5.614] | +5.213% [4.929, 5.498] |

Each ten-second loopback visit started with the public Recent model, rolled into a fresh dense Kepler model after the first complete header and retained TESS. Rates are geometric means of completed tickets divided by elapsed wall time, including table construction, model turnover and shutdown. The three builds ran in balanced orders within each block on identical jobs. These deliberately frequent transitions do not predict a live pool average or peak. Models above 6,500 rows remain outside this optimization.

All 48 visits finished with zero mismatches, fallbacks, write errors, backpressure or pending submissions. The candidate completed 96 pair audits. Each baseline completed 64. All 35 regular tests and 16 serialized device tests passed. Both slots passed exhaustive parity on Trained C, RPC 23,729 and HF 15,899. The new device test compared CPU eligibility and ordered hits over 65,539 nonces ending at the maximum on each side of a dense-to-ordinary switch. [Two complete headers](turnover.json) after a separate TESS transition matched the original worker on 404 and 368 ordered hits.

## Selection

The worker previously left the paired scanner whenever either model exceeded 6,000 live rows or the estimated joint probability of at most two live draws per slot fell below 0.5%. The dense path admits 6,001–6,500 live Kepler rows on a 13,404-row dataset in triples mode on M1 Max. It requires 1–1,024 live TESS rows and a joint estimate of at least 0.2%. This estimate omits extra tickets from TESS triples. Other models retain their previous policy.

The dense worker starts scanning at 0.18% estimated coverage of the current pair prefixes. The threshold must be lower than the admission threshold so the builder can finish. The audit searches up to 16,384 nonces for one eligible ticket and still tests equality and its predecessor against the CPU. The GPU checks the published prefix on every lookup. Both the CPU helper and the GPU continue to count repeated draws.

At 6,500 live rows, the complete table has 21,128,250 entries of 32 bytes each, about 645 MiB. This is about 95 MiB above the previous maximum and fits the existing 1 GiB per-table budget. A model change can temporarily retain the old allocation. Remaps check the old published prefix. The extra rows do not enter the separate Kepler residual algorithm, whose 6,000-row guard stays in place.

## Eight-way discovery

The [grid](factorial.jsonl) used public Recent weights and a variant with 6,224 live Kepler rows. Only the last 32 packed Kepler bytes changed. [The experiment](experiment.py) specifies the three XOR masks and regenerates every job digest. Each of four blocks per model used a fresh header sequence, rotated and reversed arm order, six seconds per visit, no Sky and an exclusive GPU. Values are geometric means of completed tickets per wall second from the first job through shutdown. Cold table construction takes a large share of these short visits.

| Arm | Wider eligibility | Adaptive CPU | Diagonal screening | Recent MH/s | Dense MH/s |
|---:|:---:|:---:|:---:|---:|---:|
| 0 | | | | 80.834 | 1.875 |
| 1 | yes | | | 80.326 | 4.957 |
| 2 | | yes | | 82.526 | 1.867 |
| 3 | yes | yes | | 80.919 | 5.072 |
| 4 | | | yes | 81.311 | 1.874 |
| 5 | yes | | yes | 82.114 | 5.034 |
| 6 | | yes | yes | 81.495 | 1.857 |
| 7 | yes | yes | yes | 82.888 | 5.077 |

The discovery eligibility arm used a broader 6,656-row cap. Confirmation narrows it to 6,500 and keeps the old policy for ordinary Kepler models. The CPU arm compared GPU-only and six-helper reservations in two balanced four-visit blocks. It switched on above a 0.25% measured benefit and rechecked after 160 eligible reservations. That scheduling rule was exploratory. The diagonal arm specialized the row multiplier, reordered the final ChaCha draws and changed early exits. It preserved all repeated draws.

The following effects average paired log ratios within each block. Dense CPU and screening comparisons use only the arms with wider eligibility because the others never reached the paired path. Intervals are exploratory two-sided 95% Student intervals over four blocks.

| Change | Recent | Dense |
|---|---:|---:|
| Wider eligibility | +0.020% [−1.440, +1.502] | +169.483% [+165.593, +173.431] |
| Adaptive CPU | +0.998% [+0.494, +1.505] | +1.588% [−0.604, +3.828] |
| Diagonal screening | +0.989% [−0.728, +2.735] | +0.827% [−0.930, +2.615] |

The adaptive policy selected helpers on 13 of 16 ordinary visits and all eight eligible dense visits. Its comparison against GPU-only leaves its benefit over the shipping six-helper policy unresolved. The release candidate changes eligibility alone and keeps the existing helpers and shader. Three submissions were queued at forced shutdown across 64 discovery visits. The loopback harness rejects mismatches, fallback, in-run submission pressure, write errors and Sky activity.

An earlier pilot required exactly 16 chunks per CPU probe. The audit schedule left fewer chunks and the tuner never completed. The pilot was interrupted and excluded. Discovery restarted with a new binary and seed, required at least eight complete chunks, normalized time per nonce and checked that the tuner completed on every applicable visit.

## Reproduction

Use the repository root, Python 3.11 or later, an exclusive M1 Max and the [pinned dataset](../2026-12-15-invminer/README.md#reproduction). The scripts use loopback and never pause a live worker. Set `DATASET` to the absolute dataset path. Start from revision `fe0fe100996685277587c68c1ff85dc7334c7e79` for the three controls. Apply [discovery.patch](discovery.patch) and [gpu-only.patch](gpu-only.patch) separately to clean snapshots. Build the release candidate from the source accompanying this report. Give each build its own Cargo target directory.

```sh
cargo build --manifest-path node/Cargo.toml --locked --offline --release \
  -p neb-gpuminer --features metal --bin neb-miner-metal
```

Set `GRID`, `MAIN`, `CANDIDATE` and `GPU` to the four release executables. The GPU comparison uses the default mode of the crossover build with its epoch unset. The patched driver allows exhaustive visits and records CPU decisions. Use a new output directory for each replay.

```sh
A=pow/bench/results/2026-12-16-dense-kepler
OUT=$(mktemp -d)
cp "$A/../2026-12-16-cpu-assist/chosen/replay.py" "$OUT/replay.py"
patch -d "$OUT" -p1 < "$A/replay.patch"
python3 -B "$A/experiment.py" --out "$OUT" --dataset "$DATASET" --replay "$OUT/replay.py" "$GRID"
python3 -B "$A/experiment.py" --out "$OUT" --dataset "$DATASET" --replay "$OUT/replay.py" "$MAIN" "$CANDIDATE" "$GPU"
python3 -B "$A/experiment.py"
```

The last command checks archived measurements without running the miner. For the [ordered turnover comparison](turnover.json), follow the [six-helper instructions](../2026-12-16-cpu-assist/README.md#reproduction) with the patched replay driver and the same public TESS training steps.
