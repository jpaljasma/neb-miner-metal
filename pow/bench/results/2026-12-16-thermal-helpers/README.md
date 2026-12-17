# Thermal control for CPU helpers on M1 Max

With triples enabled and Sky off, the adaptive CPU cap passed the +0.25% throughput gate on both public TESS transitions. Each row uses eight matched pairs, alternating execution order, on an exclusive GPU. Rates are geometric means of completed combined tickets per wall second. Intervals use the two-sided 95% Student interval on paired log-rate ratios.

| TESS change | Six helpers, MH/s | Adaptive cap, MH/s | Gain [95% CI] |
|---|---:|---:|---:|
| [24 → 25](gate-25.jsonl) | 119.91 | 122.49 | +2.154% [+0.459%, +3.878%] |
| [42 → 43](gate-43.jsonl) | 115.22 | 117.49 | +1.968% [+0.351%, +3.610%] |

The worker reduced its cap in eight of 16 adaptive visits and reached zero in six. CLTM appeared in 70 of 192 samples on the control and 56 of 192 on the candidate. Thirteen of 16 pairs favored the candidate. All pairs count, including those without an intervention. The machine reported fewer thermal limits later in the experiment and both arms ran faster. Thermal state can carry over between visits. The measured effect includes that variability, and these 24-second visits cannot predict a sustained pool rate or establish a gain on cool hardware.

Each arm completed 112 pair audits. All 32 visits finished without mismatches, fallback, submission backpressure, write errors or outstanding submissions. The experiment used synthetic public jobs on loopback and no pool credentials.

In a separate [ordered replay](turnover.json), the worker applied caps of 4, 2, 0, 2, 4 and 6 over six complete headers after a TESS change. All 2,184 hits matched the fixed six-helper binary in order. Both slots passed exhaustive comparisons on Trained C, RPC 23,729 and HF 15,899. CPU parity covered 65,536 ordinary nonces and 2,051 ending at the maximum nonce. All 36 regular Rust tests, 16 serialized device tests and 142 Python tests passed.

## Thermal policy

The supervisor reads device-wide GPU state every two seconds. Two consecutive samples with increasing CLTM residency lower the CPU cap by two. Five consecutive intervals with fresh NO_CLTM residency and no reported GPU limit restore two. Missing readings and counter resets break both streaks. A stale heartbeat expires after 15 seconds. The worker checks at most once a second, before beginning a new reservation. It finishes the current reservation with the original workers and cursor. A zero cap leaves CPU verification intact.

## Discovery

The [rotated sweep](discovery.jsonl) used public TESS step 9 → 10 with a fixed Kepler model. Each of four blocks replayed identical headers across four caps in a balanced order. The table reports geometric means over 13-second visits with six two-second GPU readings per visit.

| Helper cap | Completed MH/s | Intervals reporting CLTM |
|---:|---:|---:|
| 6 | 82.80 | 10/24 |
| 4 | 81.09 | 14/24 |
| 2 | 86.08 | 11/24 |
| 0 | 87.52 | 0/24 |

These short, heat-sensitive visits motivated testing a cap that can reach zero. They do not establish a ranking on a cool machine. The [six-helper test](../2026-12-16-cpu-assist/README.md) used different jobs and did not measure thermal residency.

## Reproduction

The source starts from `fe0fe100996685277587c68c1ff85dc7334c7e79` with [dense Kepler lookups](../2026-12-16-dense-kepler/README.md) in both arms. The baseline binary starts with SHA-256 `e0c804bb`, the candidate with `801f57c2`. Each raw record holds the full binary and input digests. For a new run, the candidate without a controller also supplies the fixed six-helper path. Use separate release builds for a binary-to-binary comparison.

Generate the public step files in `$D` following the [TESS probe instructions](../2026-12-15-tess-refresh/README.md#reproduce). Set `CONTROL` and `CANDIDATE` to the release executables. On an exclusive M1 Max with Sky off, run these commands from the repository root with Python 3.11 or newer.

```sh
A=pow/bench/results/2026-12-16-thermal-helpers
mkdir "$D/harness"
cp pow/bench/results/2026-12-16-cpu-assist/chosen/{replay,turnover}.py "$D/harness/"
patch -d "$D/harness" -p1 < "$A/replay.patch"
export PYTHONPATH="$D/harness:tools"
python3 -B "$A/bench.py" "$D/discovery" --models "$D" --candidate "$CANDIDATE" --sweep
python3 -B "$A/bench.py" "$D/confirm" --models "$D" --candidate "$CANDIDATE" --control "$CONTROL"
python3 -B "$D/harness/turnover.py" "$CONTROL" "$CANDIDATE" "$D"
python3 -B "$A/bench.py" "$A"
```

The last command scores the archived pairs without accessing a GPU. The per-visit marks record the controller status and approximate GPU watts over nominal two-second intervals. Only completed tickets per wall second determine the gate. Timing covers the first job through shutdown, including cold construction, one TESS change at the third header, subsequent header rolls and CPU verification. The device-wide CLTM signal identifies controller activity. It cannot quantify a clock reduction.
