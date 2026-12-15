# Reusing the hidden layer when TESS weights change

A TESS triple digest is the sum of eight-word contributions from independent layers. If the three rows still have identical hidden errors and inputs (bytes 2800 through 3599), their hidden contribution is unchanged. Read the previous digest, subtract the previous convolution and final contributions, and add the new ones. Clip and salt each weight **before** subtraction. Use wrapping unsigned arithmetic, including for repeated ranks.

The previous table must be complete. Sort the exact prefix by old rank, then sort the hidden-only matches in the tail. Only the exact prefix has valid pair remaps. Sort each old triple before indexing the old table. A completed command and CPU audit precede publication at the refresh boundary. The old table and the snapshot can then be released before allocating hidden-pair scratch for the remaining triples.

The snapshot copies 2,834 outer-layer bytes and one previous rank per covered row. It uses the existing aligned 3,648-byte stride, at most 3.5625 MiB. Two full generations can still coexist. A directly reusable allocation takes precedence. Incomplete old tables keep the existing completed-prefix behavior. The experiment requires more than 10% additional triple coverage and at most 1,024 live rows. This threshold limits exposure to setup costs. It is a heuristic.

## Workload

[The probe](tess_overlap.rs) loads the [public TESS weights](../2026-12-13-combined-pairs/recent/slot-1.bin), seeds synthetic residuals deterministically and runs 48 training steps with 16 keys each. Of 45 packed-weight changes, the median fractions of new live rows matching the complete row and the hidden layer were 61.85% and 84.18%. The mean additional eligible fraction of triples was 18.49 percentage points. For n rows the entry count is n(n+1)(n+2)/6. Coverage exceeded the additional 10% threshold on 28 changes.

The [CSV](overlap.csv) columns give step, changed weight bytes, live rows, previously live among those rows, exact row matches, convolution matches, hidden matches, hidden input matches, hidden error matches, final matches, layer 1 matches, layer 2 matches, mean active hidden outputs and two exploratory per-output pair fractions (matching including zeros and matching nonzero, with replacement). Step zero initializes the comparison. This synthetic trajectory does not estimate the pool's model distribution.

The [pilot](pilot.jsonl) changed models at step 10 after three complete headers, with 17 seconds per visit. The initial prototype reduced the second table interval from 2.83 s to 2.09 s. The confirmation build additionally prefers an existing in-place prefix and drops its complete predecessor at the refresh boundary.

## Checks

The control is revision `b51f43572daafc1c8f36090965f85a371d88fba0`. The release SHA-256 prefixes are `639208f5` (control), `528850a5` (pilot) and `be1a1239` (confirmation). [Release tests](results.log) covered the library, combined worker and Metal combined suites with 30 regular and 13 serialized device tests. Both slots passed exhaustive comparisons on Trained C, RPC 23,729 and HF 15,899. CPU checks included 65,536 ordinary nonces and 2,051 ending at the maximum nonce. The device turnover test checked 764 exact, 142 refreshed and 93 rebuilt triple selections against independent CPU evaluation. [Headers 7 and 8](changed.json) after the step 10 transition matched all 371 and 357 submitted nonces in order at difficulty 2²⁰. Both queues drained.

## Qualification

Each [visit](replay.py) starts a fresh triple-enabled worker with four synthetic Sky threads. The timer starts at the first job after the handshake and includes cold setup, two full nonce ranges, a change of TESS weights at the third header, further header rolls, CPU verification and shutdown. Kepler stays fixed. Run 14 seconds at difficulty 2²⁶ on loopback. The second table interval runs from the changed cache announcement to full publication. Only completed combined tickets per wall second determine the gate.

Use steps 17, 34 and 44 in order with 24 distinct paired header sequences each. Alternate order, keep all pairs and stop at the first failure. The lower endpoint of the two-sided 95% Student interval on paired log-rate changes must exceed +0.5% on each transition. Rates are geometric means. The tests concentrate on changes eligible for partial reuse. Gains dilute over longer periods with a stable model.

| Change | Extra triples refreshed | MH/s before → after | Throughput change (95% CI) | Seconds to rebuild before → after | Sky batches before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| [16 → 17](gate-17.jsonl) | 15,493,105 | 99.644 → 104.180 | +4.552% (+3.193% to +5.929%) | 1.167 → 0.775 | 1,808 → 1,838 |
| [33 → 34](gate-34.jsonl) | 21,667,475 | 92.384 → 98.380 | +6.490% (+5.851% to +7.134%) | 2.613 → 2.077 | 1,858 → 1,867 |
| [43 → 44](gate-44.jsonl) | 35,438,480 | 69.104 → 79.462 | +14.989% (+14.703% to +15.276%) | 3.786 → 2.889 | 1,870 → 1,841 |

All 72 pairs passed the replay checks. Each candidate visit reported one completed hidden refresh. Each arm passed 504 pair audits with zero mismatches, fallbacks, submission errors or queue pressure. Closing the timed loopback socket left three unsent submissions on the control and one on the candidate across all visits. These counts do not measure pool stales. Power and steady-state live throughput were not measured in this experiment.

## Reproduce

Run from the repository root on an exclusive M1 Max with Python 3.11 or newer. The scripts use loopback and leave any live supervisor alone. Use a separate offline build directory. Set `CONTROL` and `CANDIDATE` to the absolute paths of the two release executables. Build each from its own source tree with `cargo build --manifest-path node/Cargo.toml --locked --offline --release -p neb-gpuminer --features metal --bin neb-miner-metal` and separate `CARGO_TARGET_DIR` values.

Generate the public inputs in a scratch copy of the control. The dataset stays local.

```sh
set -eu
A=pow/bench/results/2026-12-15-tess-refresh
D=$(mktemp -d)
mkdir "$D/control"
git archive b51f43572daafc1c8f36090965f85a371d88fba0 | tar -x -C "$D/control"
cp "$A/tess_overlap.rs" "$D/control/node/crates/neb-gpuminer/examples/"
CARGO_TARGET_DIR="$D/probe" cargo run --manifest-path "$D/control/node/Cargo.toml" \
  --offline --locked --release -p neb-gpuminer --features metal --example tess_overlap -- \
  build/neb-datasets.bin pow/bench/results/2026-12-13-combined-pairs/recent/slot-1.bin "$D" > "$D/overlap.csv"
cmp "$A/overlap.csv" "$D/overlap.csv"

python3 -B "$A/turnover.py" "$CONTROL" "$CANDIDATE" "$D"
for step in 17 34 44; do
  python3 -B "$A/replay.py" "$D/gate-$step.jsonl" "$D" \
    "$CONTROL" "$CANDIDATE" build/neb-datasets.bin "$step" 24 14
  python3 -B "$A/score.py" "$D/gate-$step.jsonl"
done
python3 -B "$A/score.py" "$D"/gate-*.jsonl
```

To score the archived visits alone, run `python3 -B pow/bench/results/2026-12-15-tess-refresh/score.py pow/bench/results/2026-12-15-tess-refresh/gate-*.jsonl`.
