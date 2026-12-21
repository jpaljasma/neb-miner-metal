# Direct Kepler anchor recovery on M1 Max

On RPC 23,729, direct recovery completed 4.770% more tickets per second than cached recovery once the tables were ready. It also avoided a 363,054,912-byte residual table. Recent has only 4,014 live rows, so the worker still uses ordinary scanning there. The replay forced both recovery variants on Recent to compare their cost.

| Kepler model | Cached MH/s | Direct MH/s | Change (two-sided 90% CI) | Residual bytes avoided |
|---|---:|---:|---:|---:|
| RPC 23,729 | 83.941 | 87.945 | +4.770% (+4.681% to +4.860%) | 363,054,912 |
| Recent (forced) | 157.498 | 158.029 | +0.337% (+0.255% to +0.420%) | 257,987,840 |

These are warm GPU scans, not whole-worker or pool rates. They exclude setup, model changes, CPU helpers and Sky. The replay compiled the cached pipeline ahead of time and the direct pipeline during its first setup, so setup times are not comparable.

## Replay

The [raw visits](visits.csv) came from an experimental build based on `c08a57dbe1371d3058e0965dfbc20dff51fb5e3d` (test executable SHA-256 `c214bea984aaa1c10e5b46063f2330b154a61a577f8265359678af539199f206`). The release change omits unrelated profiling and compaction experiments. Run the comparison from the repository root with the GPU idle and `NEB_MAINNET_DATASET` pointing to the dataset:

```sh
NEB_COMBINED_PAIRS=1 NEB_ANCHOR_SEED=a7dda5ebf988c7b1968052178b4ebb42 \
  cargo test --locked --release --manifest-path node/Cargo.toml -p neb-gpuminer \
  --features metal --lib direct_anchor_replay -- --ignored --nocapture --test-threads=1
```

Both fixtures use Recent TESS. Drop warm-up block 0. Each of the 32 remaining blocks alternates which arm runs first and uses the same header for both arms. The replay checks ordered hits and completed counts. Compute MH/s as `1000 * completed / wall_ns` and report the geometric mean per arm. For each fixture, take the natural log of each direct/cached rate ratio. Apply `expm1` to the mean and to the mean plus or minus 1.695519 standard errors. Both lower bounds exceed the +0.15% warm-scan threshold.
