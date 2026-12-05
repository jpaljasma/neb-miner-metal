# Kepler 64-anchor Metal test fixtures

The packed weights come from replaying canonical mainnet Kepler share lists from genesis. The replay matched published checkpoint weight hashes at heights 23,163, 23,729, and 23,761. The headers are the public 80-byte headers of the next block after each model state. The filenames use the model state height.

| Fixture | Model height | Header height | Live Kepler rows | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `23759.weights` | 23,759 | | 5,466 | `f5208ab3b215e551c2f3062db0d26a47c558083a8a8c83d1b97b0d76fd36c47e` |
| `23759.header` | | 23,760 | | `8ee0eea7614e2d22f8ad2f7a6d2c457e2e988f7c533012ab4f0cf306198dc0d5` |
| `23757.weights` | 23,757 | | 5,464 | `eb4e54650f10abfc1a175ca3d1ff4b9e913460ce5136d8a8e11d07d810dd8b41` |
| `23757.header` | | 23,758 | | `4f50e2bf147860167fbc25c06226025fcb89ec45995e3d33168c6037c68b7d45` |

Run the [device test](../../../src/metal_anchor_device_test.rs) on an M1 Max. Use the network dataset pinned in the [mainnet specification](../../../../../../docs/mainnet.md). The test fills the pair table before scanning the final 4,194,304 nonces through `u32::MAX`. It checks inclusive targets and predecessors on three-live-row tickets, including a repeated partner. It compares entire hit lists with the CPU oracle, rolls the header and model independently, and forces a GPU partition overflow to check the stock pair retry.

```sh
cd node
NEB_MAINNET_DATASET=/absolute/path/to/neb-datasets.bin \
  cargo test --release -p neb-gpuminer --features metal --lib \
  kepler_anchor_screen_preserves_exact_hits_and_job_state -- --ignored --nocapture
```

## Reproduce the CPU reference

From the repository root, build the [standalone oracle](oracle.c) using the consensus C reference. Each run emits the nonce, live draw count, and full CPU ticket in little-endian hexadecimal for every eligible nonce. The reference recomputes full tickets and selects anchors from the C gradients.

```sh
fixture=node/crates/neb-gpuminer/tests/fixtures/kepler-anchor
dataset=/absolute/path/to/neb-datasets.bin
scratch=$(mktemp -d)
cc -O3 -Wall -Wextra -Werror -I pow/ref "$fixture/oracle.c" \
  pow/ref/nebhash2.c pow/ref/shares.c pow/ref/blake3_min.c pow/ref/chacha8.c \
  -o "$scratch/oracle"
"$scratch/oracle" "$dataset" "$fixture/23759.weights" "$fixture/23759.header" > "$scratch/original.tsv"
"$scratch/oracle" "$dataset" "$fixture/23759.weights" "$fixture/23757.header" > "$scratch/header-roll.tsv"
"$scratch/oracle" "$dataset" "$fixture/23757.weights" "$fixture/23757.header" > "$scratch/model-roll.tsv"
```

The [device test](../../../src/metal_anchor_device_test.rs) records each witness nonce and the expected eligible count, admitted count, and BLAKE3 hash of sorted four-byte little-endian hit nonces. To reconstruct those values from an oracle run, use the corresponding output and witness nonce. For the original fixture, the witness is 4,294,952,160.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=pow/oracle python3 - "$scratch/original.tsv" 4294952160 <<'PY'
import sys
from pathlib import Path
from blake3_full import blake3_full

def little_endian(ticket):
    return int.from_bytes(bytes.fromhex(ticket), "little")

rows = [(int(nonce), int(draws), little_endian(ticket))
        for line in Path(sys.argv[1]).read_text().splitlines()
        for nonce, draws, ticket in [line.split()]]
target = next(ticket for nonce, draws, ticket in rows if nonce == int(sys.argv[2]) and draws == 3)
for max_draws in (2, 3):
    eligible = [(nonce, ticket) for nonce, draws, ticket in rows if draws <= max_draws]
    hits = sorted(nonce for nonce, ticket in eligible if ticket <= target)
    digest = blake3_full(b"".join(nonce.to_bytes(4, "little") for nonce in hits))
    print(max_draws, len(eligible), len(hits), digest.hex())
PY
```
