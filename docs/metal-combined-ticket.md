# Checking the NEB 1.1.0 Metal miner

Mainnet switches to combined tickets at height 30,420. Testnet3 switches at 200. These checks exercise ticket encoding and the worker handoff on either side of activation. Upstream's two-state reference fixture includes KEP1 and RET2. The Apple GPU release targets the mainnet dataset with two KEP1 models. [Activation rules](../spec/combined-ticket.md) · [Upstream tag](https://github.com/SilasEigen/neb/releases/tag/v1.1.0)

From the repository root:

```sh
cargo test --manifest-path node/Cargo.toml --locked -p neb-pow combined_ticket_vectors_replay_bit_exact
cargo test --manifest-path node/Cargo.toml --locked -p neb-chain tests_combined
cargo test --manifest-path node/Cargo.toml --locked -p neb-gpuminer --test combined_worker
python3 -m unittest discover -s tools -p 'test_*.py'
```

On a Mac with an available Metal device, set `NEB_MAINNET_DATASET` to the pinned mainnet dataset file and run:

```sh
cargo test --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal \
  --test metal_combined -- --ignored --test-threads=1
cargo test --manifest-path node/Cargo.toml --locked --release -p neb-gpuminer --features metal \
  --lib -- --ignored --exact metal_scanner::tests::the_same_weights_restore_screening_after_combined_work
```

The device tests check the 96-byte BLAKE3 finish against the CPU reference at exact target equality, just below the target, and at the end of the nonce range. They also compare slot digests against the C reference with swapped dataset order, a changed model and a batch spanning multiple dispatches. The last command checks that a slot returning to single-model work restores its screening path.

On combined jobs, both exhaustive scanners write their digests into shared Metal buffers. The finisher compares all 256 bits of the ticket against the target and returns the qualifying nonces. The worker checks every reported share on the CPU. If Metal cannot initialize or complete the finish, the CPU can finish the same digests. [M1 Max combined-ticket benchmark](../pow/bench/results/2026-12-04-combined-finish/README.md)

One combined batch submits both slot digest commands and the ticket finisher on a single Metal queue, so the host waits once per batch rather than once per dispatch, as the CUDA worker does for its chunk of 65,536 attempts. The status of the commands whose wait was deferred is read at the start of the next batch, before the shared buffers are written again, and any status other than completed still selects the host-input fallback. A submission that failed before waiting is drained before the CPU reads a digest buffer. Ticket fingerprints matched between the host and GPU arms of the replay harness on the `A`, `hf-15899` and `rpc-23163` fixtures, and between the two binaries, over 24 paired blocks. Throughput on this change is not established: two interleaved A/B runs of the replay harness disagreed in sign (+0.2% and −2.0%), each with an interval bracketing zero, and both ran while another GPU workload was resident on the same M1 Max.

On the M1 Max, a localhost work-service replay fed the release binary jobs at 30,419, 30,420, and 30,421. Returned shares in the tested nonce prefixes matched the independent Python oracle for the legacy ticket followed by the combined ticket, including a change to one model. A separate localhost `neb-pool/1` peer reconstructed the coinbase and header from the submitted extranonce, time and nonce and accepted a verified combined share. Both smoke tests completed with zero worker mismatches or fallbacks. Production Suprnova post-activation submissions and device execution on CUDA require separate validation.
