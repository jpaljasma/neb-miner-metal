# NEB combined ticket

## 1. Scope

This document changes how the ticket of an attempt is computed on a network with K >= 2 model slots. From an
activation height `H`, an attempt covers every slot, so a block costs the same attempt at every height. It replaces
parts of `spec/shares.md` sections 5.1, 5.4, 11.1, 11.2 and 11.5. The difficulty rule, the block and transaction
formats, the share record, the gradient, the digest and the model step do not change.

The main network sets `H = 30420`. The third test network (`--testnet3`), which has the dataset file of the main
network, sets `H = 200`. The test network of `--testnet` sets no height. The node, the work service, the CPU miner
and the GPU miner read the height from the chain parameter `combined_from`.

From the same height, a block's coinbase names the models of its parent (section 11).

## 2. Reason

A block of height `h` is mined on slot `h mod K` alone, and every slot shares one difficulty. The cost of an attempt
depends on its slot's dataset and model state, so it differs from one height to the next. With one
ticket over every slot, an attempt costs the same at every height.

## 3. The combined ticket

Let `key` be the key of an attempt and `M = (M[0], ..., M[K-1])` a state.

Samples: `u` is the first `64 * K` bytes of `ChaCha8(key)`. Slot `s` reads the 16 words
`u_j = LE32(u[64s + 4j .. 64s + 4j + 3])` and uses the samples `idx_j = floor(u_j * N_s / 2^32)` of its dataset
`D[s]`, which has `N_s` samples. Slot 0 reads the samples of section 5.1.

For an attempt at height `h`, `D[s]` is the dataset of `M(P)[s]`, where `P` is the parent of the block: the dataset of
the last upgrade of slot `s` that applies at height `h` (section 11.7), otherwise dataset `s` of the network file.

Digests: `digest_s` is the digest of the clipped gradient of those 16 samples on `M[s]`: section 5.3 for a
`NMD1` dataset, `spec/nebhash-v2.md` section 4 for a `NMD2` dataset.

The ticket:

```
combined_ticket(M, key) = BLAKE3(digest_0 || digest_1 || ... || digest_(K-1) || key)
```

The input has `32 * K + 32` bytes. The ticket of section 5.4 has an input of 64 bytes, so for K >= 2 the two never
hash the same string.

## 4. Proof of work

A block `B` of height `h >= H`, with parent `P` and header `H_B`, has a valid proof of work when

```
combined_ticket(M(P), BLAKE3(H_B)) <= target(B.bits)
```

A block of height `h < H` follows section 11.1.

## 5. Shares

A share header whose parent is `PP` is an attempt at the height of `P`, which is `h - 1` for a block `B` of height
`h` that lists it. When `h - 1 >= H`, a record `r` is a valid share of the round of `P` when

```
combined_ticket(M(PP), BLAKE3(share header of r)) <= share_target(P.bits)
```

When `h - 1 < H`, section 11.2 applies.

Training does not change. With `t = (h - 1) mod K`, the gradient a share adds to the model step is the clipped
gradient of slot `t`, the one `digest_t` is taken from, computed on `M(PP)[t]`. The step applies the sum to
`M(P)[t]`, and every other slot of `M(B)` equals that of `M(P)`. From height `H`, a share of slot `t >= 1` reads
the samples of section 3, which differ from those of section 5.1.

## 6. Work service and pools

A miner needs the model of every slot and the dataset of every slot for each job of height `h >= H`.

- The node sends one `model` frame per slot, in slot order, immediately before the job and in the same write. The
  first byte of each frame is that slot's dataset index in the network file.
- A miner evaluates a job on the `model` frames it received since the job before it. More than one frame means the
  job uses the combined ticket, and frame `s` is slot `s`.
- A share or a solution is an attempt whose combined ticket meets the share target or the target of the job.
- A node counts one ticket evaluation per slot against the limit of 200 evaluations per second per peer
  (`spec/node.md` section 8.1) when it checks a peer's share record.

Pool protocol (`spec/pool.md`), for a job of height `h >= H`:

- `mining.notify`: the job has the fields `slots` and `weights_hashes` in place of `slot` and `weights_hash`. Both
  are arrays of K values in slot order: `slots[s]` is the dataset index of slot `s` in the network file, the first
  byte of that slot's Model frame, and `weights_hashes[s]` is the weights hash of its model. A job of height `h < H`
  keeps `slot` and `weights_hash`.
- `mining.set_model` does not change. The pool sends it for each hash of `weights_hashes` the session has not
  received. A block changes the model of one slot, so a session still receives one model per block.
- Miner rule 2: the miner evaluates the combined ticket of section 3 on the K models the job names, each on the
  dataset of its `slots` entry. It does not mine a job that names a model or a dataset it does not hold. A miner
  that reads only `slot` and `weights_hash` finds neither in the job and does not mine it.
- Pool rule 1: the pool makes the job from the K Model frames before the Job frame. It checks a submitted attempt
  with the combined ticket, which costs K digests.
- A pool that writes its own coinbase follows section 11.

## 7. Cost

A node evaluates K digests to check one ticket, instead of one. A miner adds the rows of every slot for each
attempt: 8.65 rows with a gradient at block 20638, against 5.59 and 3.06.

## 8. Properties

1. The expected cost of an attempt is the same at every height, for any card, dataset size and model state.
2. There is one hash over all the digests, so an attempt cannot be dropped after the cheaper slot.
3. The samples of two slots come from separate bytes of the keystream.

## 9. Open points

1. An attempt whose samples all have a zero gradient in every slot needs no sum: its digests are constants. This
   is 0.003% of attempts at block 20638, and it grows as the models learn. The same already holds for each slot
   alone.
2. Miner throughput and the time a node takes to check a block are not measured.

## 10. Reference and vectors

On a CUDA device each kernel of the convolutional networks writes the digest of its slot for a range of nonces, and
`pow/gpu/combined_cuda.cu` hashes the digests of the slots with the key. The GPU miner checks every hit with the C
reference, as for one slot.

`vectors/combined-ticket.txt` was built from the Python oracle `pow/oracle/nebhash2_oracle.py`. The C reference
`pow/ref` recomputes it in the tests of `neb-pow`.

The vector network has K = 2: slot 0 on the test dataset of KEP1, slot 1 on the test dataset of RET2
(`spec/nebhash-v2.md` section 8). The file starts with `neb-combined-ticket-vectors 1`.

- `model STATE SLOT ARCH WEIGHTS_HASH RESIDUAL_HASH`. State 0 is the initial state of each slot for the seed
  `BLAKE3("neb-combined-seed" || LE32(slot))`. State 1 is state 0 after one model step of 32 shares of section
  5.4, with the keys `BLAKE3("neb-combined-step" || LE32(slot) || LE32(j))`, `j` = 0..31.
- `ticket STATE J KEY DIGEST_0 DIGEST_1 TICKET IDX_0 IDX_1`, for the key
  `BLAKE3("neb-combined-key" || LE32(state) || LE32(j))`, `j` = 0..7. `IDX_s` lists the 16 samples of slot `s`.

## 11. Commitment to the models

From height `H` on, whatever K is, the coinbase witness of a block of height `h` starts with
`LE32(h) || state_hash(M(P))`: `M(P)` is the state of the parent and `state_hash` is the hash of a state
(`spec/shares.md` section 7). The rest of the witness is free, and the node puts the extranonce there. A block whose
coinbase witness starts with other bytes is invalid. Below `H` the witness is not interpreted (`spec/node.md`
section 5.3).

- The header commits to the coinbase through `body_root`, so a block's proof of work covers the hash of the models
  the block was mined on.
- A client that holds the headers checks the models of a block `P` without replaying the chain. It needs the coinbase
  of a child of `P`, the coinbase's Merkle branch, the child's `tx_count` and `shares_root` (`spec/node.md` section
  4.2) and the weights of each slot. It folds the branch into `body_root`, hashes the weights into the state hash and
  compares. It evaluates no ticket, so it trusts the chain with the most work.
- The state hash is part of the Job frame's `coinbase_prefix`, before the extranonce. A miner builds the coinbase as
  before. A pool that writes its own coinbase adds the 32 bytes after the height.
- A node holds the parent's state when it checks a block's body. The check hashes K weights hashes and compares 36
  bytes.
