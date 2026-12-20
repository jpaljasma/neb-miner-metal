# Delayed TESS minimum and triple construction on M1 Max

The release candidate won 16 of 16 paired loopback comparisons against `a0ae6a48e08d638e6410791863e3ea100b342f15`. Both lower confidence bounds exceeded +0.20% for the complete visit. The benefit was smaller after the first 15 seconds.

| Kepler fixture | Release MH/s | Candidate MH/s | Paired gain and 95% interval | Gain after 15 s |
|---|---:|---:|---:|---:|
| RPC 23,729 | 74.645 | 74.894 | +0.334% [+0.271%, +0.398%] | +0.170% |
| HF 15,899 | 61.615 | 61.838 | +0.363% [+0.285%, +0.440%] | +0.086% |

These synthetic visits include startup from the first job, a TESS change after two headers, header rolls and shutdown. Neither late interval cleared the gate. Long-lived models and live pool rates may differ.

## What changed

In the dedicated triple shader, live ranks carry bit 15. Interpreting them as signed shorts keeps their order and places idle zero after every live rank. Record one minimum per four draws. Combine those four values only for an admitted triple, then recover the unsigned rank. Widen before summing. Keep repeated draws and the existing published-prefix check.

The builder now publishes up to 1,048,576 entries per construction or refresh slice, twice the previous size. A larger slice can take longer to retire when a job changes. Allocation limits and the exact-remap slice are unchanged. Easier Kepler models still use the production pair path.

## Replay and selection

[All 92 measured visits](visits.csv) use public Kepler fixtures, synthetic headers, automatic thermal helpers, triples, the bitmap option and four Sky threads. Each discovery block ran once in each order with separate seeds and a 22-second deadline. All visits sharing a fixture and seed use the same job stream. Each stage has its own arm codes.

- **Rank** used TESS steps 9 to 10, RPC seeds 88–89 and HF seeds 98–99. All eight candidates delayed the TESS minimum. Bit 1 retained all draws until the triple branch instead of four local minima. Bit 2 delayed the Kepler maximum. Bit 4 enabled experimental Kepler bitmap recovery. No arm beat stock on both fixtures. The grouped minimum alone gained 0.27% and 0.40% after 15 seconds.
- **Slice** kept the release Kepler path and tested TESS steps 9 to 10 with RPC seeds 132–133 and HF seeds 142–143. Stock and arm 1 used 524,288 entries, 2 and 3 used 262,144, and 4 and 5 used 1,048,576. Odd arms delayed the minimum. Arm 5 led both fixtures at +1.03% and +0.45%. Half-size slices lost on both.
- **Hold** compared a build of arm 5 without experiment switches against stock. Run eight new 45-second pairs per fixture, alternating which binary runs first. RPC uses TESS steps 24 to 25 and seeds 150–157. HF uses 42 to 43 and seeds 160–167. Divide completed tickets by elapsed wall seconds. For each pair take the natural log of candidate rate divided by release rate. Report geometric means and exponentiate the mean log ratio plus or minus 2.364624 times its sample standard error. Keep every complete clean pair. The runner retried GPU interruptions on identical inputs.

The holdouts completed 239 versus 240 Sky batches on RPC and 236 versus 234 on HF. Pairs with equal Sky counts gained 0.317% (seven pairs) and 0.393% (four pairs). No CLTM appeared in 704 holdout samples. The CPU oracle checked 1,639 received hits. One candidate submission was still unwritten at the timed close on RPC seed 150, as was one rank discovery submission on HF seed 98. Neither reported backpressure or a write error. The separate ordered replay drained all submissions and matched 2,184 hits on six full headers.

All 36 regular and 16 device tests passed. Both slots passed `exhaustive-dense SLOT 4 6 2147483648` on Trained C, RPC and HF. The pair example matched the CPU on ordinary and end-of-range windows.

| Binary | SHA-256 |
|---|---|
| Production | `99d2821f9ba02f9cb4af84a24bbf8ae45a133560b0389bf1e3832ceedc50ead0` |
| Rank discovery | `b9aa5925d5358155f05955b9e31f14f771d41b804f8ecd570b14a9eec4e3abe4` |
| Slice discovery | `c8941edfdb528bedd7a96b537ae658ae94b1cfaf8db099066c1ea267289c0140` |
| Confirmation | `da2d439a3072bdc26cebf0e35daa2b82e8503299fb83bdebc9ef3cc72635611e` |
