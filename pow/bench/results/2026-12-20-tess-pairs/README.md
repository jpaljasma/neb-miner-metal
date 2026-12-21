# Faster TESS refreshes on M1 Max

Lowering the sparse refresh cutoff from 20 million to 15 million entries and loading eight weights per pair improved throughput in all 16 paired replays against `7a4b30a`. Both changes apply in triple mode. The worker spent about 20% less time updating the TESS table. Throughput after the update stayed within measurement noise.

| Kepler fixture and TESS steps | Refreshed entries | Refresh time | Release MH/s | Candidate MH/s | Gain and two-sided 95% CI |
|---|---:|---:|---:|---:|---:|
| Light 26 → 27 | 17,640,480 | 831 → 658 ms | 165.046 | 166.773 | +1.047% [+0.859%, +1.234%] |
| Recent 44 → 45 | 19,133,659 | 973 → 781 ms | 126.980 | 128.602 | +1.277% [+1.070%, +1.485%] |

Both workloads exercise the newly eligible range. Refresh time runs from the second cache announcement until the table is ready. Starting at the first ticket sample after that point, the throughput changes were −0.007% [−0.311%, +0.299%] and −0.028% [−0.388%, +0.334%]. Live gains depend on how often qualifying models change.

## Selection and replay

[All 68 scored visits](visits.csv) used synthetic loopback jobs, triples, the bitmap option, automatic thermal helpers and four Sky threads. Both Kepler fixtures used the ordinary scan. Fans ran near maximum for both builds. No holdout sample reported throttling.

Discovery used 16-second visits on Light 16 → 17 and Recent 21 → 22. Each block included the release and three or four variants. The second pass reversed the order. Arm numbers combine these bits.

- 1 lowers the [sparse refresh cutoff](../2026-12-15-sparse-refresh/README.md) to 15 million entries beyond the exact prefix.
- 2 extends [eight-weight loads](../2026-12-15-tess-fold/README.md) to pairs. The shader widens signed shorts before adding and reads the third row only for triples.
- 4 splits the Kepler rank reduction and binds fewer buffers on the first pass.

Arm 3 led both fixtures at +1.63% and +1.49%. Arm 1 alone gained +1.35% and +1.16%. Only arm 3 advanced, so the holdouts cannot isolate the contribution of wider loads. Five interrupted discovery blocks restarted with the same inputs. One release submission remained unwritten at the discovery deadline.

Each holdout used eight fresh paired seeds, alternating which binary ran first. Each 20-second visit included startup, a TESS switch after two complete headers, further rolls and shutdown. The CSV preserves visit order within each seed. [Recent](../2026-12-13-combined-pairs/recent/slot-0.bin) supplies the Kepler weights. For Light, XOR its final 32 bytes with `0000000000030000000000001000003007010020720f03000000000001605007`. The [TESS training probe](../2026-12-15-tess-refresh/README.md#reproduce) supplies the step weights.

Run `python3 score.py` here to recompute the geometric means and paired intervals. Divide completed tickets by wall seconds. For each fixture, exponentiate the mean paired log rate ratio plus or minus 2.364624 times its standard error. The lower bound must exceed +0.15% on each fixture.

The CPU verified 1,443 holdout submissions. All writes completed. Sky finished 98 versus 97 batches on Light and 95 versus 91 on Recent. All 36 regular and 16 serialized device tests passed. Both slots matched on Trained C, RPC and HF. The CPU checks included 2,051 nonces ending at the maximum nonce. Both releases returned the same 2,201 ordered hits over six full headers.

| Binary | SHA-256 |
|---|---|
| Release | `e64448a30059f147a1bd084f175409038e4ad9b4d94c82dbb5a21a09827ff6ca` |
| Arm 3 | `30cf87ff5c814d6e77eba3af18cf35b51efccdf031cb7f2d887eb91e7bf095b7` |
