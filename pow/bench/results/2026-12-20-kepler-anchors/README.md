# Kepler anchors with complete TESS triples on M1 Max

Finishing ordinary tickets and recovered triples in separate indirect dispatches won all 16 matched comparisons against release `c714a7bf12f6eff0072499352dfecda83559edbe`. These are synthetic worker results with automatic thermal helpers and four Sky threads.

| Kepler fixture | Live rows | Eligible, stock → trial | Stock MH/s | Trial MH/s | Change and two-sided 95% CI |
|---|---:|---:|---:|---:|---:|
| RPC 23,729 | 4,762 | 3.721% → 4.535% | 70.675 | 74.021 | +4.735% [+3.292%, +6.199%] |
| HF 15,899 | 4,897 | 3.061% → 3.568% | 58.320 | 61.037 | +4.659% [+3.524%, +5.807%] |

The worker screened fewer nonces per second on both fixtures. The extra tickets per nonce more than covered that cost. Gains after the first sample at or beyond 15 seconds were 4.76% and 4.31%. The controller saw thermal control in 202 stock and 110 trial samples. Stock completed 436 Sky batches and the candidate completed 434. The results include these differences and measure the whole worker. Live gains depend on the model mix.

## Selection

With `--combined-triples --kepler-bitmap`, the worker waits for complete tables. Intermediate recovery requires 4,096–5,035 Kepler rows, at least 5% zero-convolution rows and at least 15% projected gain. Each admitted triple must include a zero-convolution row and have no hidden output with three contributing rows. Recompute the final layer and retain the original CPU helper rule. The 6,001–6,500 row bitmap path remains separate.

The two rank tags are 45,312 and 60,416. Three rank offsets sum to at most 15,102, below the 15,104 gap. Four anchors and three ordinary draws both reach 181,248 before offsets. The early cutoff therefore rejects both cases, including repeats. A surviving triple has an anchor as its smallest live tag. Changing the TESS table type invalidates the old tag layout.

## Experiments

[Measurements](visits.csv) cover 76 discovery visits of 22 seconds and 32 fresh confirmation visits of 45 seconds. Each deadline starts at the first job. Throughput counts completed tickets over elapsed seconds through shutdown, including construction, header rolls and the TESS change after two headers. Discovery used TESS steps 9 and 10. Each seed repeats the same packet stream across arms. The second seed reverses the order. Arm codes are specific to each stage.

- **grid** tested a compact disjoint-pair bitmap against anchors alone (bit 1), reloading ranks for the minimum (bit 2) and aligned tags for 12-bit ranks (bit 4). All eight variants lost on Recent (4,014 rows) and Mid (3,737). Mid uses the last 32 bytes of [Recent](../2026-12-13-combined-pairs/recent/slot-0.bin) XORed with `1100000060000020006003000700063003000000000000001600000000000000`.
- **split** kept aligned tags and replaced bit 2 with separate finishing dispatches. The best arm, 7, still lost 5.96% on Recent and 6.89% on Mid. Both stay on the ordinary path.
- **wide** tested anchor-only selection (bit 1) and separate dispatches (bit 2) with the wider rank range on RPC and HF. Arm 3 led both at +2.12% and +3.59%. The split bitmap gained 2.65% on HF and lost 0.45% on RPC.
- **hold** compared the cleaned release candidate for arm 3 with stock. RPC used TESS 24 → 25 and seeds 232–239. HF used 42 → 43 and seeds 242–249. Each binary went first four times per fixture. All completed pairs count. GPU interruptions triggered a retry with identical inputs.

Run `python3 score.py` in this directory to recompute the gate. For each fixture, exponentiate the mean paired log rate ratio plus or minus 2.364624 times its standard error. The lower endpoint must exceed +0.15% separately on each fixture.

The CPU verified all 4,284 received hits, including 1,412 in confirmation. Two discovery submissions remained unwritten at the offline deadline. Confirmation had none. The device checks covered ordered overflow replay, nonce boundaries, target equality and predecessor probes, and switching tag layouts on the same Kepler model. Both slots passed exhaustive checks on Trained C, RPC and HF. A separate unchanged-path replay matched 2,184 hits over six complete headers.

| Binary | SHA-256 |
|---|---|
| Stock | `48d10c3ee02a630cb219f0efa16f20394aba92a980bab42773f0d4f46e61a5af` |
| Confirmation | `e64448a30059f147a1bd084f175409038e4ad9b4d94c82dbb5a21a09827ff6ca` |
