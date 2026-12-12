"""Attribution analysis for live NEB mining session logs (build/pool-*/events.jsonl).

Computes the quantities cited for the combined-rate refresh and the slot-order plan
appendix: session span, session mean and plateau interval rates, a five-bucket decay
profile, job cadence, model-turnover deficit windows, and the combined slot-2 duty
cycle. Rates are tickets/s; each combined nonce attempt evaluates both model digests.

Usage: python3 live_session.py PATH [PATH ...]
"""
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path


def ts(event):
    return datetime.fromisoformat(event["utc"]).timestamp()


def analyze(path):
    with Path(path).open() as fh:
        events = [json.loads(line) for line in fh if line.strip()]
    by_event = {}
    for event in events:
        by_event.setdefault(event["event"], []).append(event)
    start = by_event["start"][0]
    summary = by_event.get("summary", [None])[-1]
    t0 = ts(start)
    span = max(ts(event) for event in events) - t0

    samples = sorted(by_event.get("sample", []), key=ts)
    intervals = []  # (midpoint relative to start, seconds, tickets/s)
    for prev, cur in zip(samples, samples[1:]):
        dt = ts(cur) - ts(prev)
        if dt > 0:
            intervals.append(((ts(prev) + ts(cur)) / 2 - t0, dt,
                              (cur["attempts"] - prev["attempts"]) / dt))
    rates = sorted(rate for _, _, rate in intervals)
    p90 = rates[int(0.9 * (len(rates) - 1))] if rates else 0.0
    total = samples[-1]["attempts"] - samples[0]["attempts"] if len(samples) > 1 else 0
    sample_span = ts(samples[-1]) - ts(samples[0]) if len(samples) > 1 else 0.0
    mean = total / sample_span if sample_span > 0 else 0.0

    bucket_sum = [0.0] * 5
    bucket_count = [0] * 5
    for mid, _, rate in intervals:
        index = min(4, int(mid / span * 5))
        bucket_sum[index] += rate
        bucket_count[index] += 1
    profile = [bucket_sum[i] / bucket_count[i] if bucket_count[i] else 0.0 for i in range(5)]

    jobs = sorted((ts(event) for event in by_event.get("job", [])))
    cadence = [cur - prev for prev, cur in zip(jobs, jobs[1:])]

    models = sorted(ts(event) - t0 for event in by_event.get("model", []))

    def deficit(lo, hi):
        lost = 0.0
        for moment in models:
            window = [rate for mid, _, rate in intervals if moment + lo <= mid < moment + hi]
            if window and p90 > 0:
                lost += max(0.0, (p90 - statistics.mean(window)) / p90) * (hi - lo)
        return lost

    early, late = deficit(0, 10), deficit(10, 30)

    # slot_sample work_ns/evaluated/screened are cumulative counters: take the last value.
    slot2 = sorted((event for event in by_event.get("slot_sample", []) if event.get("slot") == 2), key=ts)
    work_s = slot2[-1]["work_ns"] / 1e9 if slot2 else 0.0
    evaluated = slot2[-1]["evaluated"] if slot2 else 0
    screened = slot2[-1]["screened"] if slot2 else 0

    print(f"== {path} ==")
    print(f"span {span:.1f} s | samples {len(samples)} | mean {mean:,.0f} tickets/s "
          f"over {sample_span:.1f} s | plateau p90 {p90 / 1000:,.0f}k/s max {rates[-1] / 1000:,.0f}k/s")
    print("5-bucket profile (k/s): " + " -> ".join(f"{value / 1000:,.0f}" for value in profile))
    if cadence:
        print(f"jobs {len(jobs)} | cadence median {statistics.median(cadence):.1f} s "
              f"min {min(cadence):.1f} s")
    else:
        print(f"jobs {len(jobs)}")
    print(f"model events {len(models)} | 0-10 s deficit {early:.1f} s ({early / span * 100:.1f}% of span) | "
          f"10-30 s deficit {late:.1f} s ({late / span * 100:.1f}% of span)")
    print(f"combined slot-2 duty {work_s / span * 100:.1f}% ({work_s:.1f} s work_ns) | "
          f"evaluated {evaluated:,} screened {screened:,}")
    if summary:
        print(f"summary: attempts {summary['attempts']:,} | attempts_per_s {summary['attempts_per_s']:,.0f} | "
              f"elapsed {summary['elapsed_s']:.1f} s | accepted_by_slot {summary['accepted_by_slot']} | "
              f"counts {summary['counts']}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for path in sys.argv[1:]:
        analyze(path)


if __name__ == "__main__":
    main()
