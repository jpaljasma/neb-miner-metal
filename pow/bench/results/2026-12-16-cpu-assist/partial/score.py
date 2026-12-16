"""Exploratory fixed-range measurements. Block zero warms up the device."""
import csv
import math
from pathlib import Path
import statistics as st

rows = {}
for block, nth, n, done, seconds, rate, cpu, hits in csv.reader(Path(__file__).with_name("rates.csv").open()):
    b, t = int(block), int(nth)
    obs = rows.setdefault(b, {})
    assert t not in obs and ((t > 0) == (int(cpu) > 0))
    obs[t] = int(n), int(done), int(hits), float(seconds), int(cpu)
assert set(rows) == set(range(17))
arms = (0, 104, 208, 404, 408, 416, 608, 616)
for b, obs in rows.items():
    sequence = arms[::-1] if b % 2 else arms
    order = sequence[b // 2 % 8:] + sequence[:b // 2 % 8]
    assert tuple(obs) == order
    assert len(set(r[:3] for r in obs.values())) == 1

def rate(row):
    return row[1] / row[3] / 1e6

by_gain = {}
for n in arms:
    visits = [rows[b][n] for b in range(1,17)]
    ratios = [math.log(rate(v) / rate(rows[b][0])) for b,v in enumerate(visits,1)]
    mid = st.mean(ratios)
    half = 2.131449546 * st.stdev(ratios) / 4
    change = [100 * math.expm1(v) for v in (mid, mid-half, mid+half)]
    print(n, 'MH/s %.3f peak %.3f' % (st.geometric_mean(map(rate, visits)), max(map(rate, visits))),
          'gain %+.3f%% [%+.3f,%+.3f]' % tuple(change),
          'CPU million tickets/s %.2f' % st.mean(v[4]/v[3]/1e6 for v in visits))
    by_gain[n] = mid
print('Fastest', max(by_gain,key=by_gain.get))
