import csv, math, statistics, sys
rows = {}
for b,m,n,d,t,_ in csv.reader(open(sys.argv[1])):
    if int(b):
        rows.setdefault(int(b), {})[int(m)] = int(d)/float(t)/1e6
assert set(rows)==set(range(1,25)) and all(set(v)=={0,26916} for v in rows.values())
x=[math.log(v[26916]/v[0]) for v in rows.values()]
mu=statistics.mean(x)
ci=2.068658*statistics.stdev(x)/math.sqrt(len(x))
print("Warm MH/s", *(round(statistics.geometric_mean(v[m] for v in rows.values()),3) for m in (0,26916)))
print("Mean, lower, upper %", *(round(100*math.expm1(v),3) for v in (mu,mu-ci,mu+ci)))
