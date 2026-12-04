import json, glob, math
net = {"features.0":90216,"features.3":1501087,"features.7":741723,"features.10":1502718,"features.14":747166,
"features.17":1482910,"features.20":1485982,"features.24":29302,"features.27":639,"features.29":37715,
"features.33":1219390,"features.36":1219390,"features.39":1219774,"classifier":4485}
E = {}
for f in glob.glob("est/*.jsonl"):
    for l in open(f):
        r = json.loads(l); E[(r["layer"], r["n"])] = r
E[("features.29",1)] = dict(est_cycles=29711, tiles_per_core=64)
for n,c in ((2,14927),(4,7535),(6,5225),(8,3839)):
    E[("features.29",n)] = dict(est_cycles=c, tiles_per_core=math.ceil(64/n))
NS = [2,4,6,8]
tot = {("c",n):0.0 for n in NS}; tot.update({("f",n):0.0 for n in NS}); tot.update({("lo",n):0.0 for n in NS}); tot.update({("hi",n):0.0 for n in NS})
rows = []
for L, c1 in net.items():
    full = E[(L,1)]["est_cycles"]; q1 = E[(L,1)]["tiles_per_core"]
    s2 = E[(L,2)]["est_cycles"]; q2 = E[(L,2)]["tiles_per_core"]
    b = (full - s2) / (q1 - q2) if q1 != q2 else 0.0
    a = full - b * q1
    row = [L, q1, c1, full]
    for n in NS:
        comp = E[(L,n)]["est_cycles"]; q = E[(L,n)]["tiles_per_core"]
        fit = a + b * q if q1 != q2 else comp
        best = min(comp, fit)
        ratio_c = c1 * comp / full; ratio_f = c1 * best / full
        add_f = c1 - full + best
        lo, hi = sorted([ratio_f, add_f]) if add_f > 0 else (ratio_f, ratio_f)
        tot[("c",n)] += ratio_c; tot[("f",n)] += ratio_f; tot[("lo",n)] += lo; tot[("hi",n)] += hi
        row += [comp, round(fit), round(ratio_f), round(lo), round(hi)]
    rows.append(row)
    print(L, "tiles", q1, "net1", c1, "oneop1", full, "a=%.0f b/tile=%.0f" % (a, b),
          " ".join("N%d:comp %d fit %d -> %d [%d,%d]" % (n, *row[4+5*i:9+5*i]) for i, n in enumerate(NS)))
T1 = sum(net.values())
print("total 1-core", T1)
for n in NS:
    print("N=%d  as-compiled %d (%.2fx)  plan-fixed %d (%.2fx)  range %d..%d (%.2fx..%.2fx)" % (
        n, tot[("c",n)], T1/tot[("c",n)], tot[("f",n)], T1/tot[("f",n)], tot[("lo",n)], tot[("hi",n)], T1/tot[("hi",n)], T1/tot[("lo",n)]))
json.dump(dict(rows=rows, tot={"%s%d"%k:v for k,v in tot.items()}), open("est_summary.json","w"))
