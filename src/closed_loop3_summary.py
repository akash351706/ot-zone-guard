"""Summaries of the third closed-loop study with paired bootstrap intervals; altered plants are resampled as whole plants. usage: closed_loop3_summary.py RESULTS_DIR"""
import sys, json, numpy as np, pandas as pd
R = sys.argv[1]; rng = np.random.default_rng(5); O = {}
for w in ('base', 'aged', 'altered'):
    D = pd.read_csv(f'{R}/closed_loop3_{w}.csv'); O[w] = {}
    for a, d in D.groupby('attack'):
        g = O[w]['attack' if a else 'normal'] = {}; d = d.assign(id=d.plant * 1000 + d.run); W = d.pivot(index='id', columns='policy', values='unsafe_min'); n = W['no action']; pl = W.index.to_numpy() // 1000
        for k in W:
            x = (W[k] - n).to_numpy()
            if w == 'altered': m = pd.Series(x).groupby(pl).mean().to_numpy(); b = m[rng.integers(0, len(m), (5000, len(m)))].mean(1)
            else: b = x[rng.integers(0, len(x), (5000, len(x)))].mean(1)
            e = d[d.policy == k]; g[k] = dict(unsafe=float(W[k].mean()), diff=float(x.mean()), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)), better=float((x < -.05).mean()), worse=float((x > .05).mean()), severe=float(e.severe_min.mean()), changed=float(e.changed_min.mean()), by_kind=e.groupby('kind').unsafe_min.mean().to_dict(), conduit=float(e[e.kind != 'local sensor'].unsafe_min.mean()))
            if w == 'altered': g[k]['plants_better'] = int((pd.Series(x).groupby(pl).mean() < 0).sum())
E = pd.read_csv(f'{R}/closed_loop3_evade.csv'); O['evade'] = E.groupby(['condition', 'policy']).unsafe_min.mean().unstack().round(3).to_dict('index')
json.dump(O, open(f'{R}/closed_loop3_summary.json', 'w'), indent=1)
for w in ('base', 'aged', 'altered'):
    for a in O[w]: print(w, a); print(pd.DataFrame({k: {i: j for i, j in v.items() if i != 'by_kind'} for k, v in O[w][a].items()}).T.round(2).to_string()); print(pd.DataFrame({k: v['by_kind'] for k, v in O[w][a].items()}).T.round(1).to_string())
print(pd.DataFrame(O['evade']).T)
