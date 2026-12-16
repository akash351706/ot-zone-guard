"""Summaries with paired bootstrap intervals over runs. usage: closed_loop_summary.py RESULTS_DIR"""
import sys, json, numpy as np, pandas as pd
R = sys.argv[1]; rng = np.random.default_rng(5); O = {}
A = pd.read_csv(f'{R}/closed_loop.csv'); A['trusted'] = A['bounded'] = False; B = pd.concat([pd.read_csv(f'{R}/closed_loop2_{w}.csv') for w in ('attack', 'normal')])
for nm, D in (('first', A), ('second', B)):
    O[nm] = {}
    for c, d in D.groupby('condition', sort=False):
        d = d.assign(key=d.policy + '|' + np.where(d.trusted, 'trusted', 'latched') + '|' + np.where(d.bounded, 'bounded', 'unbounded')); w = d.pivot(index='run', columns='key', values='unsafe_min'); ix = rng.integers(0, len(w), (5000, len(w))); n = w['none|latched|unbounded']; O[nm][c] = {}
        for k in w: x = (w[k] - n).to_numpy(); q = np.quantile(x[ix].mean(1), [.025, .975]); O[nm][c][k] = dict(unsafe=float(w[k].mean()), diff=float(x.mean()), lo=float(q[0]), hi=float(q[1]), better=float((x < -.05).mean()), worse=float((x > .05).mean()), severe=float(d[d.key == k].severe_min.mean()), by_kind=d[d.key == k].groupby('kind').unsafe_min.mean().round(3).to_dict())
json.dump(O, open(f'{R}/closed_loop_summary.json', 'w'), indent=1)
for nm in O:
    for c in O[nm]: print(nm, c); print(pd.DataFrame({k: {a: b for a, b in v.items() if a != 'by_kind'} for k, v in O[nm][c].items()}).T.round(2).to_string()); print(pd.DataFrame({k: v['by_kind'] for k, v in O[nm][c].items()}).T.round(1).to_string()) if c.startswith('attack') else None
