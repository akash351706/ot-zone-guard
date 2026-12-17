"""The limiting gateway on the plant of plant2.py, same runs as the confirmation. Added afterwards, after the Tennessee Eastman results. usage: plant2_limit.py RESULTS_DIR"""
import sys, numpy as np, pandas as pd, plant2 as pl, gateway as gw
G = gw.Gate(pl.C0, np.random.default_rng(777)); rows = []
def gate(j, raw, x):
    if j < 120: return lambda r: r
    lo, hi = np.full(raw.shape, -np.inf), np.full(raw.shape, np.inf)
    for i in range(9): v = G.est(raw, x, i); lo[:, i], hi[:, i] = v - G.hard[i], v + G.hard[i]
    return lambda r: np.clip(r, lo, hi)
for w in ('base', 'aged'):
    for att in (True, False):
        sc = pl.scenario(300 if att else 150, 9000, np.random.default_rng(31000 + att + 10 * (w == 'aged')), att, .04 if w == 'aged' else 0.); _, _, dev, sub = pl.simulate(sc, gate=gate); u = (dev > 1).any(2).sum(1) * 5 / 60
        rows += [dict(condition=w, attack=att, kind=pl.KIND[sc['kind'][i]] if att else 'none', unsafe_min=u[i], changed_min=float(sub[i].sum()) * 5 / 60) for i in range(len(u))]; print(w, att, u.mean().round(2), flush=True)
D = pd.DataFrame(rows); D.to_csv(sys.argv[1] + '/plant2_limit.csv', index=False); print(D[D.attack].groupby(['condition', 'kind']).unsafe_min.mean().round(2))
