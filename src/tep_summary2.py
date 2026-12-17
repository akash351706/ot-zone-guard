"""Summary of the second step (gateway trained with disturbances). usage: tep_summary2.py RESULTS_DIR"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import binomtest
R = sys.argv[1]; rng = np.random.default_rng(9); O = {}
for w, kn in (('attack', 'all'), ('normal', 'all'), ('fault_attack', 'all'), ('fault_normal', 'all'), ('attack', 'held'), ('fault_normal', 'held')):
    D = pd.read_csv(f'{R}/tep2_{w}_{kn}.csv', keep_default_na=False); U, S = D.pivot(index='run', columns='policy', values='unsafe_h'), D.pivot(index='run', columns='policy', values='shutdown').astype(int); b = rng.integers(0, len(U), (5000, len(U))); o = O[f'{w}|{kn}'] = dict(n=len(U))
    for k in U:
        x, y = (U[k] - U['no action']).to_numpy(), (S[k] - S['no action']).to_numpy(); p, q = int((y == -1).sum()), int((y == 1).sum()); e = D[D.policy == k]
        o[k] = dict(unsafe=float(U[k].mean()), d_unsafe=float(x.mean()), ci_unsafe=[float(v) for v in np.quantile(x[b].mean(1), [.025, .975])], down=int(S[k].sum()), share=float(S[k].mean()), d_down=float(y.mean()), ci_down=[float(v) for v in np.quantile(y[b].mean(1), [.025, .975])], prevented=p, caused=q, p=float(binomtest(min(p, q), p + q).pvalue) if p + q else 1., changed=float(e.changed_h.mean()), by_kind={a: [int(g.shutdown.sum()), len(g)] for a, g in e.groupby('kind')}, by_fault={int(a): [int(g.shutdown.sum()), len(g)] for a, g in e.groupby('fault')})
json.dump(O, open(f'{R}/tep2_summary.json', 'w'), indent=1)
for w in O: print(w, O[w]['n']); print(pd.DataFrame({k: {i: j for i, j in v.items() if not i.startswith('by_')} for k, v in O[w].items() if k != 'n'}).T.to_string(float_format=lambda v: f'{v:.3f}')); print({k: v['by_kind'] if w.startswith('attack') else {a: b for a, b in v['by_fault'].items() if b[0]} for k, v in O[w].items() if k != 'n'})
