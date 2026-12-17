"""Summary of the Tennessee Eastman confirmation with paired bootstrap intervals over runs and exact McNemar tests for shutdowns. usage: tep_summary.py RESULTS_DIR"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import binomtest
R = sys.argv[1]; rng = np.random.default_rng(8); O = {}
for w in ('attack', 'normal', 'fault_attack', 'fault_normal'):
    D = pd.read_csv(f'{R}/tep_{w}.csv', keep_default_na=False); U, S = D.pivot(index='run', columns='policy', values='unsafe_h'), D.pivot(index='run', columns='policy', values='shutdown').astype(bool); b = rng.integers(0, len(U), (5000, len(U))); O[w] = dict(n=len(U))
    for k in U:
        x, y = (U[k] - U['no action']).to_numpy(), (S[k].astype(int) - S['no action'].astype(int)).to_numpy(); p, q = int((y == -1).sum()), int((y == 1).sum()); e = D[D.policy == k]
        O[w][k] = dict(unsafe=float(U[k].mean()), d_unsafe=float(x.mean()), ci_unsafe=[float(v) for v in np.quantile(x[b].mean(1), [.025, .975])], down=int(S[k].sum()), share=float(S[k].mean()), d_down=float(y.mean()), ci_down=[float(v) for v in np.quantile(y[b].mean(1), [.025, .975])], prevented=p, caused=q, p=float(binomtest(min(p, q), p + q).pvalue) if p + q else 1., changed=float(e.changed_h.mean()), product=float(e['product'].mean()), by_kind={a: [int(g.shutdown.sum()), len(g)] for a, g in e.groupby('kind')})
json.dump(O, open(f'{R}/tep_summary.json', 'w'), indent=1)
for w in O: print(w, O[w]['n']); print(pd.DataFrame({k: {i: j for i, j in v.items() if i not in ('by_kind',)} for k, v in O[w].items() if k != 'n'}).T.to_string(float_format=lambda v: f'{v:.3f}')); print({k: v['by_kind'] for k, v in O[w].items() if k != 'n'} if 'attack' in w else '')
