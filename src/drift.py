"""Share of attack-free test time above the 0.99 / 0.999 calibration quantile, per detector and zone. usage: drift.py RESULTS_DIR"""
import sys, numpy as np, pandas as pd
o = []
for v in ('hai-21.03', 'hai-20.07'):
    Z = np.load(f'{sys.argv[1]}/scores_{v}.npz'); N = int(Z['nfiles']); L = [Z[f'lab|{i}'].max(1) == 0 for i in range(N)]
    for m in Z['methods']:
        for z in range(3):
            c = Z[f'cal|{m}'][:, z]; s = np.concatenate([Z[f'test|{m}|{i}'][:, z][L[i]] for i in range(N)]); o.append(dict(release=v, detector=m, zone=f'P{z + 1}', exceed99=(s > np.quantile(c, .99)).mean(), exceed999=(s > np.quantile(c, .999)).mean(), exceed_max=(s > c.max()).mean()))
d = pd.DataFrame(o); d.to_csv(f'{sys.argv[1]}/drift.csv', index=False); print(d.round(4).to_string())
