"""Random cost tables: does the ranking of policies depend on the assumed consequences and costs? usage: cost_tables.py RESULTS_DIR"""
import sys, io, contextlib, numpy as np, pandas as pd, runpy, tempfile, os
R = sys.argv[1]; rng = np.random.default_rng(11); N = 500; out = []
draw = [dict(L=rng.uniform(.2, 1, 3), iso=np.exp(rng.uniform(np.log(.02), np.log(.5), 3)), rr=rng.uniform(.05, .5, 3), eta=rng.uniform(.3, .9)) for _ in range(N)]
for v in ('hai-21.03', 'hai-20.07'):
    t = tempfile.mkdtemp(); sys.argv = ['policy.py', f'{R}/scores_{v}.npz', t + '/x']
    with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'policy.py'))
    m = 'GBM-zone'; P = [g['posterior'](m, f) for f in range(g['N'])]; fx = g['fixed'](m, .999); pl = g['fixed'](m, .999, True); no = [np.zeros(l.shape, np.int8) for l in g['lab']]
    for k, d in enumerate(draw):
        iso = d['iso'] * d['L']; g['COST'].update(restrict=iso * d['rr'], isolate=iso); g['ETA']['restrict'] = d['eta']; L = d['L']
        s = lambda A: g['score'](A, L)['cost_per_day'] if False else None
        def cost(A):
            c = 0; n = 0
            for a, l in zip(A, g['lab']):
                n += len(a)
                for z in range(3):
                    y = l[:, z] > 0; pr = np.select([a[:, z] == 1, a[:, z] == 2], [d['eta'], 1.], 0.); c += (L[z] * y * (1 - pr)).sum() + (iso[z] * d['rr'][z] * (a[:, z] == 1) + iso[z] * (a[:, z] == 2)).sum()
            return c / n * 86400
        out.append(dict(release=v, draw=k, none=cost(no), plant=cost(pl), zone_fixed=cost(fx), risk2=cost([g['actions'](p, L, 1, True) for p in P]), risk3=cost([g['actions'](p, L, 1) for p in P]), iso_ratio=float(d['iso'].mean())))
D = pd.DataFrame(out); D.to_csv(f'{R}/cost_tables.csv', index=False)
for v, d in D.groupby('release', sort=False):
    print(v, {f'risk3<{c}': round(float((d.risk3 < d[c]).mean()), 3) for c in ('none', 'plant', 'zone_fixed', 'risk2')}, {f'risk2<{c}': round(float((d.risk2 < d[c]).mean()), 3) for c in ('none', 'plant', 'zone_fixed')}, 'median ratio to none', (d.risk3 / d.none).median().round(3), (d.risk2 / d.none).median().round(3), (d.zone_fixed / d.none).median().round(3), 'p95 ratio', (d.risk3 / d.none).quantile(.95).round(3), (d.zone_fixed / d.none).quantile(.95).round(3))
