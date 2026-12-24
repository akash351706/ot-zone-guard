"""Does the result depend on one training run? The gateway of the second step is retrained with five new seeds (same data recipe,
same settings) and each copy is run on new attack and fault runs. usage: tep_seeds.py RESULTS_DIR"""
import sys, time, numpy as np, pandas as pd, tep_study as S, tep
sys.argv = sys.argv[:2] + ['seeds']
HS = open(__file__.replace('tep_seeds.py', 'tep_hybrid.py')).read()
exec(HS[HS.index('src = open'):HS.index("R, W = sys.argv")].replace("__file__.replace('tep_hybrid.py', 'tep_confirm3.py')", "__file__.replace('tep_seeds.py', 'tep_confirm3.py')"))
exec(HS[HS.index('def hybrid'):HS.index('G = Gate2(555123')])
R = sys.argv[1]; t = time.time(); rows = []
for gs in (601001, 601002, 601003, 601004, 601005):
    G = Gate2(gs, known='all'); print('trained', gs, round(time.time() - t), flush=True)
    P = {'no action': lambda sc: None, 'limit': lambda sc, G=G: G.policy('limit', sc), 'hybrid': lambda sc, G=G: hybrid(G, 2)}
    for i, c in enumerate(('attack', 'fault_normal')):
        rows += [dict(r, gate_seed=gs) for r in run(c, 100, [602000 + gs % 1000, i], G, P)]
pd.DataFrame(rows).to_csv(f'{R}/tep_seeds.csv', index=False)
