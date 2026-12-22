"""A combined action, added after the third test showed that zone isolation is better when several set points of one zone are attacked together.
Every signal is limited (Eq. 8); a zone is isolated with trusted values only while at least K of its set points are inconsistent at once, and for H minutes after.
usage: tep_hybrid.py RESULTS_DIR dev | confirm CONDITION   (CONDITION: multi, attack, fault_normal, normal, cross, creep)"""
import sys, time, numpy as np, pandas as pd, tep_study as S, tep
src = open(__file__.replace('tep_hybrid.py', 'tep_confirm3.py')).read(); exec(src[src.index('class Gate2'):src.index('G = Gate2')])
R, W = sys.argv[1:3]; C = sys.argv[3] if len(sys.argv) > 3 else None; t = time.time()

def hybrid(G, K=2, H=30):
    st = {}
    def f(m, raw, x):
        n = len(raw)
        if m == 0: st['buf'] = np.zeros((n, 121, S.NS)); st['t'] = np.full((n, 4), -10 ** 6); st['hold'] = raw.copy(); st['act'] = np.zeros((n, 4), bool)
        if m < 120: st['buf'][:, m % 121] = raw[:, :S.NS]; st['hold'] = raw.copy(); return raw.copy()
        idx = [(m - k) % 121 for k in range(61, 121)]; h = st['buf'][:, idx].mean(1); est = np.zeros_like(raw)
        for j in range(S.NS): c, k = G.cols(j); est[:, j] = G.predict(j, np.concatenate([x[:, c], raw[:, k], h[:, j:j + 1]], 1)) + h[:, j]
        e = np.abs(raw - est) / G.q; y = np.clip(raw, est - G.q, est + G.q)
        for z in range(4):
            c = np.where(S.ZONE == z)[0]; cs = c[c < S.NS]; many = (e[:, cs] > 1).sum(1) >= K; st['t'][many, z] = m; act = m - st['t'][:, z] <= H; new = act & ~st['act'][:, z]
            if new.any(): st['hold'][np.ix_(new, cs)] = h[np.ix_(new, cs)]
            y[np.ix_(act, cs)] = st['hold'][np.ix_(act, cs)]; cv = c[c >= S.NS]; y[np.ix_(act, cv)] = 0; st['act'][:, z] = act
        st['buf'][:, m % 121] = y[:, :S.NS]; return y
    return f

def run(cond, n, seed, G, pols):
    rng = np.random.default_rng(seed)
    if cond in ('multi', 'cross', 'creep'):
        sc = S.scenario(n, rng, True); sc['off'] = np.maximum(sc['off'], sc['on'] + 240) if cond == 'creep' else sc['off']; A = attacks(n, rng, cond, G.q); sim = lambda p: simulate(sc, A, p)
    else:
        sc = S.scenario(n, rng, 'attack' in cond, disturb='fault' in cond); sim = lambda p: S.simulate(sc, p)
    out = []
    for nm, mk in pols.items():
        r = sim(mk(sc)); out += [dict(condition=cond, run=i, policy=nm, shutdown=bool(r['down'][i]), unsafe_h=r['unsafe_h'][i]) for i in range(n)]
        print(cond, nm, round(r['down'].mean(), 3), round(r['unsafe_h'].mean(), 2), round(time.time() - t), flush=True)
    return out

G = Gate2(555123, known='all')
POL = lambda G: {'no action': lambda sc: None, 'limit': lambda sc: G.policy('limit', sc), 'zone trusted': lambda sc: G.policy('zone trusted', sc), 'hybrid K2': lambda sc: hybrid(G, 2), 'hybrid K3': lambda sc: hybrid(G, 3)}
if W == 'dev':
    rows = []
    for i, c in enumerate(('multi', 'attack', 'fault_normal')): rows += run(c, 40, [4242, i], G, POL(G))
    pd.DataFrame(rows).to_csv(f'{R}/tep_hybrid_dev.csv', index=False)
else:
    import json; K = json.load(open(f'{R}/tep_hybrid_choice.json'))['K']
    P = {'no action': lambda sc: None, 'limit': lambda sc: G.policy('limit', sc), 'zone trusted': lambda sc: G.policy('zone trusted', sc), 'hybrid': lambda sc: hybrid(G, K)}
    rows = []
    for b in range(2): rows += [dict(r, run=r['run'] + 100 * b) for r in run(C, 100, [777000 + b, ('multi', 'attack', 'fault_normal', 'normal', 'cross', 'creep').index(C)], G, P)]
    pd.DataFrame(rows).to_csv(f'{R}/tep_hybrid_{C}.csv', index=False)
