"""Third test on the Tennessee Eastman process: attacks that the earlier tests left out. The gateway is that of the second step
(trained with all twelve disturbances, seed 555123), unchanged. usage: tep_confirm3.py RESULTS_DIR dev|multi|cross|creep
multi: two or three set points of the SAME zone are attacked together, in the same direction (the zone's estimates use each other).
cross: two set points in DIFFERENT zones at the same time.
creep: one set point is moved slowly by an attacker who knows the thresholds: c thresholds per hour, c in 0.25-2, up to 10-50% of the value.
The estimate is anchored to the accepted value one to two hours earlier, so a slow drift can drag it along."""
import sys, time, numpy as np, pandas as pd, tep_study as S, tep
class Gate2(S.Gate):
    def __init__(s, seed, n=(24, 72), known='all'):
        keep = S.OKIDV; S.OKIDV = keep if known == 'all' else [k for k in keep if k not in (1, 2, 7)]
        def rec(r): a, b = S.simulate(S.scenario(n[0], r, False), record=True), S.simulate(S.scenario(n[1], r, False, disturb=True), record=True); ok = ~b['down']; return np.concatenate([a['R'], b['R'][ok]]), np.concatenate([a['X'], b['X'][ok]])
        r = np.random.default_rng(seed); Ra, Xa = rec(r); Rb, Xb = rec(r); S.OKIDV = keep; s.hist = True; s.m, s.q = {}, np.zeros(S.NS + S.NV)
        for j in range(S.NS):
            F, y = s.feat(Ra, Xa, j); s.m[j] = S.lgb.LGBMRegressor(n_estimators=150, learning_rate=.08, num_leaves=31, min_child_samples=100, n_jobs=1, random_state=7, verbose=-1).fit(F[::3], y[::3]).booster_; F, y = s.feat(Rb, Xb, j); s.q[j] = np.quantile(np.abs(y - s.predict(j, F)), .999)
        s.q[S.NS:] = np.quantile(np.abs(Rb[:, :, S.NS:]).reshape(-1), .999)
R, W = sys.argv[1:3]; t = time.time()

def attacks(n, rng, kind, q):
    """list of (signal, amplitude, ramp minutes) for each run"""
    A = []
    for i in range(n):
        g = rng.choice([-1., 1.])
        amp = lambda j: g * S.SP0[j] * (rng.uniform(.02, .1) if j == 6 else rng.uniform(.1, .5))
        if kind == 'multi':
            z = rng.choice([0, 0, 1, 2, 3]); c = [j for j in range(S.NS) if S.ZSP[j] == z]; k = rng.choice(c, min(len(c), rng.integers(2, 4)), replace=False)
            A.append([(int(j), amp(j), int(rng.choice([0, 60]))) for j in k])
        elif kind == 'cross':
            z = rng.choice(4, 2, replace=False); A.append([(int(rng.choice([j for j in range(S.NS) if S.ZSP[j] == zz])), None, 0) for zz in z]); A[-1] = [(j, amp(j), int(rng.choice([0, 60]))) for j, _, _ in A[-1]]
        else:
            j = int(rng.integers(0, S.NS)); a = amp(j); c = rng.uniform(.25, 2); A.append([(j, a, max(1, int(abs(a) / (c * q[j] / 60))))])
    return A

def simulate(s, A, policy=None):
    n, T = s['n'], s['T']; P = tep.Plants(s['seed']); Z = P.read(); U = np.zeros((n, T), bool); dn = np.zeros(n, int)
    for m in range(T):
        raw = np.concatenate([Z[:, 53:63], s['cm'][:, m, :S.NV]], 1); raw[:, 6:10] = s['op'][:, m]
        on = (m >= s['on']) & (m < s['off'])
        for i in np.where(on)[0]:
            for j, a, rl in A[i]: raw[i, j] += a * min(1., (m - s['on'][i] + 1) / rl) if rl else a
        x = np.concatenate([Z[:, :22], Z[:, 41:52]], 1); y = raw.copy() if policy is None else policy(m, raw, x)
        c = np.zeros((n, 12)); c[:, :S.NV] = y[:, S.NS:]; d = np.where((m >= s['t0'])[:, None], s['idv'], 0); P.run(60, y[:, :S.NS], c, np.zeros((n, 41)), d, s['op'][:, m]); Z = P.read()
        U[:, m] = S.unsafe(Z); dn = np.where((dn == 0) & (Z[:, 68] != 0), m, dn)
    return dict(unsafe_h=U.sum(1) / 60, down=Z[:, 68] != 0)

G = Gate2(555123, known='all'); print('trained', round(time.time() - t), flush=True); rows = []
for c in (('multi', 'cross', 'creep') if W == 'dev' else (W,)):
    for b in range(1 if W == 'dev' else 2):
        n = 20 if W == 'dev' else 100; rng = np.random.default_rng([31 if W == 'dev' else 99000 + b, ('multi', 'cross', 'creep').index(c)])
        sc = S.scenario(n, rng, True); sc['off'] = np.maximum(sc['off'], sc['on'] + 240) if c == 'creep' else sc['off']; A = attacks(n, rng, c, G.q)
        for nm in ('no action', 'limit', 'selective', 'zone trusted'):
            r = simulate(sc, A, None if nm == 'no action' else G.policy(nm, sc))
            for i in range(n): rows.append(dict(condition=c, run=b * n + i, policy=nm, signals=len(A[i]), zones=len({S.ZSP[j] for j, _, _ in A[i]}), ramp_min=max(rl for _, _, rl in A[i]), unsafe_h=r['unsafe_h'][i], shutdown=bool(r['down'][i])))
            print(c, b, nm, round(r['unsafe_h'].mean(), 2), round(r['down'].mean(), 3), round(time.time() - t), flush=True)
pd.DataFrame(rows).to_csv(f'{R}/tep3_{W}.csv', index=False)
