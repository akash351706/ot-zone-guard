"""Second step on the Tennessee Eastman process: the same gateway, trained and calibrated on undisturbed AND disturbed operation. usage: tep_confirm2.py RESULTS_DIR dev | attack|normal|fault_attack|fault_normal [all|held]
Main method fixed on development runs before this confirmation: limit, trained with all twelve disturbances.
all: the twelve disturbances occur in training. held: the disturbances that caused shutdowns in the first confirmation (1, 2, 7) are left out of training."""
import sys, time, numpy as np, pandas as pd, tep_study as S
R, W = sys.argv[1:3]; KN = sys.argv[3] if len(sys.argv) > 3 else 'all'; t = time.time()
class Gate2(S.Gate):
    def __init__(s, seed, n=(24, 72), known='all'):
        keep = S.OKIDV; S.OKIDV = keep if known == 'all' else [k for k in keep if k not in (1, 2, 7)]
        def rec(r): a, b = S.simulate(S.scenario(n[0], r, False), record=True), S.simulate(S.scenario(n[1], r, False, disturb=True), record=True); ok = ~b['down']; return np.concatenate([a['R'], b['R'][ok]]), np.concatenate([a['X'], b['X'][ok]])
        r = np.random.default_rng(seed); Ra, Xa = rec(r); Rb, Xb = rec(r); S.OKIDV = keep; s.hist = True; s.m, s.q = {}, np.zeros(S.NS + S.NV)
        for j in range(S.NS):
            F, y = s.feat(Ra, Xa, j); s.m[j] = S.lgb.LGBMRegressor(n_estimators=150, learning_rate=.08, num_leaves=31, min_child_samples=100, n_jobs=1, random_state=7, verbose=-1).fit(F[::3], y[::3]).booster_; F, y = s.feat(Rb, Xb, j); s.q[j] = np.quantile(np.abs(y - s.predict(j, F)), .999)
        s.q[S.NS:] = np.quantile(np.abs(Rb[:, :, S.NS:]).reshape(-1), .999)
G = Gate2(5 if W == 'dev' else 555123, known=KN); print('trained', round(time.time() - t), (100 * G.q[:10] / S.SP0).round(1), flush=True); rows = []
for c in (('attack', 'fault_normal') if W == 'dev' else (W,)):
    att, flt = 'attack' in c, 'fault' in c
    for b in range(1 if W == 'dev' else 2):
        n = 100; sc = S.scenario(n, np.random.default_rng([13 if W == 'dev' else 88000 + b, att, flt]), att, disturb=flt)
        for nm in ('no action', 'selective') + (() if W == 'dev' else ('limit',) if KN == 'held' else ('limit', 'zone latched', 'zone trusted')):
            r = S.simulate(sc, None if nm == 'no action' else G.policy(nm, sc))
            for i in range(n): rows.append(dict(condition=c, run=b * n + i, policy=nm, kind=S.KIND[sc['kind'][i]] if att else 'none', fault=int(np.argmax(sc['idv'][i]) + 1) if flt else 0, unsafe_h=r['unsafe_h'][i], shutdown=bool(r['down'][i]), changed_h=r['changed_h'][i], product=r['product'][i]))
            print(KN, c, b, nm, round(r['unsafe_h'].mean(), 2), round(r['down'].mean(), 3), round(time.time() - t), flush=True)
if W != 'dev': pd.DataFrame(rows).to_csv(f'{R}/tep2_{W}_{KN}.csv', index=False)
