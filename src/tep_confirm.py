"""Confirmation on the Tennessee Eastman process with new seeds. usage: tep_confirm.py RESULTS_DIR attack|normal|fault_attack|fault_normal
fault: one of twelve published process disturbances starts 4 to 10 h after the beginning; it is not an attack and lies outside the training data."""
import sys, time, os, pickle, numpy as np, pandas as pd, lightgbm as lgb, tep_study as S
R, W = sys.argv[1:3]; t = time.time(); att, flt = 'attack' in W, 'fault' in W; G = S.Gate(np.random.default_rng(90210), n=50); rows = []; n = 100; blocks = 2 if flt else 4
for b in range(blocks):
    sc = S.scenario(n, np.random.default_rng([71000 + b, att, flt]), att, disturb=flt)
    for nm in ('no action', 'selective', 'limit', 'zone latched', 'zone trusted') + (('oracle',) if att else ()):
        r = S.simulate(sc, None if nm == 'no action' else G.policy(nm, sc))
        for i in range(n): g = int(sc['sig'][i]); rows.append(dict(condition=W, run=b * n + i, policy=nm, kind=S.KIND[sc['kind'][i]] if att else 'none', target=('' if not att else S.NAME[g] if g < 100 else 'sensor ' + S.NAME[[7, 6, 8, 9][g - 100]]), size=float(sc['q'][i]), fault=int(np.argmax(sc['idv'][i]) + 1) if flt else 0, unsafe_h=r['unsafe_h'][i], shutdown=bool(r['down'][i]), changed_h=r['changed_h'][i], product=r['product'][i]))
        print(W, b, nm, round(r['unsafe_h'].mean(), 2), round(r['down'].mean(), 3), round(time.time() - t), flush=True)
    pd.DataFrame(rows).to_csv(f'{R}/tep_{W}.csv', index=False)
if W == 'attack': pd.DataFrame(dict(signal=S.NAME, threshold=G.q, percent_of_nominal=np.r_[100 * G.q[:10] / S.SP0, [np.nan] * 11])).to_csv(f'{R}/tep_thresholds.csv', index=False)
