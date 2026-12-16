"""Can real set points be estimated from the rest of their zone? Boiler set points of the HAI testbed. usage: setpoints_hai.py DATA_ROOT RESULTS_DIR
Same construction as gateway.py: model from other tags of the zone, threshold = 0.999 quantile of calibration residuals. No attack label is used for fitting."""
import sys, glob, json, numpy as np, pandas as pd, lightgbm as lgb
root, out = sys.argv[1:3]; SP = ['P1_B2004', 'P1_B2016', 'P1_B3004', 'P1_B3005', 'P1_B4002', 'P1_B4005', 'P1_B400B', 'P1_B4022']; rows = []
for ver in ('hai-21.03', 'hai-20.07'):
    rd = lambda f: pd.read_csv(f, sep=';' if ver == 'hai-20.07' else ','); tr = [rd(f) for f in sorted(glob.glob(f'{root}/{ver}/train*.gz'))]; te = [rd(f) for f in sorted(glob.glob(f'{root}/{ver}/test*.gz'))]
    cl = [d[~(d['attack'].rolling(1201, center=True, min_periods=1).max() > 0)] for d in tr]; cut = len(cl[-1]) // 2; fit = pd.concat(cl[:-1] + [cl[-1].iloc[:cut]]).iloc[::10]; cal = cl[-1].iloc[cut + 600:].iloc[::5]; T = pd.concat([d.iloc[::5] for d in te]); z = [c for c in fit if c.startswith('P1_') and fit[c].nunique() > 1]
    near = lambda c: c.rolling(121, min_periods=1).max() > 0   # ten minutes after an attack are left out of the attack-free share
    atk = T['attack_P1'].to_numpy() > 0; free = ~(near(T['attack']) | (T['attack'][::-1].rolling(13, min_periods=1).max()[::-1] > 0)).to_numpy()
    for s in SP:
        if s not in z or fit[s].nunique() < 20: rows.append(dict(release=ver, setpoint=s, note='constant or nearly constant')); continue
        x = [c for c in z if c not in SP]; m = lgb.LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=63, min_child_samples=50, n_jobs=2, random_state=7, verbose=-1).fit(fit[x], fit[s]); rng_ = np.quantile(fit[s], .99) - np.quantile(fit[s], .01); ec = np.abs(cal[s] - m.predict(cal[x])).to_numpy(); et = np.abs(T[s] - m.predict(T[x])).to_numpy(); q = np.quantile(ec, .999)
        rows.append(dict(release=ver, setpoint=s, range=rng_, median_error_pct=100 * np.median(et[free]) / rng_, p95_error_pct=100 * np.quantile(et[free], .95) / rng_, threshold_pct=100 * q / rng_, replaced_attack_free_pct=100 * (et[free] > q).mean(), replaced_attack_pct=100 * (et[atk] > q).mean()))
D = pd.DataFrame(rows); D.to_csv(f'{out}/setpoints_hai.csv', index=False); print(D.round(2).to_string())
