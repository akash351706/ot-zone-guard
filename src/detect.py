"""Zone-wise behavioural anomaly scoring on HAI. Usage: detect.py DATA_ROOT VERSION OUT.npz
No attack label is used for fitting, calibration or thresholds."""
import sys, glob, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
root, ver, out = sys.argv[1:4]; QUICK = len(sys.argv) > 4  # any 4th argument: smoke test
SEED, STEP, DT, WIN, TOPK = 7, 10, 5, 6, 3  # fit on every 10th second; score every DT=5 s; smooth over WIN*DT = 30 s
rd = lambda f: pd.read_csv(f, sep=';' if ver == 'hai-20.07' else ',')
trf = sorted(glob.glob(f'{root}/{ver}/train*.gz')); tef = sorted(glob.glob(f'{root}/{ver}/test*.gz'))
tr = [rd(f) for f in trf]; te = [rd(f) for f in tef]
feat = [c for c in tr[0] if c.startswith('P') ]
feat = [c for c in feat if pd.concat([d[c].iloc[::50] for d in tr]).nunique() > 1]
zones = ['P1', 'P2', 'P3']
# 20.07 train2 holds a short labelled attack segment: those rows (and a 10 min margin) are removed
clean = []
for d in tr:
    bad = d['attack'].rolling(1201, center=True, min_periods=1).max() > 0
    clean.append(d.loc[~bad, feat].to_numpy(np.float32))
last = clean[-1]; cut = len(last) // 2
fit = clean[:-1] + [last[:cut]]; cal = last[cut + 600:]
mu = np.concatenate([a[::STEP] for a in fit]).mean(0); sd = np.concatenate([a[::STEP] for a in fit]).std(0) + 1e-6
nz = lambda a: np.clip((a - mu) / sd, -20, 20)
X = nz(np.concatenate([a[::STEP] for a in fit])); C = nz(cal[::DT]); T = [nz(d[feat].to_numpy(np.float32)[::DT]) for d in te]
ncont = [j for j in range(len(feat)) if len(np.unique(X[:, j])) > 20]
if QUICK: X, C, T, ncont = X[::40], C[::10], [a[::10] for a in T], ncont[::4]; te = [d.iloc[::10] for d in te]
print(ver, 'features', len(feat), 'targets', len(ncont), 'fit', X.shape, 'cal', C.shape, [t.shape[0] for t in T], flush=True)
def smooth(a):  # causal rolling mean
    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), 0); n = len(a); i = np.arange(1, n + 1); lo = np.maximum(i - WIN, 0)
    return (c[i] - c[lo]) / (i - lo)[:, None]
def zone_scores(resC, resT, cols):
    """robust residual scale from calibration, causal smoothing, mean of the TOPK worst sensors in each zone"""
    a = smooth(np.abs(resC)); med = np.median(a, 0); hi = np.quantile(a, .99, 0) - med + 1e-3
    def z(r):
        s = (smooth(np.abs(r)) - med) / hi; o = []
        for zz in zones:
            k = [i for i, j in enumerate(cols) if feat[j].startswith(zz)]; v = np.sort(s[:, k], 1); o.append(v[:, -min(TOPK, len(k)):].mean(1))
        return np.stack(o, 1)
    return z(resC), [z(r) for r in resT], (med, hi)
S = {}; tm = {}
def residual_model(name, make, scope):
    t0 = time.time(); rc = np.zeros((len(C), len(ncont)), np.float32); rt = [np.zeros((len(t), len(ncont)), np.float32) for t in T]
    for i, j in enumerate(ncont):
        stem = feat[j][:-1] if feat[j][-1] in 'DZR' else feat[j]
        # a twin (demand/feedback pair of the same valve or pump) is kept: command-feedback disagreement is informative
        p = [k for k in range(len(feat)) if k != j and (scope == 'plant' or feat[k][:2] == feat[j][:2])]
        m = make(); m.fit(X[:, p], X[:, j]); rc[:, i] = C[:, j] - m.predict(C[:, p])
        for a, b in zip(rt, T): a[:, i] = b[:, j] - m.predict(b[:, p])
    S[name] = zone_scores(rc, rt, ncont)[:2]; tm[name] = time.time() - t0; print(name, round(tm[name]), 's', flush=True); return rc, rt
import warnings; warnings.filterwarnings('ignore')
gb = lambda: lgb.LGBMRegressor(n_estimators=120, learning_rate=.1, num_leaves=31, subsample=.7, subsample_freq=1, colsample_bytree=.7, min_child_samples=50, n_jobs=1, random_state=SEED, verbose=-1)
residual_model('GBM-plant', gb, 'plant'); residual_model('GBM-zone', gb, 'zone')
residual_model('Ridge-plant', lambda: Ridge(alpha=1.0), 'plant')
t0 = time.time(); rc, rt = C[:, ncont], [t[:, ncont] for t in T]; S['Univariate'] = zone_scores(rc, rt, ncont)[:2]; tm['Univariate'] = time.time() - t0
t0 = time.time(); p = PCA(.95, random_state=SEED).fit(X); rec = lambda a: (a - p.inverse_transform(p.transform(a)))[:, ncont]
S['PCA'] = zone_scores(rec(C), [rec(t) for t in T], ncont)[:2]; tm['PCA'] = time.time() - t0
t0 = time.time(); ae = MLPRegressor(hidden_layer_sizes=(32, 12, 32), early_stopping=True, max_iter=40, batch_size=512, random_state=SEED).fit(X, X); rec = lambda a: (a - ae.predict(a))[:, ncont].astype(np.float32)
S['Autoencoder'] = zone_scores(rec(C), [rec(t) for t in T], ncont)[:2]; tm['Autoencoder'] = time.time() - t0
t0 = time.time(); zc, zt = [], [[] for _ in T]
for zz in zones:
    k = [j for j in range(len(feat)) if feat[j].startswith(zz)]; f = IsolationForest(n_estimators=100, random_state=SEED, n_jobs=1).fit(X[:, k])
    zc.append(smooth(-f.score_samples(C[:, k])[:, None])[:, 0])
    for a, t in zip(zt, T): a.append(smooth(-f.score_samples(t[:, k])[:, None])[:, 0])
S['IsolationForest'] = (np.stack(zc, 1), [np.stack(a, 1) for a in zt]); tm['IsolationForest'] = time.time() - t0
lab = [d[['attack_P1', 'attack_P2', 'attack_P3']].to_numpy(np.int8)[::DT] for d in te]
d = {'methods': np.array(list(S)), 'seconds': np.array([tm[k] for k in S]), 'nfiles': len(T), 'dt': DT}
for k, (c, t) in S.items():
    d[f'cal|{k}'] = c.astype(np.float32)
    for i, a in enumerate(t): d[f'test|{k}|{i}'] = a.astype(np.float32)
for i, a in enumerate(lab): d[f'lab|{i}'] = a
np.savez_compressed(out, **d); print('saved', out)
