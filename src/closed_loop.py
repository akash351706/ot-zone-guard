"""Closed-loop test: the zone models and the decision rule of the paper act on the simulated plant. usage: closed_loop.py RESULTS_DIR
Prior, hold time, smoothing, cost table and quantile are those fixed on HAI 21.03; nothing is tuned here."""
import sys, json, time, numpy as np, pandas as pd, lightgbm as lgb, plant as pl
R = sys.argv[1]; NT, T, EV = int(sys.argv[2]) if len(sys.argv) > 2 else 300, 9000, 5; rng = np.random.default_rng(2026)
t0 = time.time(); Xf = pl.simulate(pl.scenario(40, T, rng, False))[0][:, 120:]; Xc = pl.simulate(pl.scenario(40, T, rng, False))[0][:, 120:]; f = Xf.reshape(-1, Xf.shape[2])[::2]; mu, sd = f.mean(0), f.std(0) + 1e-6; var = [i for i in range(f.shape[1]) if len(np.unique(f[:2000, i])) > 20]
MD = {}
for z in range(3):
    for j in [c for c in pl.ZCOL[z] if c in var]:
        p = [c for c in pl.ZCOL[z] if c != j]; MD[j] = (z, p, lgb.LGBMRegressor(n_estimators=120, learning_rate=.1, num_leaves=31, subsample=.7, subsample_freq=1, colsample_bytree=.7, min_child_samples=50, n_jobs=1, random_state=7, verbose=-1).fit((f[:, p] - mu[p]) / sd[p], (f[:, j] - mu[j]) / sd[j]).booster_)
def resid(x): x = (x - mu) / sd; return np.stack([np.abs(x[:, j] - m.predict(x[:, p])) for j, (z, p, m) in MD.items()], 1)
zone = np.array([v[0] for v in MD.values()]); rc = resid(Xc.reshape(-1, Xc.shape[2])).reshape(len(Xc), -1, len(MD)); c = np.cumsum(np.concatenate([np.zeros((len(rc), 1, len(MD))), rc], 1), 1); sm = (c[:, 6:] - c[:, :-6]) / 6; a = sm.reshape(-1, len(MD)); med = np.median(a, 0); hi = np.quantile(a, .99, 0) - med + 1e-3
top = lambda s: np.stack([np.sort(s[:, zone == z], 1)[:, -3:].mean(1) for z in range(3)], 1); CS = np.sort(top((a - med) / hi), 0); thr = np.quantile(CS, .999, 0); print('trained', len(MD), 'models', round(time.time() - t0), 's', flush=True)
PRIOR, CONS, CR, CI, ETA, HOLD = .002, np.array([1, .8, .4]), np.array([.02, .02, .01]), np.array([.12, .10, .04]), .6, 24
def belief(S):
    p = np.stack([(len(CS) - np.searchsorted(CS[:, z], S[:, z], 'left') + 1) / (len(CS) + 1) for z in range(3)], 1); p = np.clip(p, 1e-12, 1 - 1e-9); l = np.log(p); b = np.where(p > .999, .5, (1 - p + p * l) / (p * l * l)); o = b * PRIOR / (1 - PRIOR); return o / (1 + o)
class Policy:
    def __init__(s, kind, sc): s.k, s.sc = kind, sc; n = len(sc['zone']); s.buf = []; s.t = np.full((n, 3, 3), -10 ** 6)
    def __call__(s, j, x):
        n = len(x); s.buf = (s.buf + [resid(x)])[-6:]; S = top((np.mean(s.buf, 0) - med) / hi); raw = np.zeros((n, 3), int)
        if j < 120: return raw
        if s.k == 'plant': raw[(S > thr).any(1)] = 2
        elif s.k == 'fixed': raw[S > thr] = 2
        elif s.k == 'oracle': k = j * EV; on = (k >= s.sc['start']) & (k < s.sc['end']); raw[np.where(on)[0], s.sc['zone'][on]] = 2
        else:
            L = belief(S) * CONS; c = np.stack([L, L * (1 - ETA) + CR if s.k == 'risk3' else np.full(L.shape, np.inf), np.broadcast_to(CI, L.shape)]); raw = np.argmin(c, 0)
        for v in (1, 2): s.t[:, :, v][raw == v] = j
        return np.where(j - s.t[:, :, 2] <= HOLD, 2, np.where(j - s.t[:, :, 1] <= HOLD, 1, 0))
rows = []
for cond, (att, dr) in {'attack': (True, 0.), 'attack, aged plant': (True, .04), 'normal': (False, 0.), 'normal, aged plant': (False, .04)}.items():
    sc = pl.scenario(NT if att else NT // 2, T, np.random.default_rng(31 + int(dr * 100) + att), att, dr)
    for k in ('none', 'plant', 'fixed', 'risk2', 'risk3') + (('oracle',) if att else ()):
        _, dev, act = pl.simulate(sc, None if k == 'none' else Policy(k, sc), EV, False); out = dev > 1; n = len(dev); t = np.arange(dev.shape[1]) * EV; on = (t >= sc['start'][:, None]) & (t < sc['end'][:, None]); tz = np.zeros(act.shape, bool); tz[np.arange(n), :, sc['zone']] = on
        for i in range(n): rows.append(dict(condition=cond, policy=k, run=i, kind=pl.ATT[sc['kind'][i]] if att else 'none', zone=int(sc['zone'][i]) if att else -1, unsafe_min=out[i].any(1).sum() * EV / 60, severe_min=(dev[i] > 2).any(1).sum() * EV / 60, peak=float(dev[i].max()), iso_wrong_min=((act[i] == 2) & ~tz[i]).sum() * EV / 60, res_wrong_min=((act[i] == 1) & ~tz[i]).sum() * EV / 60, acted=bool((act[i][tz[i]] > 0).any()) if att else False))
    print(cond, round(time.time() - t0), 's', flush=True)
D = pd.DataFrame(rows); D.to_csv(f'{R}/closed_loop.csv', index=False); pd.set_option('display.width', 220); print(D.groupby(['condition', 'policy'], sort=False)[['unsafe_min', 'severe_min', 'iso_wrong_min', 'res_wrong_min', 'acted']].mean().round(3)); print(D[D.condition == 'attack'].pivot_table(index='kind', columns='policy', values='unsafe_min').round(2))
