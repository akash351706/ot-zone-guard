"""Second closed-loop experiment (new random runs): what must happen when a conduit closes? Crosses a trusted fallback value with a limit on
the duration of an action. First experiment: the zone models and the decision rule of the paper act on the simulated plant. usage: closed_loop.py RESULTS_DIR
Prior, hold time, smoothing, cost table and quantile are those fixed on HAI 21.03; nothing is tuned here."""
import sys, json, time, numpy as np, pandas as pd, lightgbm as lgb, plant as pl
R, WHICH = sys.argv[1:3]; NT, T, EV = 200, 9000, 5; rng = np.random.default_rng(2026)
t0 = time.time(); Xf = pl.simulate(pl.scenario(40, T, rng, False))[0][:, 120:]; Xc = pl.simulate(pl.scenario(40, T, rng, False))[0][:, 120:]; f = Xf.reshape(-1, Xf.shape[2])[::2]; mu, sd = f.mean(0), f.std(0) + 1e-6; var = [i for i in range(f.shape[1]) if len(np.unique(f[:2000, i])) > 20]
MD = {}
for z in range(3):
    for j in [c for c in pl.ZCOL[z] if c in var]:
        p = [c for c in pl.ZCOL[z] if c != j]; MD[j] = (z, p, lgb.LGBMRegressor(n_estimators=120, learning_rate=.1, num_leaves=31, subsample=.7, subsample_freq=1, colsample_bytree=.7, min_child_samples=50, n_jobs=1, random_state=7, verbose=-1).fit((f[:, p] - mu[p]) / sd[p], (f[:, j] - mu[j]) / sd[j]).booster_)
def resid(x): x = (x - mu) / sd; return np.stack([np.abs(x[:, j] - m.predict(x[:, p])) for j, (z, p, m) in MD.items()], 1)
zone = np.array([v[0] for v in MD.values()]); rc = resid(Xc.reshape(-1, Xc.shape[2])).reshape(len(Xc), -1, len(MD)); c = np.cumsum(np.concatenate([np.zeros((len(rc), 1, len(MD))), rc], 1), 1); sm = (c[:, 6:] - c[:, :-6]) / 6; a = sm.reshape(-1, len(MD)); med = np.median(a, 0); hi = np.quantile(a, .99, 0) - med + 1e-3
top = lambda s: np.stack([np.sort(s[:, zone == z], 1)[:, -3:].mean(1) for z in range(3)], 1); CS = np.sort(top((a - med) / hi), 0); thr = np.quantile(CS, .999, 0); print('trained', len(MD), 'models', round(time.time() - t0), 's', flush=True)
PRIOR, CONS, CR, CI, ETA, HOLD, CAP, REST = .002, np.array([1, .8, .4]), np.array([.02, .02, .01]), np.array([.12, .10, .04]), .6, 24, 120, 24
def belief(S):
    p = np.stack([(len(CS) - np.searchsorted(CS[:, z], S[:, z], 'left') + 1) / (len(CS) + 1) for z in range(3)], 1); p = np.clip(p, 1e-12, 1 - 1e-9); l = np.log(p); b = np.where(p > .999, .5, (1 - p + p * l) / (p * l * l)); o = b * PRIOR / (1 - PRIOR); return o / (1 + o)
class Policy:
    def __init__(s, kind, sc, bounded=False): s.k, s.sc, s.b = kind, sc, bounded; s.run = np.zeros((len(sc['zone']), 3), int); s.cool = np.zeros((len(sc['zone']), 3), int); n = len(sc['zone']); s.buf = []; s.t = np.full((n, 3, 3), -10 ** 6)
    def __call__(s, j, x):
        n = len(x); s.buf = (s.buf + [resid(x)])[-6:]; S = top((np.mean(s.buf, 0) - med) / hi); raw = np.zeros((n, 3), int)
        if j < 120: return raw
        if s.k == 'plant': raw[(S > thr).any(1)] = 2
        elif s.k == 'fixed': raw[S > thr] = 2
        elif s.k == 'oracle': k = j * EV; on = (k >= s.sc['start']) & (k < s.sc['end']); raw[np.where(on)[0], s.sc['zone'][on]] = 2
        else:
            L = belief(S) * CONS; c = np.stack([L, L * (1 - ETA) + CR if s.k == 'risk3' else np.full(L.shape, np.inf), np.broadcast_to(CI, L.shape)]); raw = np.argmin(c, 0)
        for v in (1, 2): s.t[:, :, v][raw == v] = j
        o = np.where(j - s.t[:, :, 2] <= HOLD, 2, np.where(j - s.t[:, :, 1] <= HOLD, 1, 0))
        if s.b:  # an action lasts at most CAP, then the conduit reopens for at least REST before the rule may act again
            s.cool = np.maximum(s.cool - 1, 0); o = np.where(s.cool > 0, 0, o); s.run = np.where(o > 0, s.run + 1, 0); hit = s.run >= CAP; s.cool[hit] = REST; s.run[hit] = 0; s.t[hit] = -10 ** 6; o = np.where(hit, 0, o)
        return o
rows = []
for cond, (att, dr) in {'attack': (True, 0.), 'attack, aged plant': (True, .04), 'normal': (False, 0.), 'normal, aged plant': (False, .04)}.items():
    if WHICH not in (cond.split(',')[0], 'all'): continue
    n0 = NT if att else NT // 2; sc = pl.scenario(n0, T, np.random.default_rng(9100 + int(dr * 100) + att), att, dr); todo = [('none', False, False)] + [(k, t, b) for k in ('fixed', 'risk2', 'risk3') for t in (False, True) for b in (False, True)] + ([('oracle', False, False), ('oracle', True, False)] if att else [])
    for k, tr, bo in todo:
        _, dev, act = pl.simulate(sc, None if k == 'none' else Policy(k, sc, bo), EV, False, tr); out = dev > 1; n = len(dev); t = np.arange(dev.shape[1]) * EV; on = (t >= sc['start'][:, None]) & (t < sc['end'][:, None]); tz = np.zeros(act.shape, bool); tz[np.arange(n), :, sc['zone']] = on
        for i in range(n): rows.append(dict(condition=cond, policy=k, trusted=tr, bounded=bo, run=i, kind=pl.ATT[sc['kind'][i]] if att else 'none', zone=int(sc['zone'][i]) if att else -1, unsafe_min=out[i].any(1).sum() * EV / 60, severe_min=(dev[i] > 2).any(1).sum() * EV / 60, iso_wrong_min=((act[i] == 2) & ~tz[i]).sum() * EV / 60, res_wrong_min=((act[i] == 1) & ~tz[i]).sum() * EV / 60, contained=float((act[i][tz[i]] > 0).mean()) if att else np.nan))
        print(cond, k, 'trusted' if tr else 'latched', 'bounded' if bo else 'unbounded', round(np.mean([r['unsafe_min'] for r in rows[-n:]]), 2), round(time.time() - t0), 's', flush=True)
pd.DataFrame(rows).to_csv(f'{R}/closed_loop2_{WHICH}.csv', index=False)
