"""Confirmation of the signal-selective gateway on new random runs. usage: closed_loop3.py RESULTS_DIR base|aged|altered|evade
altered: 20 plants whose ten time constants and gains are changed at random by up to about +-35%; models are trained on each plant ('own') or taken from the
unchanged plant ('transferred'). evade: the attacker knows the threshold and adds a constant offset just below it. Main method fixed beforehand: 'selective'."""
import sys, time, numpy as np, pandas as pd, lightgbm as lgb, plant2 as pl, gateway as gw
R, WHICH = sys.argv[1:3]; T, EV = 9000, 5; t0 = time.time()
class Zones:
    """the zone monitor and decision rules of the earlier experiments (constants fixed on HAI 21.03)"""
    def __init__(s, X, Xc):
        f = X.reshape(-1, X.shape[2])[::2]; s.mu, s.sd = f.mean(0), f.std(0) + 1e-6; var = [i for i in range(f.shape[1]) if len(np.unique(f[:2000, i])) > 20]; s.M = {}
        for z in range(3):
            for j in [c for c in pl.ZCOL[z] if c in var]:
                p = [c for c in pl.ZCOL[z] if c != j]; s.M[j] = (z, p, lgb.LGBMRegressor(n_estimators=120, learning_rate=.1, num_leaves=31, subsample=.7, subsample_freq=1, colsample_bytree=.7, min_child_samples=50, n_jobs=1, random_state=7, verbose=-1).fit((f[:, p] - s.mu[p]) / s.sd[p], (f[:, j] - s.mu[j]) / s.sd[j]).booster_)
        s.zone = np.array([v[0] for v in s.M.values()]); rc = s.resid(Xc.reshape(-1, Xc.shape[2])).reshape(len(Xc), -1, len(s.M)); c = np.cumsum(np.concatenate([np.zeros((len(rc), 1, len(s.M))), rc], 1), 1); a = ((c[:, 6:] - c[:, :-6]) / 6).reshape(-1, len(s.M)); s.med = np.median(a, 0); s.hi = np.quantile(a, .99, 0) - s.med + 1e-3; s.CS = np.sort(s.top((a - s.med) / s.hi), 0); s.thr = np.quantile(s.CS, .999, 0)
    def resid(s, x): x = (x - s.mu) / s.sd; return np.stack([np.abs(x[:, j] - m.predict(x[:, p])) for j, (z, p, m) in s.M.items()], 1)
    def top(s, a): return np.stack([np.sort(a[:, s.zone == z], 1)[:, -3:].mean(1) for z in range(3)], 1)
    def belief(s, S):
        p = np.stack([(len(s.CS) - np.searchsorted(s.CS[:, z], S[:, z], 'left') + 1) / (len(s.CS) + 1) for z in range(3)], 1); p = np.clip(p, 1e-12, 1 - 1e-9); l = np.log(p); b = np.where(p > .999, .5, (1 - p + p * l) / (p * l * l)); o = b * .002 / .998; return o / (1 + o)
    def policy(s, kind, bounded=False, HOLD=24, CAP=120, REST=24):
        S_ = dict(buf=[])
        def f(j, x):
            n = len(x); S_['buf'] = (S_['buf'] + [s.resid(x)])[-6:]
            if 't' not in S_: S_['t'] = np.full((n, 3), -10 ** 6); S_['run'] = np.zeros((n, 3), int); S_['cool'] = np.zeros((n, 3), int)
            S = s.top((np.mean(S_['buf'], 0) - s.med) / s.hi)
            if j < 120: return np.zeros((n, 3), int)
            on = S > s.thr if kind == 'fixed' else s.belief(S) * np.array([1, .8, .4]) > np.array([.12, .10, .04]); S_['t'][on] = j; o = np.where(j - S_['t'] <= HOLD, 2, 0)
            if bounded:
                S_['cool'] = np.maximum(S_['cool'] - 1, 0); o = np.where(S_['cool'] > 0, 0, o); S_['run'] = np.where(o > 0, S_['run'] + 1, 0); h = S_['run'] >= CAP; S_['cool'][h] = REST; S_['run'][h] = 0; S_['t'][h] = -10 ** 6; o = np.where(h, 0, o)
            return o
        return f
rows = []
def play(sc, todo, cond, plant, c):
    for nm, kw in todo:
        _, _, dev, sub = pl.simulate(sc, c=c, **kw); u = dev > 1; n = len(dev)
        for i in range(n): rows.append(dict(condition=cond, plant=plant, policy=nm, run=i, attack=bool(sc['start'][i] < T), kind=pl.KIND[sc['kind'][i]] if sc['start'][i] < T else 'none', zone=int(sc['zone'][i]), size=float(sc['size'][i]), unsafe_min=u[i].any(1).sum() * EV / 60, severe_min=(dev[i] > 2).any(1).sum() * EV / 60, changed_min=float(sub[i].sum()) * EV / 60))
        print(cond, plant, nm, 'attack' if sc['start'][0] < T else 'normal', round(np.mean([r['unsafe_min'] for r in rows[-n:]]), 2), round(time.time() - t0), 's', flush=True)
def policies(G, Z, sc, att, full=True):
    t = [('no action', {}), ('selective', dict(gate=G.policy('switch', single=True)))]
    if full: t += [('selective, several signals', dict(gate=G.policy('switch'))), ('selective, last value', dict(gate=G.policy('hold', single=True))), ('selective, belief-weighted', dict(gate=G.policy('bayes', single=True))), ('zone, fixed threshold', dict(zone_policy=Z.policy('fixed'))), ('zone, risk rule', dict(zone_policy=Z.policy('risk'))), ('zone, risk rule, trusted', dict(zone_policy=Z.policy('risk'), trusted=True)), ('zone, risk rule, bounded', dict(zone_policy=Z.policy('risk', True)))]
    elif Z is not None: t += [('zone, risk rule, bounded', dict(zone_policy=Z.policy('risk', True)))]
    return t + ([('perfect detection', dict(gate=G.policy('oracle', sc=sc)))] if att else [])
G = gw.Gate(pl.C0, np.random.default_rng(777)); Z = Zones(G.X, G.Xc)
if WHICH in ('base', 'aged'):
    for att in (True, False): sc = pl.scenario(300 if att else 150, T, np.random.default_rng(31000 + att + 10 * (WHICH == 'aged')), att, .04 if WHICH == 'aged' else 0.); play(sc, policies(G, Z, sc, att), WHICH, 0, pl.C0)
if WHICH == 'altered':
    rng = np.random.default_rng(4242)
    for q in range(1, 21):
        c = pl.constants(rng, .3); Gq = gw.Gate(c, np.random.default_rng(800 + q), n=30); Zq = Zones(Gq.X, Gq.Xc)
        for att in (True, False): sc = pl.scenario(50 if att else 25, T, np.random.default_rng(5000 + 2 * q + att), att); play(sc, policies(Gq, Zq, sc, att, False) + [('selective, transferred models', dict(gate=G.policy('switch', single=True)))], 'altered', q, c)
if WHICH == 'evade':
    for kk in (0, 2, 3):
        for z in range(3):
            sc = pl.scenario(40, T, np.random.default_rng(6000 + 10 * kk + z), True); sig = {0: 0, 2: 6, 3: 3}[kk] + z; sc['kind'][:] = kk; sc['zone'][:] = z; sc['end'] = sc['start'] + 2000
            for frac in (.9, 2., 4.): sc['size'] = np.full(40, frac * G.hard[sig] / pl.MAG[kk, z]); play(sc, [('no action', {}), ('selective', dict(gate=G.policy('switch', single=True)))], f'evade {pl.SIG[sig]} x{frac}', 0, pl.C0)
pd.DataFrame(rows).to_csv(f'{R}/closed_loop3_{WHICH}.csv', index=False)
