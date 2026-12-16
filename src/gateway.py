"""Signal-selective gateway. For every received signal a model estimates its value from the OTHER signals and tags of the same zone.
Evidence that the received value is false comes from the paper's chain (residual, tail probability, calibrator, prior). If the signal is genuine the right value is the
received one, otherwise the estimate is the best available; under squared loss the Bayes choice is the belief-weighted mean of the two."""
import numpy as np, lightgbm as lgb, plant2 as pl
PRIOR = .002
def zin(i):
    """inputs allowed for signal i: other signals of the zone and its tags, without the tags that repeat the signal itself or contain its controller's output"""
    z = i % 3; drop = {0: ['Psp', 'Fd'], 1: ['Nsp', 'Vd'], 2: ['Lsp', 'Md']}[z] if i < 3 else {0: ['Qff', 'Fd', 'Wd'], 1: ['Dff', 'Vd'], 2: ['Wff', 'Md']}[z] if i < 6 else {0: ['P', 'Fd'], 1: ['N', 'Vd'], 2: ['Lt', 'Md']}[z]
    return [k for k in pl.ZCOL[z] if pl.COLS[k].split('_')[1] not in drop and pl.COLS[k].split('_')[1] not in {'P', 'N', 'Lt', 'Psp', 'Nsp', 'Lsp', 'Qff', 'Dff', 'Wff'}], [s for s in (z, 3 + z, 9 + z) if s != i]
class Gate:
    def __init__(s, c, rng, n=40, T=9000, drift=0.):
        X, R, _, _ = pl.simulate(pl.scenario(n, T, rng, False), record=True, c=c); Xc, Rc, _, _ = pl.simulate(pl.scenario(n, T, rng, False), record=True, c=c); X, R, Xc, Rc = (a[:, 120:] for a in (X, R, Xc, Rc)); s.m = {}; s.cal = {}; s.X, s.Xc = X, Xc
        for i in list(range(6)) + [9, 10, 11]:
            a, b = zin(i); G = np.concatenate([X[:, :, a], R[:, :, b]], 2).reshape(-1, len(a) + len(b))[::2]; s.m[i] = lgb.LGBMRegressor(n_estimators=120, learning_rate=.1, num_leaves=31, min_child_samples=50, n_jobs=1, random_state=7, verbose=-1).fit(G, R[:, :, i].reshape(-1)[::2]).booster_
        for i in range(12): E = np.abs(Rc[:, :, i] - s.est(Rc.reshape(-1, 12), Xc.reshape(-1, Xc.shape[2]), i).reshape(Rc.shape[:2])); s.cal[i] = np.sort(E.reshape(-1))
        s.hard = np.array([np.quantile(s.cal[i], .999) for i in range(12)])
    def est(s, raw, x, i):
        if 6 <= i < 9: return np.zeros(len(raw))
        a, b = zin(i); return s.m[i].predict(np.concatenate([x[:, a], raw[:, b]], 1))
    def belief(s, e, i):
        c = s.cal[i]; p = (len(c) - np.searchsorted(c, e, 'left') + 1) / (len(c) + 1); p = np.clip(p, 1e-12, 1 - 1e-9); l = np.log(p); B = np.where(p > .999, .5, (1 - p + p * l) / (p * l * l)); o = B * PRIOR / (1 - PRIOR); return o / (1 + o)
    def policy(s, mode, sensors=False, sc=None, every=5, single=False):
        """mode: 'bayes' belief-weighted, 'switch' estimate beyond the 0.999 quantile, 'hold' last accepted value beyond it, 'oracle' estimate exactly during the attack"""
        S = list(range(9)) + ([9, 10, 11] if sensors else []); st = {}
        def gate(j, raw, x):
            n = len(raw); V = raw.copy(); W = np.zeros((n, 12)); last = st.setdefault('a', raw.copy())
            if j < 120: st['a'] = raw.copy(); return lambda r: r
            s.V0 = raw.copy()
            if mode == 'oracle':
                on = (j * every >= sc['start'] - every) & (j * every < sc['end']); sig = np.array([0, 0, 6, 3, 9])[sc['kind']] + sc['zone']
            for i in S:
                v = s.est(raw, x, i); s.V0[:, i] = v; e = np.abs(raw[:, i] - v)
                if mode == 'bayes': W[:, i], V[:, i] = s.belief(e, i), v
                elif mode == 'switch': W[:, i], V[:, i] = e > s.hard[i], v
                elif mode == 'hold': W[:, i], V[:, i] = e > s.hard[i], last[:, i]
                else: W[:, i], V[:, i] = on & (sig == i), v
            if single and mode != 'oracle':  # at most one signal per zone: the one furthest outside its normal range
                K = np.zeros((n, 12))
                for i in S: K[:, i] = np.abs(raw[:, i] - s.V0[:, i]) / s.hard[i]
                for z in range(3):
                    c = [i for i in S if i % 3 == z]; top = np.array(c)[K[:, c].argmax(1)]; keep = np.zeros((n, 12), bool); keep[np.arange(n), top] = True; W[:, c] *= keep[:, c]
            a = raw * (1 - W) + V * W; st['a'] = a; return lambda r: r * (1 - W) + V * W
        return gate
