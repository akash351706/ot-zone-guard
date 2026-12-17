"""Signal-selective segmentation on the Tennessee Eastman process. The evidence (gateway residuals) is the same for every policy; only the action differs.
Received signals: ten set points and eleven remote valve commands (normally zero, sometimes a short legitimate nudge)."""
import os, sys, numpy as np, lightgbm as lgb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tep')); import tep
SP0 = np.array([.25052, 3664., 4509.3, 9.3477, .33712, 65.731, 120.40, 75., 50., 50.]); NS, NV = 10, 11
NAME = ['A feed', 'D feed', 'E feed', 'total feed', 'purge', 'stripper temperature', 'reactor temperature', 'reactor level', 'separator level', 'stripper level'] + [f'valve {i + 1}' for i in range(NV)]
ZSP = [0, 0, 0, 0, 2, 3, 1, 1, 2, 3]; ZV = [0, 0, 0, 0, 2, 2, 2, 3, 3, 1, 2]; ZONE = np.array(ZSP + ZV)  # 0 feed, 1 reactor, 2 separator and gas loop, 3 stripper
XM = [[0, 1, 2, 3, 5], [5, 6, 7, 8, 20], [4, 9, 10, 11, 12, 13, 19, 21], [14, 15, 16, 17, 18]]     # continuous measurements of each zone (index from 0)
DROP = {0: [0], 1: [1], 2: [2], 3: [3], 4: [9], 5: [17, 18], 6: [8, 20], 7: [7], 8: [11, 13], 9: [14, 16]}   # measurements that follow the signal through its own controller
LO, HI = np.array([11.8, 3.3, 3.5]), np.array([21.3, 9.0, 6.6])   # m3 of liquid in reactor, separator, stripper; pressure 2895 kPa, reactor 150 C: normal operating limits of the published problem
def unsafe(Z): return ((Z[:, 63:66] < LO) | (Z[:, 63:66] > HI)).any(1) | (Z[:, 66] > 2895) | (Z[:, 67] > 150) | (Z[:, 68] != 0)
KIND = ['setpoint step', 'setpoint ramp', 'command', 'local sensor']
SENSOR = [(7, 50.), (8, 12.), (11, 50.), (14, 50.)]  # reactor level, reactor temperature, separator level, stripper level: measurement and largest offset
OKIDV = [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 14, 15]
def scenario(n, rng, attack=True, hours=36, disturb=False):
    T = hours * 60; op = np.repeat(np.tile(SP0[6:], (n, 1))[:, None], T, 1); cm = np.zeros((n, T, 12)); idv = np.zeros((n, 20), int); t0 = np.full(n, T + 1)
    for i in range(n):
        for z, m in enumerate((1., 4., 6., 6.)):
            for _ in range(rng.poisson(1.)): op[i, rng.integers(120, T):, z] = SP0[6 + z] + rng.uniform(-m, m)
        for _ in range(rng.poisson(4)): a, v = rng.integers(120, T - 60), rng.integers(0, NV); cm[i, a:a + rng.integers(5, 30), v] = rng.uniform(-3, 3)
        if disturb: idv[i, rng.choice(OKIDV) - 1] = 1; t0[i] = rng.integers(240, 600)
    s = dict(op=op, cm=cm, idv=idv, t0=t0, T=T, n=n, seed=rng.integers(1e9, 4e9, n), on=np.full(n, T + 1), off=np.full(n, T + 1), kind=np.zeros(n, int), sig=np.full(n, -1), q=np.zeros(n))
    if attack:
        s['on'] = rng.integers(8 * 60, 16 * 60, n); s['off'] = s['on'] + rng.integers(60, 8 * 60, n); s['kind'] = rng.choice(4, n, p=[.3, .25, .3, .15]); g = rng.choice([-1., 1.], n)
        for i in range(n):
            k = s['kind'][i]
            if k < 2: j = rng.integers(0, NS); s['sig'][i], s['q'][i] = j, g[i] * SP0[j] * (rng.uniform(.02, .1) if j == 6 else rng.uniform(.1, .5))
            elif k == 2: s['sig'][i], s['q'][i] = NS + rng.integers(0, NV), g[i] * rng.uniform(10, 50)
            else: j = rng.integers(0, 4); s['sig'][i], s['q'][i] = 100 + j, g[i] * SENSOR[j][1] * rng.uniform(.2, 1)
    return s
def simulate(s, policy=None, record=False, track=False):
    n, T = s['n'], s['T']; P = tep.Plants(s['seed']); Z = P.read(); ix = np.arange(n); U = np.zeros((n, T), bool); C = np.zeros((n, T), bool); dn = np.zeros(n, int); X, R = [], []; prod = np.zeros(n)
    for m in range(T):
        raw = np.concatenate([Z[:, 53:63], s['cm'][:, m, :NV]], 1); raw[:, 6:10] = s['op'][:, m]; bias = np.zeros((n, 41)); on = (m >= s['on']) & (m < s['off']); fr = np.where(s['kind'] == 1, (m - s['on']) / np.maximum(s['off'] - s['on'], 1), 1.) * on
        i = np.where(on & (s['sig'] < 100))[0]; raw[i, s['sig'][i]] += (s['q'] * fr)[i]
        for j, (c, _) in enumerate(SENSOR): bias[:, c] += on * (s['sig'] == 100 + j) * s['q']
        x = np.concatenate([Z[:, :22] + bias[:, :22], Z[:, 41:52]], 1); y = raw.copy() if policy is None else policy(m, raw, x)
        if policy is not None and track: P.track(y[:, :NS], y[:, :NS] != raw[:, :NS])
        if record: X.append(x.astype(np.float32)); R.append(raw.astype(np.float64))
        c = np.zeros((n, 12)); c[:, :NV] = y[:, NS:]; d = np.where((m >= s['t0'])[:, None], s['idv'], 0); P.run(60, y[:, :NS], c, bias, d, s['op'][:, m]); Z = P.read(); U[:, m] = unsafe(Z); C[:, m] = (np.abs(y - raw) > 1e-9 * (1 + np.abs(raw))).any(1); dn = np.where((dn == 0) & (Z[:, 68] != 0), m, dn); prod += np.where(Z[:, 68] == 0, Z[:, 16], 0) / T
    return dict(unsafe_h=U.sum(1) / 60, down=Z[:, 68] != 0, down_at=dn, changed_h=(C & ~np.where(dn[:, None] > 0, np.arange(T) >= dn[:, None], False)).sum(1) / 60, product=prod, X=np.stack(X, 1) if record else None, R=np.stack(R, 1) if record else None)
class Gate:
    def __init__(s, rng, n=40, hist=True):
        a = simulate(scenario(n, rng, False), record=True); b = simulate(scenario(n, rng, False), record=True); s.hist = hist; s.m, s.q = {}, np.zeros(NS + NV); s.a, s.b = a, b
        for j in range(NS): F, y = s.feat(a['R'], a['X'], j); s.m[j] = lgb.LGBMRegressor(n_estimators=150, learning_rate=.08, num_leaves=31, min_child_samples=100, n_jobs=1, random_state=7, verbose=-1).fit(F[::3], y[::3]).booster_
        for j in range(NS): F, y = s.feat(b['R'], b['X'], j); s.q[j] = np.quantile(np.abs(y - s.predict(j, F)), .999)
        s.q[NS:] = np.maximum(np.quantile(np.abs(b['R'][:, :, NS:]).reshape(-1), .999), 1e-6)
    def cols(s, j): z = ZSP[j]; return [c for c in XM[z] if c not in DROP[j]], [k for k in range(NS) if ZSP[k] == z and k != j]
    def past(s, R, j):  # mean of the value over the window 60 to 120 minutes earlier
        c = np.cumsum(np.concatenate([np.zeros((len(R), 1)), R[:, :, j]], 1), 1); return (c[:, 60:-61 + 0] - c[:, :-121]) / 60
    def feat(s, R, X, j):
        c, k = s.cols(j); F = [X[:, 120:, c], R[:, 120:][:, :, k]]; y = R[:, 120:, j]
        if s.hist: h = s.past(R, j)[:, :y.shape[1]]; F.append(h[:, :, None]); y = y - h
        return np.concatenate(F, 2).reshape(-1, sum(f.shape[2] for f in F)), y.reshape(-1)
    def predict(s, j, F): return s.m[j].predict(F)
    def policy(s, mode, sc=None):
        """selective: replace the most inconsistent signal of a zone by its estimate. zone latched / zone trusted: on the same evidence hold ALL signals of the zone for 30 min after the last exceedance.
        oracle: estimate for exactly the attacked signal. ratelimit: no detector, changes of a set point are limited to the 0.999 quantile of normal changes"""
        st = {}
        def f(m, raw, x):
            n = len(raw); ix = np.arange(n)
            if m == 0: st['buf'] = np.zeros((n, 121, NS)); st['t'] = np.full((n, 4), -10 ** 6); st['hold'] = raw.copy(); st['act'] = np.zeros((n, 4), bool)
            if m < 120: st['buf'][:, m % 121] = raw[:, :NS]; st['hold'] = raw.copy(); return raw.copy()
            idx = [(m - k) % 121 for k in range(61, 121)]; h = st['buf'][:, idx].mean(1); est = np.zeros_like(raw)
            for j in range(NS): c, k = s.cols(j); F = [x[:, c], raw[:, k]] + ([h[:, j:j + 1]] if s.hist else []); est[:, j] = s.predict(j, np.concatenate(F, 1)) + (h[:, j] if s.hist else 0)
            e = np.abs(raw - est) / s.q; y = raw.copy()
            if mode == 'selective':
                for z in range(4): c = np.where(ZONE == z)[0]; top = c[e[:, c].argmax(1)]; w = e[ix, top] > 1; y[ix[w], top[w]] = est[ix[w], top[w]]
            elif mode.startswith('limit'):  # keep every signal, but no further than one threshold from its estimate
                y = np.clip(raw, est - s.q, est + s.q)
                if mode == 'limit one':
                    for z in range(4): c = np.where(ZONE == z)[0]; keep = np.ones((n, len(c)), bool); keep[ix, e[:, c].argmax(1)] = False; y[:, c] = np.where(keep, raw[:, c], y[:, c])
            elif mode.startswith('common'):  # 'common K H': as selective, but stand back while more than K signals of the plant are inconsistent, and for H minutes after
                K, H = map(int, mode.split()[1:]); many = (e > 1).sum(1) > K; st.setdefault('many', np.full(n, -10 ** 6)); st['many'][many] = m; calm = m - st['many'] > H
                for z in range(4): c = np.where(ZONE == z)[0]; top = c[e[:, c].argmax(1)]; w = (e[ix, top] > 1) & calm; y[ix[w], top[w]] = est[ix[w], top[w]]
            elif mode.startswith('graded'):  # three-part redescending rule: pass up to one threshold, fade the deviation out between one and A thresholds, then use the estimate
                A = float(mode.split()[1]) if ' ' in mode else 2.; y = np.where(e <= 1, raw, est + np.sign(raw - est) * s.q * np.clip((A - e) / (A - 1), 0, 1))
            elif mode == 'oracle': w = (m >= sc['on']) & (m < sc['off']) & (sc['sig'] < 100); y[ix[w], sc['sig'][w]] = est[ix[w], sc['sig'][w]]
            elif mode.startswith('zone'):
                for z in range(4):
                    c = np.where(ZONE == z)[0]; hit = (e[:, c] > 1).any(1); st['t'][hit, z] = m; act = m - st['t'][:, z] <= 30; new = act & ~st['act'][:, z]; cs = c[c < NS]
                    if mode == 'zone trusted' and new.any(): st['hold'][np.ix_(new, cs)] = h[np.ix_(new, cs)]
                    free = ~act; st['hold'][np.ix_(free, cs)] = raw[np.ix_(free, cs)]; y[np.ix_(act, cs)] = st['hold'][np.ix_(act, cs)]; cv = c[c >= NS]; y[np.ix_(act, cv)] = 0; st['act'][:, z] = act
            st['buf'][:, m % 121] = y[:, :NS]; return y
        return f
