"""Third closed-loop study: the plant of plant.py with (1) legitimate operator changes and commands, (2) a slow 'ramp' attack, (3) randomly altered plant
constants, and (4) a gateway at each zone that can act on single signals instead of the whole conduit. Limits are measured from the legitimate target."""
import numpy as np
from plant import TAGS, COLS, IX, ZCOL, BAND
SIG = ['P1.sp', 'P2.sp', 'P3.sp', 'P1.ff', 'P2.ff', 'P3.ff', 'P1.cmd', 'P2.cmd', 'P3.cmd', 'P1.pv', 'P2.pv', 'P3.pv']  # what a zone controller receives; the last three are its own sensors
KIND = ['setpoint step', 'setpoint ramp', 'command', 'measurement', 'local sensor']
MAG = np.array([[.10, .05, .25], [.10, .05, .25], [.22, .20, .40], [.24, .24, .24], [.09, .045, .25]])
C0 = dict(tF=12., tW=8., tV=4., tM=8., cP=120., cL=260., cN=22., cT=420., kP=1.6, kL=1.2, kN=4., kT=1.)
def constants(rng, spread): return {k: v * np.exp(rng.uniform(-spread, spread)) for k, v in C0.items()}
def scenario(n, T, rng, attack=True, drift=0.):
    D = np.zeros((n, T)); OF = np.zeros((n, T, 3), np.float32); OC = np.zeros((n, T, 3), np.float32)
    for i in range(n):
        k = np.sort(rng.integers(0, T, rng.integers(4, 9))); lv = rng.uniform(.72, 1., len(k) + 1); tg = lv[np.searchsorted(k, np.arange(T), side='right')]; rate = rng.uniform(.0004, .0012); d = tg[0]
        for j in range(T): d += min(max(tg[j] - d, -rate), rate); D[i, j] = d
        for z, m in enumerate((.03, .01, .06)):  # an operator changes a target or nudges a valve about once per run and zone
            for _ in range(rng.poisson(.8)): OF[i, rng.integers(900, T):, z] = rng.uniform(-m, m)
            for _ in range(rng.poisson(.5)): a = rng.integers(900, T - 300); OC[i, a:a + rng.integers(60, 240), z] = rng.uniform(-.06, .06)
    s = dict(D=D, OF=OF, OC=OC, start=np.full(n, T + 1), end=np.full(n, T + 1), zone=np.zeros(n, int), kind=np.zeros(n, int), size=np.zeros(n), sign=np.ones(n), eff=1 - drift * rng.uniform(.5, 1, n), bias=drift * rng.normal(0, .15, (n, 3)), seed=int(rng.integers(1 << 31)))
    if attack: s['start'] = rng.integers(2400, T - 2400, n); s['end'] = s['start'] + rng.integers(300, 1500, n); s['zone'] = rng.integers(0, 3, n); s['kind'] = rng.integers(0, 5, n); s['size'] = rng.uniform(.5, 1.5, n); s['sign'] = rng.choice([-1., 1.], n)
    return s
def simulate(s, zone_policy=None, gate=None, every=5, record=False, trusted=False, c=C0):
    """zone_policy(j, x) -> (n, 3) actions 0 allow, 1 restrict, 2 isolate. gate(j, raw, x) -> function f(raw) giving the values handed to the controllers until the next call"""
    D = s['D']; n, T = D.shape; r = np.random.default_rng(s['seed']); P = .7 + .3 * D[:, 0]; Lb = np.full(n, .5); N = np.ones(n); Lt = np.full(n, .5); F = D[:, 0].copy(); W = F.copy(); V = D[:, 0] / P; M = W.copy(); Te = P.copy(); iP, iL, iN, iT = (np.zeros(n) for _ in range(4))
    A = np.zeros((n, 3), int); prev = A.copy(); last_sp = np.stack([P, np.ones(n), np.full(n, .5)], 1); last_ff = np.stack([F, D[:, 0], W], 1); hs, hf = np.zeros((60, n, 3)), np.zeros((60, n, 3)); R = np.zeros((n, T // every, 12), np.float32) if record else None; X = np.zeros((n, T // every, len(COLS)), np.float32) if record else None
    dev = np.zeros((n, T // every, 4), np.float32); sub = np.zeros((n, T // every), np.float32); f = lambda a: a; ix = np.arange(n); z = s['zone']; kind = s['kind']; q = s['sign'] * s['size'] * MAG[kind, z]; dur = s['end'] - s['start']
    for k in range(T):
        d = D[:, k]; on = (k >= s['start']) & (k < s['end']); Pt = .7 + .3 * d + s['OF'][:, k, 0]; tsp = np.stack([Pt, 1 + s['OF'][:, k, 1], .5 + s['OF'][:, k, 2]], 1); Q = V * P
        raw = np.concatenate([tsp, np.stack([Q, d, W], 1) + r.normal(0, .003, (n, 3)), s['OC'][:, k], np.stack([P, N, Lt], 1) + r.normal(0, 1, (n, 3)) * [.003, .001, .004] + s['bias'] * [.02, .004, .03]], 1)
        for g, (kk, off) in enumerate(((0, 0), (1, 0), (2, 6), (3, 3), (4, 9))):
            i = np.where(on & (kind == kk))[0]
            if len(i): raw[i, off + z[i]] += q[i] * ((k - s['start'][i]) / dur[i] if kk == 1 else 1)
        if zone_policy is None: y = f(raw)
        else:
            y = raw.copy(); last_sp = np.where(A == 0, raw[:, :3], last_sp); last_ff = np.where(A <= 1, raw[:, 3:6], last_ff)
            if trusted:
                if k % 20 == 0: hs[(k // 20) % 60], hf[(k // 20) % 60] = raw[:, :3], raw[:, 3:6]
                if k >= 1200:
                    b = [(k // 20 - j) % 60 for j in range(30, 60)]; e1 = (A >= 1) & (prev == 0); e2 = (A == 2) & (prev < 2)
                    if e1.any(): last_sp = np.where(e1, hs[b].mean(0), last_sp)
                    if e2.any(): last_ff = np.where(e2, hf[b].mean(0), last_ff)
                prev = A.copy()
            y[:, :3], y[:, 3:6], y[:, 6:9] = last_sp, last_ff, np.where(A == 0, raw[:, 6:9], 0)
        sp, ff, cm, pv = y[:, :3], y[:, 3:6], y[:, 6:9], y[:, 9:]; Lm = Lb + r.normal(0, .004, n)
        e = sp[:, 0] - pv[:, 0]; iP = np.clip(iP + e / 400, -.3, .3); Fd = np.clip(ff[:, 0] + c['kP'] * e + iP + cm[:, 0], 0, 1.3); e = .5 - Lm; iL = np.clip(iL + e / 900, -.3, .3); Wd = np.clip(ff[:, 0] + c['kL'] * e + iL, 0, 1.3)
        e = sp[:, 1] - pv[:, 1]; iN = np.clip(iN + e / 25, -.4, .4); Vd = np.clip(ff[:, 1] / np.maximum(.7 + .3 * ff[:, 1], .5) + c['kN'] * e + iN + cm[:, 1], 0, 1.4); e = sp[:, 2] - pv[:, 2]; iT = np.clip(iT + e / 1500, -.3, .3); Md = np.clip(ff[:, 2] + c['kT'] * e + iT + cm[:, 2], 0, 1.4)
        F += (Fd - F) / c['tF']; W += (np.minimum(Wd, 1.3 * np.clip(Lt / .1, 0, 1)) - W) / c['tW']; V += (Vd - V) / c['tV']; M += (Md - M) / c['tM']; Q = V * P
        P = np.clip(P + (F * s['eff'] - Q) / c['cP'], .2, 1.8); Lb = np.clip(Lb + (W - Q) / c['cL'], 0, 1); N = np.clip(N + (Q - d * N) / c['cN'], 0, 1.6); Lt = np.clip(Lt + (M - W) / c['cT'], 0, 1); Te += (P - Te) / 60
        if k % every == 0:
            j = k // every; nz = r.normal(0, .003, (n, 8)); x = np.stack([sp[:, 0], raw[:, 9], Lm, Fd, F + nz[:, 0], Wd, W + nz[:, 1], ff[:, 0], Te + nz[:, 3], sp[:, 1], raw[:, 10], Vd, V + nz[:, 4], Q + nz[:, 5], ff[:, 1], .3 * N + .1 * Q + nz[:, 6], sp[:, 2], raw[:, 11], Md, M + nz[:, 7], ff[:, 2], .5 * M ** 2 + nz[:, 2]], 1)
            if record: X[:, j], R[:, j] = x, raw
            dev[:, j] = np.abs(np.stack([P - tsp[:, 0], Lb - .5, N - tsp[:, 1], Lt - tsp[:, 2]], 1)) / BAND; sub[:, j] = np.abs(y - raw).max(1) > .01
            if zone_policy is not None: A = zone_policy(j, x)
            elif gate is not None: f = gate(j, raw, x)
    return X, R, dev, sub
