"""Reduced-order three-zone plant (boiler, turbine, water) in normalised units, vectorised over runs, with conduits that can be restricted or closed.
Isolation is physical here: a closed conduit stops remote commands AND the feed-forward measurements that good control relies on."""
import numpy as np
TAGS = {0: ['Psp', 'P', 'Lb', 'Fd', 'Fa', 'Wd', 'Wa', 'Qff', 'T'], 1: ['Nsp', 'N', 'Vd', 'Va', 'Q', 'Dff', 'Vib'], 2: ['Lsp', 'Lt', 'Md', 'Ma', 'Wff', 'Pr']}
COLS = [f'P{z + 1}_{t}' for z in TAGS for t in TAGS[z]]; IX = {c: i for i, c in enumerate(COLS)}; ZCOL = [[i for i, c in enumerate(COLS) if c.startswith(f'P{z + 1}_')] for z in range(3)]
BAND = np.array([.06, .18, .025, .15])  # operating limits on pressure, drum level, speed, tank level (deviation from the true target)
ATT = ['setpoint', 'command', 'measurement', 'local']  # first three arrive through the conduit; 'local' is already inside the zone
def scenario(n, T, rng, attack=True, drift=0.):
    """load demand by run, attack description and plant ageing"""
    t = np.arange(T); D = np.zeros((n, T))
    for i in range(n):
        k = np.sort(rng.integers(0, T, rng.integers(4, 9))); lv = rng.uniform(.72, 1., len(k) + 1); tgt = lv[np.searchsorted(k, t, side='right')]; d = tgt[0]; rate = rng.uniform(.0004, .0012)
        step = np.clip(tgt, None, None); o = np.empty(T)
        for j in range(T): d += np.clip(step[j] - d, -rate, rate); o[j] = d
        D[i] = o
    s = dict(D=D, start=np.full(n, T + 1), end=np.full(n, T + 1), zone=np.zeros(n, int), kind=np.zeros(n, int), size=np.zeros(n), sign=np.ones(n), eff=1 - drift * rng.uniform(.5, 1, n), bias=drift * rng.normal(0, .15, (n, 3)), seed=int(rng.integers(1 << 31)))
    if attack: s['start'] = rng.integers(2400, T - 2400, n); s['end'] = s['start'] + rng.integers(300, 1500, n); s['zone'] = rng.integers(0, 3, n); s['kind'] = rng.choice(4, n, p=[.3, .25, .25, .2]); s['size'] = rng.uniform(.5, 1.5, n); s['sign'] = rng.choice([-1., 1.], n)
    return s
def simulate(s, policy=None, every=5, record=True, trusted=False):
    """policy(k, X) -> action array (n, 3) with 0 allow, 1 restrict, 2 isolate; called every `every` seconds on the tag values that the monitor sees"""
    D = s['D']; n, T = D.shape; r = np.random.default_rng(s['seed']); P = .7 + .3 * D[:, 0]; Lb = np.full(n, .5); N = np.ones(n); Lt = np.full(n, .5); F = D[:, 0].copy(); W = F.copy(); V = D[:, 0] / P; M = W.copy(); Te = P.copy(); iP, iL, iN, iT = (np.zeros(n) for _ in range(4))
    A = np.zeros((n, 3), int); held = np.zeros((n, 3)); sp = np.stack([P, np.ones(n), np.full(n, .5)], 1); ff = np.stack([F, D[:, 0], W], 1); last_sp, last_ff = sp.copy(), ff.copy(); X = np.zeros((n, T // every, len(COLS)), np.float32) if record else None; dev = np.zeros((n, T // every, 4), np.float32); act = np.zeros((n, T // every, 3), np.int8); trip = np.zeros(n, bool); mag = np.array([[.10, .05, .25], [.22, .20, .40], [.12, .12, .30], [.09, .045, .25]])
    hist_sp, hist_ff = np.zeros((60, n, 3)), np.zeros((60, n, 3)); prev = np.zeros((n, 3), int)
    for k in range(T):
        d = D[:, k]; on = (k >= s['start']) & (k < s['end']); z = s['zone']; q = s['sign'] * s['size'] * mag[s['kind'], z]; kind = s['kind']
        Pt = .7 + .3 * d; true_sp = np.stack([Pt, np.ones(n), np.full(n, .5)], 1); Q = V * P; true_ff = np.stack([Q, d, W], 1)
        rem_sp, rem_ff = true_sp.copy(), true_ff.copy(); i = np.where(on & (kind == 0))[0]; rem_sp[i, z[i]] += q[i]; i = np.where(on & (kind == 2))[0]; rem_ff[i, z[i]] += 2 * q[i]
        open_sp, open_ff = A == 0, A <= 1; last_sp = np.where(open_sp, rem_sp, last_sp); last_ff = np.where(open_ff, rem_ff, last_ff)
        if trusted:  # local fallback: mean of what the conduit delivered 10 to 20 minutes before the action began, not the last value received
            if k % 20 == 0: hist_sp[(k // 20) % 60], hist_ff[(k // 20) % 60] = rem_sp, rem_ff
            b = [(k // 20 - j) % 60 for j in range(30, 60)]
            if k >= 1200:
                new = (A >= 1) & (prev == 0); last_sp = np.where(new, hist_sp[b].mean(0), last_sp) if new.any() else last_sp
                new = (A == 2) & (prev < 2); last_ff = np.where(new, hist_ff[b].mean(0), last_ff) if new.any() else last_ff
            prev = A.copy()
        cmd = np.zeros((n, 3)); i = np.where(on & (kind == 1) & (A[np.arange(n), z] == 0))[0]; cmd[i, z[i]] = q[i]
        sens = np.stack([P, N, Lt], 1) + r.normal(0, 1, (n, 3)) * [.003, .001, .004] + s['bias'] * [.02, .004, .03]; i = np.where(on & (kind == 3))[0]; sens[i, z[i]] += q[i]; Lm = Lb + r.normal(0, .004, n)
        e = last_sp[:, 0] - sens[:, 0]; iP = np.clip(iP + e / 400, -.3, .3); Fd = np.clip(last_ff[:, 0] + 1.6 * e + iP + cmd[:, 0], 0, 1.3); e = .5 - Lm; iL = np.clip(iL + e / 900, -.3, .3); Wd = np.clip(last_ff[:, 0] + 1.2 * e + iL, 0, 1.3)
        e = last_sp[:, 1] - sens[:, 1]; iN = np.clip(iN + e / 25, -.4, .4); Vd = np.clip(last_ff[:, 1] / np.maximum(Pt, .5) + 4 * e + iN + cmd[:, 1], 0, 1.4); e = last_sp[:, 2] - sens[:, 2]; iT = np.clip(iT + e / 1500, -.3, .3); Md = np.clip(last_ff[:, 2] + 1.0 * e + iT + cmd[:, 2], 0, 1.4)
        F += (Fd - F) / 12; W += (np.minimum(Wd, 1.3 * np.clip(Lt / .1, 0, 1)) - W) / 8; V += (Vd - V) / 4; M += (Md - M) / 8; Q = V * P
        P = np.clip(P + (F * s['eff'] - Q) / 120, .2, 1.8); Lb = np.clip(Lb + (W - Q) / 260, 0, 1); N = np.clip(N + (Q - d * N) / 22, 0, 1.6); Lt = np.clip(Lt + (M - W) / 420, 0, 1); Te += (P - Te) / 60
        if k % every == 0:
            j = k // every; nz = r.normal(0, .003, (n, 12)); x = np.stack([last_sp[:, 0], sens[:, 0], Lm, Fd, F + nz[:, 0], Wd, W + nz[:, 1], last_ff[:, 0] + nz[:, 2], Te + nz[:, 3], last_sp[:, 1], sens[:, 1], Vd, V + nz[:, 4], Q + nz[:, 5], last_ff[:, 1], .3 * N + .1 * Q + nz[:, 6], last_sp[:, 2], sens[:, 2], Md, M + nz[:, 7], last_ff[:, 2] + nz[:, 8], .5 * M ** 2 + nz[:, 9]], 1)
            if record: X[:, j] = x
            dev[:, j] = np.abs(np.stack([P - Pt, Lb - .5, N - 1, Lt - .5], 1)) / BAND; act[:, j] = A
            if policy is not None: A = policy(j, x)
    return X, dev, act
