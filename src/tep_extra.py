"""Three additions on the Tennessee Eastman process, all with the gateway of the second step (seed 555123), unchanged.
usage: tep_extra.py RESULTS_DIR dev|timing|aware|takeover_attack|takeover_fault
aware: an attacker who knows the gateway's model and thresholds. Each minute it computes the gateway's own estimate of one set point
       (from the same inputs and the same history of accepted values) and sends that estimate plus 0.95 of the threshold, in a fixed
       direction, for 4 to 12 h. The value is never inconsistent, so limiting passes it unchanged, but the history the estimate is
       anchored to moves with it.
takeover: a virtual-sensor takeover after Paridari et al.: once a signal is found inconsistent, it is replaced by its estimate for the
       rest of the run (latched), instead of only while it is inconsistent.
timing: wall-clock time of the gateway per value on this machine (2 cores, Python)."""
import sys, time, json, numpy as np, pandas as pd, tep_study as S, tep
sys.argv = sys.argv[:3]; R, W = sys.argv[1:3]
HS = open(__file__.replace('tep_extra.py', 'tep_hybrid.py')).read(); sys.argv.append('x')
exec(HS[HS.index('src = open'):HS.index("R, W = sys.argv")].replace("__file__.replace('tep_hybrid.py', 'tep_confirm3.py')", "__file__.replace('tep_extra.py', 'tep_confirm3.py')"))
exec(HS[HS.index('def hybrid'):HS.index('G = Gate2(555123')]); R, W = sys.argv[1:3]; t = time.time()

def estimates(G, raw, x, h):
    est = np.zeros_like(raw)
    for j in range(S.NS): c, k = G.cols(j); est[:, j] = G.predict(j, np.concatenate([x[:, c], raw[:, k], h[:, j:j + 1]], 1)) + h[:, j]
    return est

def takeover(G):
    st = {}
    def f(m, raw, x):
        n = len(raw)
        if m == 0: st['buf'] = np.zeros((n, 121, S.NS)); st['lat'] = np.zeros(raw.shape, bool)
        if m < 120: st['buf'][:, m % 121] = raw[:, :S.NS]; return raw.copy()
        h = st['buf'][:, [(m - k) % 121 for k in range(61, 121)]].mean(1); est = estimates(G, raw, x, h); e = np.abs(raw - est) / G.q
        st['lat'][:, :S.NS] |= e[:, :S.NS] > 1; y = np.where(st['lat'], est, raw); st['buf'][:, m % 121] = y[:, :S.NS]; return y
    return f

def simulate_aware(s, tgt, sign, frac, G, policy=None):
    n, T = s['n'], s['T']; P = tep.Plants(s['seed']); Z = P.read(); U = np.zeros((n, T), bool); ab = np.zeros((n, 121, S.NS))
    for m in range(T):
        raw = np.concatenate([Z[:, 53:63], s['cm'][:, m, :S.NV]], 1); raw[:, 6:10] = s['op'][:, m]; x = np.concatenate([Z[:, :22], Z[:, 41:52]], 1)
        if m >= 120:
            h = ab[:, [(m - k) % 121 for k in range(61, 121)]].mean(1); est = estimates(G, raw, x, h); on = (m >= s['on']) & (m < s['off'])
            ii = np.where(on)[0]; raw[ii, tgt[ii]] = est[ii, tgt[ii]] + sign[ii] * frac * G.q[tgt[ii]]
        ab[:, m % 121] = raw[:, :S.NS]   # the attacker assumes its values are accepted, which holds for limiting
        y = raw.copy() if policy is None else policy(m, raw, x)
        c = np.zeros((n, 12)); c[:, :S.NV] = y[:, S.NS:]; d = np.where((m >= s['t0'])[:, None], s['idv'], 0); P.run(60, y[:, :S.NS], c, np.zeros((n, 41)), d, s['op'][:, m]); Z = P.read()
        U[:, m] = S.unsafe(Z)
    return dict(unsafe_h=U.sum(1) / 60, down=Z[:, 68] != 0)

G = Gate2(555123, known='all'); print('trained', round(time.time() - t), flush=True)
POL = {'no action': lambda sc: None, 'limit': lambda sc: G.policy('limit', sc), 'selective': lambda sc: G.policy('selective', sc), 'hybrid': lambda sc: hybrid(G, 2), 'zone trusted': lambda sc: G.policy('zone trusted', sc), 'takeover': lambda sc: takeover(G)}
if W == 'timing':
    rng = np.random.default_rng(1); sc = S.scenario(50, rng, True); out = {}
    for nm in ('limit', 'hybrid', 'takeover'):
        f = POL[nm](sc); P = tep.Plants(sc['seed']); Z = P.read(); tt = 0.
        for m in range(240):
            raw = np.concatenate([Z[:, 53:63], sc['cm'][:, m, :S.NV]], 1); raw[:, 6:10] = sc['op'][:, m]; x = np.concatenate([Z[:, :22], Z[:, 41:52]], 1)
            a = time.perf_counter(); y = f(m, raw, x); tt += time.perf_counter() - a if m >= 120 else 0
            c = np.zeros((50, 12)); c[:, :S.NV] = y[:, S.NS:]; P.run(60, y[:, :S.NS], c, np.zeros((50, 41)), np.zeros((50, 20)), sc['op'][:, m]); Z = P.read()
        out[nm] = dict(ms_per_plant_minute=1000 * tt / 120 / 50, ms_per_value=1000 * tt / 120 / 50 / raw.shape[1], values=int(raw.shape[1]))
    json.dump(out, open(f'{R}/tep_timing.json', 'w'), indent=1); print(out)
else:
    rows = []; n, reps = (30, 1) if W == 'dev' else (100, 2)
    conds = ('aware', 'takeover_attack', 'takeover_fault') if W == 'dev' else (W,)
    for c in conds:
        for b in range(reps):
            rng = np.random.default_rng([4343 if W == 'dev' else 888000 + b, ('aware', 'takeover_attack', 'takeover_fault').index(c)])
            if c == 'aware':
                sc = S.scenario(n, rng, True); sc['off'] = np.minimum(sc['on'] + rng.integers(240, 721, n), sc['T'] - 1); tgt = rng.integers(0, S.NS, n); sg = rng.choice([-1., 1.], n)
                sim = lambda p: simulate_aware(sc, tgt, sg, .95, G, p); P = POL
            else:
                sc = S.scenario(n, rng, c == 'takeover_attack', disturb=c == 'takeover_fault'); sim = lambda p: S.simulate(sc, p); P = {k: POL[k] for k in ('no action', 'limit', 'selective', 'takeover')}
            for nm, mk in P.items():
                r = sim(mk(sc)); rows += [dict(condition=c, run=b * n + i, policy=nm, shutdown=bool(r['down'][i]), unsafe_h=r['unsafe_h'][i]) for i in range(n)]
                print(c, b, nm, round(r['down'].mean(), 3), round(r['unsafe_h'].mean(), 2), round(time.time() - t), flush=True)
    pd.DataFrame(rows).to_csv(f'{R}/tep_extra_{W}.csv', index=False)
