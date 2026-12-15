"""Replay zone-segmentation policies over the scores of detect.py. usage: policy.py scores.npz OUT_PREFIX
All policy parameters come from normal data or from the stated cost table; attack labels are read only for scoring."""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
src, out = sys.argv[1:3]; Z = np.load(src); M = list(Z['methods']); N = int(Z['nfiles']); DT = int(Z['dt']); DAY = 86400 / DT; ZN = ['P1', 'P2', 'P3']; rng = np.random.default_rng(7)
lab = [Z[f'lab|{i}'] for i in range(N)]; cal = {m: Z[f'cal|{m}'] for m in M}; te = {m: [Z[f'test|{m}|{i}'] for i in range(N)] for m in M}
def events(y): d = np.diff(np.r_[0, y, 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
def merged(y, gap=60 // DT):  # label flicker shorter than a minute belongs to one attack
    e = events(y); o = []
    for a, b in e:
        if o and a - o[-1][1] < gap: o[-1][1] = b
        else: o.append([a, b])
    return o
# ---------- detection
rows = []
for m in M:
    for z in range(3):
        y = np.concatenate([l[:, z] for l in lab]); s = np.concatenate([t[:, z] for t in te[m]])
        if y.sum() == 0: continue
        thr = np.quantile(cal[m][:, z], .999); hit = tot = 0; dl = []; fa = 0
        for l, t in zip(lab, te[m]):
            a = t[:, z] > thr; ev = merged(l[:, z]); tot += len(ev); mask = np.zeros(len(a), bool)
            for q, r in ev:
                w = np.where(a[q:r])[0]; mask[q:r + 300 // DT] = True
                if len(w): hit += 1; dl.append(w[0])
            fa += len(merged((a & ~mask).astype(int)))
        rows.append(dict(method=m, zone=ZN[z], AUROC=roc_auc_score(y, s), AP=average_precision_score(y, s), prevalence=y.mean(), events=tot, detected=hit, median_delay_s=DT * np.median(dl) if dl else np.nan, false_alarm_episodes_per_day=fa / (len(y) / DAY)))
D = pd.DataFrame(rows); D.to_csv(out + '_detection.csv', index=False)
# ---------- calibrated evidence: conformal tail probability -> Bayes-factor bound -> posterior
def pval(m, z, s): c = np.sort(cal[m][:, z]); return (len(c) - np.searchsorted(c, s, 'left') + 1) / (len(c) + 1)
def evid(p):  # admissible calibrator obtained by integrating k p^(k-1) over k in (0,1); no tuning constant
    p = np.clip(p, 1e-12, 1 - 1e-9); l = np.log(p); return np.where(p > .999, .5, (1 - p + p * l) / (p * l * l))
PRIOR = .002  # assumed fraction of time a zone is under attack; selected on HAI 21.03 and then fixed for HAI 20.07
ROLL, LAG = 4 * 3600 // DT, 600 // DT  # trailing reference: 4 h of scores that are at least 10 min old
from numpy.lib.stride_tricks import sliding_window_view as swv
_rp = {}
def rolling_p(m, f):
    """tail probability against the trailing reference; 1 (no evidence) is never forced: before 1 h of history only the fixed calibration is used"""
    if (m, f) in _rp: return _rp[m, f]
    s = te[m][f]; n = len(s); P = np.zeros((n, 3))
    for z in range(3):
        x = np.r_[np.full(ROLL + LAG, -np.inf), s[:, z]].astype(np.float32); W = swv(x, ROLL)
        for a in range(0, n, 2000):
            b = min(n, a + 2000); ref = W[a:b]; c = (ref >= s[a:b, z, None]).sum(1); k = np.isfinite(ref).sum(1); P[a:b, z] = np.where(k >= 3600 // DT, (c + 1) / (k + 1), 0)
    _rp[m, f] = P; return P
def posterior(m, f, prior=PRIOR, roll=False): e = np.stack([evid(np.maximum(pval(m, z, te[m][f][:, z]), rolling_p(m, f)[:, z] if roll else 0)) for z in range(3)], 1); o = e * prior / (1 - prior); return o / (1 + o)
# cost units: one unit = one second of an unprotected attack on a zone of consequence 1
CONS = np.array([1.0, .8, .4]); COST = dict(restrict=np.array([.02, .02, .01]), isolate=np.array([.12, .10, .04])); ETA = dict(restrict=.6, isolate=1.0); HOLD = 120 // DT
def hold(a):  # an action stays at least HOLD seconds after its last trigger (no chattering)
    o = a.copy()
    for lv in (1, 2):
        i = np.where(a == lv, np.arange(len(a)), -10 ** 9); last = np.maximum.accumulate(i); o = np.where((np.arange(len(a)) - last <= HOLD), np.maximum(o, lv), o)
    return o
def actions(P, cons, scale, two=False):
    A = np.zeros(P.shape, np.int8)
    for z in range(3):
        L = P[:, z] * cons[z]; c0 = L; c1 = L * (1 - ETA['restrict']) + scale * COST['restrict'][z] if not two else np.full(len(L), np.inf); c2 = scale * COST['isolate'][z] * np.ones(len(L))
        A[:, z] = hold(np.argmin(np.stack([c0, c1, c2], 1), 1).astype(np.int8))
    return A
def score(A, cons=CONS, scale=1.0):
    r = dict(loss=0., harm=0., interv=0., att=0, cont=0., iso_fp=0, res_fp=0, wrong=0, ev=0, evhit=0, sec=0)
    for a, l in zip(A, lab):
        r['sec'] += len(a); anyatt = l.max(1) > 0
        for z in range(3):
            y = l[:, z] > 0; prot = np.select([a[:, z] == 1, a[:, z] == 2], [ETA['restrict'], 1.0], 0.0)
            r['harm'] += cons[z] * (y * (1 - prot)).sum(); r['interv'] += scale * (COST['restrict'][z] * (a[:, z] == 1) + COST['isolate'][z] * (a[:, z] == 2)).sum()
            r['att'] += y.sum(); r['cont'] += (y * prot).sum(); r['iso_fp'] += ((a[:, z] == 2) & ~y).sum(); r['res_fp'] += ((a[:, z] == 1) & ~y).sum(); r['wrong'] += ((a[:, z] == 2) & ~y & anyatt).sum()
            for q, w in merged(l[:, z]): r['ev'] += 1; r['evhit'] += bool((a[q:w, z] > 0).any())
    for k in ('sec', 'harm', 'interv', 'att', 'cont', 'iso_fp', 'res_fp', 'wrong'): r[k] *= DT
    d = r['sec'] / 86400; return dict(cost_per_day=(r['harm'] + r['interv']) / d, harm_per_day=r['harm'] / d, intervention_per_day=r['interv'] / d, contained=r['cont'] / r['att'], events=r['ev'], events_contained=r['evhit'], false_isolation_min_per_day=r['iso_fp'] / 60 / d, false_restrict_min_per_day=r['res_fp'] / 60 / d, wrong_zone_isolation_min=r['wrong'] / 60)
def fixed(m, q, plant=False, roll=False):
    A = []; th = np.quantile(cal[m], q, 0); pc = (cal[m] / th).max(1); pt = np.quantile(pc, q)
    for f, t in enumerate(te[m]):
        a = np.stack([(t / th).max(1) > pt] * 3, 1) if plant else t > th
        if roll: a = a & (rolling_p(m, f) <= 1 - q + 1e-4)
        A.append(np.stack([hold(a[:, z].astype(np.int8) * 2) for z in range(3)], 1))
    return A
QS = [.99, .995, .999, .9995, .9999]
def policies(m, cons=CONS, scale=1.0, prior=PRIOR):
    P = [posterior(m, f, prior) for f in range(N)]; PR = [posterior(m, f, prior, True) for f in range(N)]; o = {'No segmentation': [np.zeros(l.shape, np.int8) for l in lab]}
    o['Plant-wide isolation (q=0.999)'] = fixed(m, .999, True); o['Zone isolation (q=0.999)'] = fixed(m, .999)
    o['Zone isolation (best q in hindsight)'] = min((fixed(m, q) for q in QS), key=lambda A: score(A, cons, scale)['cost_per_day'])
    o['Risk-aware, two actions'] = [actions(p, cons, scale, True) for p in P]; o['Risk-aware, three actions'] = [actions(p, cons, scale) for p in P]
    o['Zone isolation (q=0.999) + rolling recalibration'] = fixed(m, .999, roll=True); o['Risk-aware, three actions + rolling recalibration'] = [actions(p, cons, scale) for p in PR]
    o['Oracle labels'] = [np.where(l > 0, 2, 0).astype(np.int8) for l in lab]; return o
R = []; keep = {}
for m in M:
    for n, A in policies(m).items(): R.append(dict(detector=m, policy=n, **score(A))); keep[m, n] = A
R = pd.DataFrame(R); R.to_csv(out + '_policy.csv', index=False)
# ---------- uncertainty: resample 1-hour blocks
def blocks(A):
    o = []
    for a, l in zip(A, lab):
        c = np.zeros(len(a))
        for z in range(3):
            y = l[:, z] > 0; prot = np.select([a[:, z] == 1, a[:, z] == 2], [.6, 1.], 0.); c += CONS[z] * y * (1 - prot) + COST['restrict'][z] * (a[:, z] == 1) + COST['isolate'][z] * (a[:, z] == 2)
        o += [c[i:i + 3600 // DT].mean() * 86400 for i in range(0, len(c) - 1800 // DT, 3600 // DT)]
    return np.array(o)
MAIN = 'GBM-zone'; REF = 'Risk-aware, three actions'; b = {n: blocks(keep[MAIN, n]) for n in ['No segmentation', 'Plant-wide isolation (q=0.999)', 'Zone isolation (q=0.999)', 'Zone isolation (best q in hindsight)', 'Risk-aware, two actions', 'Risk-aware, three actions', 'Zone isolation (q=0.999) + rolling recalibration', 'Risk-aware, three actions + rolling recalibration']}
ref = b[REF]; n = len(ref); ix = rng.integers(0, n, (5000, n)); T = {k: dict(diff=float((v - ref).mean()), lo=float(np.quantile((v - ref)[ix].mean(1), .025)), hi=float(np.quantile((v - ref)[ix].mean(1), .975)), blocks=n) for k, v in b.items() if k != REF}
# ---------- sensitivity
Q = []
for sc in (.125, .25, .5, 1, 2, 4):
    for nme, A in policies(MAIN, CONS, sc).items(): Q.append(dict(study='intervention cost', value=sc, policy=nme, **score(A, CONS, sc)))
for pr in (.0005, .001, .002, .005, .02):
    for nme, A in policies(MAIN, CONS, 1, pr).items():
        if 'Risk' in nme: Q.append(dict(study='prior', value=pr, policy=nme, **score(A)))
pd.DataFrame(Q).to_csv(out + '_sensitivity.csv', index=False)
exc = {ZN[z]: {str(q): float(np.mean(np.concatenate([(t[:, z] > np.quantile(cal[MAIN][:, z], q))[l.max(1) == 0] for t, l in zip(te[MAIN], lab)]))) for q in (.99, .999)} for z in range(3)}
json.dump(dict(tests=T, seconds=dict(zip(M, map(float, Z['seconds']))), attack_free_exceedance=exc), open(out + '_summary.json', 'w'), indent=1)
pd.set_option('display.width', 250); print(D.round(3).to_string()); print(R.round(3).to_string()); print(json.dumps(T, indent=0)); print(exc); print(pd.DataFrame(Q).pivot_table(index=['study', 'value'], columns='policy', values='cost_per_day').round(1).to_string())
