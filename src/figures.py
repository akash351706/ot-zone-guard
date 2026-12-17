import os, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left', 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); BLUE, GREY, ORANGE, TEAL, LIGHT = '#1F4E9E', '#6B6B6B', '#C8641B', '#1B7F79', '#BDBDBD'
def check(fig, path, w=None): plt.close(fig)
def panel_letter(ax, s, dx=-.18, dy=1.02): ax.text(dx, dy, s, transform=ax.transAxes, fontweight='bold', fontsize=10)
def boxes(ax, B, A):
    """plain block diagram. B: name -> (x, y, w, h, text, colour); A: list of (from, to, label)"""
    from matplotlib.patches import FancyBboxPatch
    for n, (x, y, w, h, t, c) in B.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=c + '18', ec=c, lw=1.1)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7, linespacing=1.3)
    for p, q, (s, e) in A: ax.annotate('', xy=e, xytext=s, arrowprops=dict(arrowstyle='-|>', lw=1, color=GREY, shrinkA=1, shrinkB=1))
    ax.axis('off')

R = ROOT + '/results/'; O = ROOT + '/figures/'; V = {'hai-21.03': 'HAI 21.03 (development)', 'hai-20.07': 'HAI 20.07 (confirmation)'}
fig, ax = plt.subplots(figsize=(7.2, 2.1)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.5); T = [('Zone sensors\nand actuators', GREY), ('Virtual sensors\nresidual per tag,\nzone inputs only', BLUE), ('Zone score\ntail probability vs\nnormal operation', BLUE), ('Attack belief\nbounded evidence\n+ prior', TEAL), ('Zone action\nallow, restrict\nor isolate', ORANGE)]
boxes(ax, {i: (i * 2.06, .55, 1.72, 1.35, t, c) for i, (t, c) in enumerate(T)}, [(0, 0, ((i * 2.06 + 1.72, 1.22), ((i + 1) * 2.06, 1.22))) for i in range(4)]); fig.savefig(O + 'fig1_overview.png'); check(fig, O + 'fig1_overview.png')
P = ['No segmentation', 'Plant-wide isolation (q=0.999)', 'Zone isolation (q=0.999)', 'Zone isolation (best q in hindsight)', 'Risk-aware, two actions', 'Risk-aware, three actions']; N = ['No segmentation', 'Plant-wide isolation', 'Zone isolation, fixed threshold', 'Zone isolation, hindsight threshold', 'Risk-aware, two actions', 'Risk-aware, three actions']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, gridspec_kw=dict(wspace=.12)); y = np.arange(6)[::-1]
for a, (v, t), l in zip(ax, V.items(), 'ab'):
    d = pd.read_csv(f'{R}{v}_policy.csv'); d = d[d.detector == 'GBM-zone'].set_index('policy').loc[P]; a.barh(y, d.harm_per_day, color=ORANGE, height=.62, label='harm from uncontained attack'); a.barh(y, d.intervention_per_day, left=d.harm_per_day, color=LIGHT, hatch='////', edgecolor='white', lw=0, height=.62, label='cost of intervention')
    for i, c in zip(y, d.cost_per_day): a.text(c + 60, i, f'{c / 1000:.2f}k', va='center', fontsize=7.5)
    a.set_yticks(y, N); a.set_xlim(0, 5000); a.set_xticks([0, 1000, 2000, 3000, 4000], ['0', '1k', '2k', '3k', '4k']); a.set_xlabel('Expected cost per day'); a.set_title(t)
panel_letter(ax[0], 'a', dx=-.62); panel_letter(ax[1], 'b', dx=-.04); fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=2, bbox_to_anchor=(.5, -.17)); fig.savefig(O + 'fig2_policy_cost.png'); check(fig, O + 'fig2_policy_cost.png')
M = {'GBM-zone': ('Boosted trees, zone inputs', BLUE, 'o'), 'GBM-plant': ('Boosted trees, plant inputs', TEAL, 's'), 'Ridge-plant': ('Ridge, plant inputs', ORANGE, '^'), 'PCA': ('PCA', GREY, 'D'), 'Autoencoder': ('Autoencoder', '#8F8F8F', 'v')}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=.35))
for j, (a, v) in enumerate(zip(ax[:1], V)): pass
a = ax[0]
for i, (m, (n, c, k)) in enumerate(M.items()):
    q = [pd.read_csv(f'{R}{v}_policy.csv').query('detector==@m and policy=="Risk-aware, three actions"').cost_per_day.iloc[0] for v in V]; a.plot([0, 1], q, color=c, marker=k, lw=2 if m == 'GBM-zone' else 1.1, ms=5, label=n)
ns = [pd.read_csv(f'{R}{v}_policy.csv').query('policy=="No segmentation"').cost_per_day.iloc[0] for v in V]; a.plot([0, 1], ns, color='black', ls=':', lw=1.2, label='No segmentation'); a.set_xticks([0, 1], ['HAI 21.03', 'HAI 20.07']); a.set_xlim(-.15, 1.15); a.set_ylabel('Cost per day, three actions'); a.set_yticks([0, 2000, 4000, 6000, 8000], ['0', '2k', '4k', '6k', '8k']); a.set_title('Detector choice'); a.legend(loc='upper left', fontsize=7); a.set_ylim(0, 14500); a.set_yticks([0, 2000, 4000, 6000, 8000], ['0', '2k', '4k', '6k', '8k'])
a = ax[1]; s = pd.read_csv(R + 'hai-20.07_sensitivity.csv'); s = s[s.study == 'intervention cost']
for p, n, c, k, ls in (('Risk-aware, three actions', 'Risk-aware, three actions', BLUE, 'o', '-'), ('Zone isolation (q=0.999)', 'Zone isolation, fixed', ORANGE, 's', '--'), ('Plant-wide isolation (q=0.999)', 'Plant-wide isolation', GREY, 'D', '-.'), ('No segmentation', 'No segmentation', 'black', None, ':')): q = s[s.policy == p]; a.plot(q.value, q.cost_per_day, color=c, marker=k, ls=ls, ms=4.5, lw=1.4, label=n)
a.set_xscale('log'); a.set_yscale('log'); a.set_xticks([.125, .25, .5, 1, 2, 4], ['1/8', '1/4', '1/2', '1', '2', '4']); a.minorticks_off(); a.set_yticks([1000, 3000, 10000], ['1k', '3k', '10k']); a.set_ylim(700, 60000); a.set_xlabel('Intervention cost, relative to base'); a.set_ylabel('Cost per day, HAI 20.07'); a.set_title('Cost assumption'); a.legend(loc='upper left', fontsize=7)
panel_letter(ax[0], 'a'); panel_letter(ax[1], 'b'); fig.savefig(O + 'fig3_sensitivity.png'); check(fig, O + 'fig3_sensitivity.png')
J = json.load(open(R + 'closed_loop_summary.json')); fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw=dict(wspace=.12), sharey=True)
K = [('none|latched|unbounded', 'No action'), ('fixed|latched|unbounded', 'Fixed threshold, latched'), ('risk3|latched|unbounded', 'Three actions, latched'), ('risk2|latched|unbounded', 'Two actions, latched'), ('risk2|latched|bounded', 'Two actions, latched, bounded'), ('risk2|trusted|unbounded', 'Two actions, trusted fallback'), ('risk2|trusted|bounded', 'Two actions, trusted, bounded'), ('oracle|latched|unbounded', 'Perfect detection, latched'), ('oracle|trusted|unbounded', 'Perfect detection, trusted fallback')]; y = np.arange(len(K))[::-1]
for a, c, t, l in zip(ax, ('attack', 'attack, aged plant'), ('Plant as calibrated', 'Aged plant'), 'ab'):
    for i, (k, n) in zip(y, K):
        v = J['second'][c][k]; co = 'black' if 'none' in k else TEAL if 'oracle' in k else BLUE if 'risk' in k else ORANGE; a.plot([0, v['unsafe']], [i, i], color=LIGHT, lw=1, zorder=1); a.plot(v['unsafe'], i, 'o', color=co, ms=5.5, zorder=3)
        if 'none' not in k: a.plot([v['unsafe'] - v['diff'] + v['lo'], v['unsafe'] - v['diff'] + v['hi']], [i, i], color=co, lw=2, zorder=2)
    a.axvline(J['second'][c][K[0][0]]['unsafe'], color=GREY, ls=':', lw=1); a.set_yticks(y, [n for _, n in K]); a.set_xlim(0, 50); a.set_xlabel('Unsafe minutes per run'); a.set_title(t); panel_letter(a, l, dx=-.72 if l == 'a' else -.04)
fig.savefig(O + 'fig4_closed_loop.png'); check(fig, O + 'fig4_closed_loop.png')
# ---- third closed-loop study
import json as _j, numpy as _np, matplotlib.pyplot as _p, os as _o
_r = _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..'); _S = _j.load(open(_r + '/results/closed_loop3_summary.json')); _p.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
_K = [('zone, fixed threshold', 'Zone isolation, fixed threshold'), ('zone, risk rule', 'Zone isolation, risk rule'), ('zone, risk rule, bounded', 'Zone isolation, bounded'), ('zone, risk rule, trusted', 'Zone isolation, trusted fallback'), ('no action', 'No action'), ('selective, belief-weighted', 'Selective, belief-weighted'), ('selective, last value', 'Selective, last value'), ('selective', 'Selective, model estimate'), ('perfect detection', 'Perfect detection')]
_f, _a = _p.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=.5, width_ratios=[1.15, 1])); _B = _S['base']['attack']; _n = _B['no action']['unsafe']
for _i, (_k, _l) in enumerate(_K):
    _c = '#1F4E9E' if _k == 'selective' else '#C8641B' if _k.startswith('zone') else '#6B6B6B'; _v = _B[_k]; _a[0].plot([_n + _v['lo'], _n + _v['hi']], [_i, _i], color=_c, lw=2, alpha=.5); _a[0].plot(_v['unsafe'], _i, 'o', color=_c, ms=6.5); _a[0].text(max(_v['unsafe'], _n + _v['hi']) + .9, _i, f"{_v['unsafe']:.1f}", va='center', fontsize=7.5)
_a[0].axvline(_n, color='#6B6B6B', ls=':', lw=1); _a[0].set_yticks(range(len(_K)), [l for _, l in _K]); _a[0].set_xlim(0, 34); _a[0].set_xlabel('Unsafe minutes per attack run')
_q = ['setpoint step', 'setpoint ramp', 'command', 'measurement', 'local sensor']; _y = _np.arange(5)[::-1]
for _k, _c, _m, _l, _d in (('no action', '#6B6B6B', 's', 'no action', .22), ('zone, risk rule, trusted', '#C8641B', '^', 'zone isolation, trusted', 0), ('selective', '#1F4E9E', 'o', 'selective', -.22)):
    _x = [_B[_k]['by_kind'][z] for z in _q]; _a[1].hlines(_y + _d, 0, _x, color=_c, lw=1.2, alpha=.5); _a[1].plot(_x, _y + _d, _m, color=_c, ms=5.5, label=_l, clip_on=False)
_a[1].set_yticks(_y, ['Set point,\nstep', 'Set point,\nslow ramp', 'Command', 'Measurement', 'Sensor inside\nthe zone']); _a[1].set_xlim(0, 18); _a[1].set_ylim(-.6, 4.6); _a[1].set_xlabel('Unsafe minutes per attack run'); _a[1].legend(frameon=False, fontsize=7.5, loc='lower left', bbox_to_anchor=(-.1, 1.0), ncol=1)
for _x, _t in zip(_a, 'ab'): _x.text(-.02, 1.03 if _t == 'a' else 1.28, _t, transform=_x.transAxes, fontweight='bold', fontsize=10, ha='right')
_f.savefig(_r + '/figures/fig5_selective.png'); _p.close(_f)
# ---- Tennessee Eastman process
_A, _C = (_j.load(open(_r + f'/results/{q}')) for q in ('tep_summary.json', 'tep2_summary.json')); _K = [('zone latched', 'Zone isolation, last value'), ('zone trusted', 'Zone isolation, trusted value'), ('no action', 'No action'), ('selective', 'Single signal, replaced'), ('limit', 'Single signals, limited')]
_f, _a = _p.subplots(1, 3, figsize=(7.2, 2.5), sharey=True, gridspec_kw=dict(wspace=.1))
for _x, (_k1, _k2, _t) in zip(_a, (('attack', 'attack|all', 'Attack'), ('fault_normal', 'fault_normal|all', 'Process fault, no attack'), ('normal', 'normal|all', 'Undisturbed, no attack'))):
    for _i, (_k, _l) in enumerate(_K):
        _c = '#1F4E9E' if _i > 2 else '#C8641B' if _i < 2 else '#6B6B6B'; _u, _v = 100 * _A[_k1][_k]['share'], 100 * _C[_k2][_k]['share']; _x.plot([_u, _v], [_i, _i], color=_c, lw=1, alpha=.45); _x.plot(_u, _i, 'o', mfc='white', mec=_c, mew=1.4, ms=6.5, clip_on=False, label='trained on undisturbed operation' if _i == 2 else None); _x.plot(_v, _i, 'o', color=_c, ms=6.5, clip_on=False, label='trained with disturbances' if _i == 2 else None)
    _x.set_xlim(0, 50); _x.set_xlabel('Runs ending in shutdown (%)'); _x.set_title(_t, loc='left', fontsize=8.5, pad=4)
_a[0].set_yticks(range(5), [l for _, l in _K]); _a[0].set_ylim(-.5, 4.5); _a[0].legend(frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.12)); _f.savefig(_r + '/figures/fig6_tep.png'); _p.close(_f)
