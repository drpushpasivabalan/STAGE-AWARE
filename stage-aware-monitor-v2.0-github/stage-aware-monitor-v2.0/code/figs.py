"""Figures 4-7 of the revised manuscript from results/summary.json and the per-trace logs."""
import json, glob, gzip, pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.grid': True,
                     'grid.color': '#e6e5e1', 'grid.linewidth': 0.6, 'legend.frameon': False})
S = json.load(open('../results/summary.json'))
C = S['cfg']
COL = {'SA': '#2a78d6', 'CS': '#eb6834', 'SG': '#1baf7a', 'HY': '#eda100', 'DC': '#e87ba4', 'RE': '#008300',
       'AT': '#6250d6', 'AF': '#52514e'}
MK = {'SA': 'o', 'CS': 's', 'SG': '^', 'HY': 'D', 'DC': 'v', 'RE': 'P', 'AT': 'X', 'AF': '*'}
LAB = {'SA': 'Stage-aware (β sweep)', 'CS': 'Coarse-score trigger (q sweep)', 'SG': 'Stage-agnostic evidence (θ sweep)',
       'HY': 'Hybrid stage-aware + sweep', 'DC': 'Duty-cycled (f sweep)', 'RE': 'Random escalation (f sweep)',
       'AT': 'Anomaly-triggered (uncapped)', 'AF': 'Always-full'}
FAM = {'SA': ['SA_b0.05', 'SA_b0.1', 'SA_b0.2', 'SA_b0.4'], 'CS': ['CS_8.0', 'CS_5.0', 'CS_3.0', 'CS_2.0', 'CS_1.5'],
       'SG': ['SG_0.9', 'SG_0.8', 'SG_0.6', 'SG_0.35'], 'HY': ['HY_1440', 'HY_720', 'HY_360'],
       'DC': ['DC_0.05', 'DC_0.1', 'DC_0.15', 'DC_0.2', 'DC_0.3'], 'RE': ['RE_0.05', 'RE_0.1', 'RE_0.15', 'RE_0.2', 'RE_0.3']}


def pts(names, key='pre', pref='', suf=''):
    out = []
    for n in names:
        c = C[pref + n + suf]
        out.append((100 * c['cost_rel'][0], 100 * c['cost_rel'][1], 100 * c[key] if key != 'lead' else c[key],
                    c[key + '_ci']))
    return sorted(out)


# ---------------- Fig. 5: detection before impact vs cost, all operating points ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
for ax, pref, suf, title in ((axs[0], '', '', '(a) Main generator, holdout seeds'),
                             (axs[1], 'ood_', '_frozen', '(b) Independent scenario, frozen thresholds')):
    for f, names in FAM.items():
        if pref and f == 'SA':
            names = ['SA_b0.2']
        if pref:
            names = [n for n in names if (pref + n + suf) in C]
        p = pts(names, 'pre', pref, suf)
        x = [a[0] for a in p]; y = [a[2] for a in p]
        lo = [a[2] - 100 * a[3][0] for a in p]; hi = [100 * a[3][1] - a[2] for a in p]
        ax.errorbar(x, y, yerr=[lo, hi], color=COL[f], marker=MK[f], ms=5, lw=1.6, capsize=0, elinewidth=0.7,
                    label=LAB[f], mec='white', mew=0.6)
    for f, n in (('AT', 'AT'), ('AF', 'AF')):
        c = C[pref + n + suf]
        ax.plot(100 * c['cost_rel'][0], 100 * c['pre'], marker=MK[f], color=COL[f], ms=7, ls='none', label=LAB[f])
    ax.set_xscale('log'); ax.set_xticks([5, 10, 20, 50, 100]); ax.set_xticklabels(['5', '10', '20', '50', '100'])
    ax.set_xlabel('Monitoring cost (% of always-full, log scale)'); ax.set_ylabel('Attacks detected before impact (%)')
    ax.set_ylim(0, 102); ax.set_title(title, fontsize=8.5, loc='left')
axs[0].legend(fontsize=6.3, loc='lower right')
plt.tight_layout(); plt.savefig('../figs/fig5_tradeoff.png', dpi=300); plt.close()

# ---------------- Fig. 4: Tier-2 occupancy ----------------
pol = [('SA_b0.2', 'Stage-aware'), ('SG_0.6', 'Stage-agnostic'), ('CS_3.0', 'Coarse-score'), ('HY_720', 'Hybrid'),
       ('DC_0.15', 'Duty-cycled'), ('RE_0.15', 'Random'), ('AT', 'Anomaly-trig.')]
fig, ax = plt.subplots(figsize=(7.0, 2.6))
x = np.arange(len(pol)); w = 0.38
b = [100 * C[p]['occ_benign_t2'] for p, _ in pol]; a = [100 * C[p]['occ_attack_t2'] for p, _ in pol]
ax.bar(x - w / 2 - 0.01, b, w, color='#9bb9e3', label='Benign devices (whole trace)')
ax.bar(x + w / 2 + 0.01, a, w, color='#2a78d6', label='Attacked devices (after attack start)')
for i in range(len(pol)):
    ax.text(x[i] - w / 2, b[i] + 1.5, f'{b[i]:.1f}', ha='center', fontsize=6.5, color='#52514e')
    ax.text(x[i] + w / 2, a[i] + 1.5, f'{a[i]:.1f}', ha='center', fontsize=6.5, color='#52514e')
ax.set_xticks(x); ax.set_xticklabels([l for _, l in pol]); ax.set_ylabel('Device-time at Tier 2 (%)')
ax.set_ylim(0, 105); ax.legend(fontsize=7, loc='upper right'); ax.grid(axis='x', visible=False)
plt.tight_layout(); plt.savefig('../figs/fig4_occupancy.png', dpi=300); plt.close()

# ---------------- Fig. 6: paired ablation curves (cost-detection, cost-lead) ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
var = [('SA', 'Full controller', '#2a78d6', 'o'), ('noorder', 'Without order gates', '#eb6834', 's'),
       ('nodecay', 'Without evidence decay', '#1baf7a', '^')]
for v, lab, col, mk in var:
    names = [f'{v}_b{b}' for b in (0.05, 0.1, 0.2, 0.4)]
    for ax, key, yl in ((axs[0], 'pre', 'Detected before impact (%)'), (axs[1], 'lead', 'Median lead (min)')):
        p = [(100 * C[n]['cost_rel'][0], 100 * C[n]['cost_rel'][1], C[n][key], C[n][key + '_ci']) for n in names]
        sc = 100 if key == 'pre' else 1
        xx = [q[0] for q in p]; yy = [sc * q[2] for q in p]
        ax.errorbar(xx, yy, xerr=[q[1] for q in p], yerr=[[sc * (q[2] - q[3][0]) for q in p], [sc * (q[3][1] - q[2]) for q in p]],
                    color=col, marker=mk, ms=5, lw=1.6, elinewidth=0.7, label=lab, mec='white', mew=0.6)
        for q, b in zip(p, (0.05, 0.1, 0.2, 0.4)):
            if v == 'SA':
                ax.annotate(f'β={b}', (q[0], sc * q[2]), textcoords='offset points', xytext=(4, -9), fontsize=6, color='#52514e')
        ax.set_xlabel('Monitoring cost (% of always-full)'); ax.set_ylabel(yl)
axs[0].set_ylim(0, 102); axs[0].legend(fontsize=6.8, loc='lower right')
axs[0].set_title('(a) Cost–detection', fontsize=8.5, loc='left'); axs[1].set_title('(b) Cost–lead', fontsize=8.5, loc='left')
plt.tight_layout(); plt.savefig('../figs/fig6_ablation_curves.png', dpi=300); plt.close()

# ---------------- Fig. 7: share of ALL attacks detected >= h minutes before impact ----------------
seeds = S['seeds']
logs = {}
for s in seeds:
    with gzip.open(f'../results/logs_{s}.pkl.gz', 'rb') as f:
        logs[s] = pickle.load(f)['logs']
H = np.arange(0, 61, 1)
fig, ax = plt.subplots(figsize=(5.6, 3.0))
for n, f, lab in (('AF', 'AF', 'Always-full'), ('AT', 'AT', 'Anomaly-triggered (uncapped)'), ('SA_b0.2', 'SA', 'Stage-aware'),
                  ('SG_0.6', 'SG', 'Stage-agnostic'), ('CS_3.0', 'CS', 'Coarse-score'), ('DC_0.15', 'DC', 'Duty-cycled'),
                  ('RE_0.15', 'RE', 'Random')):
    per = []
    for s in seeds:
        A = [r for r in logs[s][n] if r['kind'].startswith('attack')]
        ld = np.array([(r['t3'] - r['alert']) / 6 if 0 <= r['alert'] < r['t3'] else -1 for r in A])
        per.append([(ld >= max(h, 1 / 6)).mean() for h in H])
    per = 100 * np.array(per); m = per.mean(0)
    ax.plot(H, m, color=COL[f], lw=1.6, label=lab)
    ax.fill_between(H, np.percentile(per, 10, 0), np.percentile(per, 90, 0), color=COL[f], alpha=0.12, lw=0)
ax.set_xlabel('Required warning horizon h (min before impact)'); ax.set_ylabel('Attacks warned ≥ h before impact (%)')
ax.set_ylim(0, 102); ax.legend(fontsize=6.5, loc='lower left')
plt.tight_layout(); plt.savefig('../figs/fig7_horizon.png', dpi=300); plt.close()
print('figs ok')
