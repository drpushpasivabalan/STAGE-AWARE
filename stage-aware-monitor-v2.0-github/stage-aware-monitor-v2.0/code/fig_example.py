"""Fig. 3: one attack seen by the stage-aware controller, with the causal timeline.

Trace choice (fixed in advance, not by outcome): seed 3000, test partition, the first
full-chain exfiltration attack on an IP camera in trace order.
Writes ../results/example.json with every event time used in the text.
"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from exp import *
from detect import zscores, train_models
from controller import run as crun

seed = 3000
rng, X, meta, sp = gen_seed(seed)
M = lambda ix: [meta[i] for i in ix]
mtr, mv, mte = M(sp['train']), M(sp['val']), M(sp['test'])
gbm, iso = train_models(zscores(X[sp['train']]), mtr, rng)
Xv, Xt = X[sp['val']], X[sp['test']]
dv, dt = prep(Xv, gbm, iso), prep(Xt, gbm, iso)
ben_v = np.array([not is_attack(m) for m in mv])
q_if = float(np.quantile(dv['S'][ben_v][:, ENROL:], 0.995))
gwv, gwt = gateways(len(mv), rng), gateways(len(mte), rng)
th = json.load(open('../results/seed_3000.json'))['thresholds']['SA_b0.2']
idx = [i for i, m in enumerate(mte) if m['kind'] == 'attack_exfil' and m['recon'] and m['lateral'] and m['dtype'] == 'camera'][0]
out = crun('SA', dt, gwt, COST, dict(beta=0.2), rng, record=idx)
m = mte[idx]
tiers = out['tiers'][idx]; sc = out['score'][idx]
al = np.nonzero((sc >= th) & np.isfinite(sc))[0]
ta = int(al[al >= m['t0']][0]) if (al >= m['t0']).any() else -1
first = lambda k: int(np.nonzero((np.arange(T) >= ENROL) & (tiers == k))[0][0]) if ((np.arange(T) >= ENROL) & (tiers == k)).any() else -1
t1_first = int(np.nonzero((np.arange(T) >= m['t0']) & (tiers >= 1))[0][0])
t2_first = int(np.nonzero((np.arange(T) >= m['t0']) & (tiers == 2))[0][0])
E = np.array(out['e']); PI = np.array(out['pi'])
off = ENROL - 1                       # recorded evidence starts at tick ENROL-1 +1
ex = dict(seed=seed, trace=int(idx), dtype=m['dtype'], t0=m['t0'], t1=m['t1'], t2=m['t2'], t3=m['t3'],
          first_tier1_after_t0=t1_first, first_tier2_after_t0=t2_first, alert=ta, threshold=th,
          score_at_alert=float(sc[ta]) if ta >= 0 else None,
          tier2_streak_at_alert=int(ta - t2_first + 1) if ta >= 0 else None,
          lead_min=(m['t3'] - ta) / 6 if ta >= 0 else None, delay_min=(ta - m['t1']) / 6 if ta >= 0 else None)
json.dump(ex, open('../results/example.json', 'w'), indent=1)
print(ex)

h = np.arange(T) / 360.0
lo, hi = max(ENROL, m['t0'] - 120), min(T, m['t3'] + 180)
sl = slice(lo, hi)
fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1, 1.3, 0.7]))
x = h[sl]
ax[0].semilogy(x, Xt[idx, sl, 0] + 0.1, lw=0.7, color='#2a6db0', label='uplink (KB/tick)')
ax[0].semilogy(x, Xt[idx, sl, 1] + 0.1, lw=0.7, color='#d0662b', label='downlink (KB/tick)')
ax[0].set_ylabel('Volume'); ax[0].legend(loc='upper left', fontsize=7, frameon=False)
ax[1].plot(x, Xt[idx, sl, 6], lw=0.7, color='#2f8f5b', label='inbound attempts')
ax[1].plot(x, Xt[idx, sl, 5], lw=0.7, color='#7b3fa0', label='local peers')
ax[1].set_ylabel('Count / tick'); ax[1].legend(loc='upper left', fontsize=7, frameon=False)
tt = np.arange(ENROL, T)
es = slice(lo - ENROL, hi - ENROL)
names = ['e0 recon', 'e1 foothold', 'e2 lateral', 'e3 impact']
cols = ['#2f8f5b', '#d0662b', '#7b3fa0', '#b02a2a']
for s in range(4):
    ax[2].plot(h[ENROL:][es], E[es, s], lw=1.0, color=cols[s], label=names[s])
ax[2].plot(h[ENROL:][es], PI[es], lw=1.2, color='k', ls='--', label='risk index π')
ax[2].axhline(0.35, color='grey', lw=0.6, ls=':'); ax[2].text(x[0], 0.37, 'θ1 = κ1 = 0.35', fontsize=6.5, color='grey')
ax[2].axhline(0.10, color='grey', lw=0.6, ls=':'); ax[2].text(x[0], 0.12, 'θ2 = 0.10', fontsize=6.5, color='grey')
ax[2].set_ylabel('Evidence'); ax[2].set_ylim(-0.02, 1.05); ax[2].legend(loc='upper left', fontsize=6.5, frameon=False, ncol=1)
ax[3].step(x, tiers[sl], where='post', color='#2a6db0', lw=1.0)
ax[3].set_yticks([0, 1, 2]); ax[3].set_ylabel('Tier'); ax[3].set_xlabel('Time (h)')
for a in ax:
    for k, c in zip(('t0', 't1', 't2', 't3'), ('#e8f3ec', '#fbeee5', '#f1e8f6', '#f6e3e3')):
        pass
    a.axvspan(h[m['t0']], h[m['t1']], color='#e8f3ec', lw=0)
    a.axvspan(h[m['t1']], h[m['t2']], color='#fbeee5', lw=0)
    a.axvspan(h[m['t2']], h[m['t3']], color='#f1e8f6', lw=0)
    a.axvspan(h[m['t3']], h[min(T - 1, hi - 1)], color='#f6e3e3', lw=0)
    if ta >= 0:
        a.axvline(h[ta], color='k', lw=0.9)
ax[0].set_title('S0 recon | S1 foothold | S2 lateral | S3 impact (shaded); vertical line = first alert', fontsize=8)
plt.tight_layout()
plt.savefig('../figs/fig3_example.png', dpi=300)
