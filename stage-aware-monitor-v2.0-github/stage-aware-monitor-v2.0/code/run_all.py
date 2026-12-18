"""One holdout seed (version 2).  All configurations share the same trained models, the same
validation/test traces and the same gateway groups (paired design).

Thresholds: every configuration's alert threshold is calibrated on the validation partition of
the same seed (<= 5% of benign validation traces with any alert) and frozen for the test
partition.  Stress conditions report both a frozen threshold (from clean validation) and a
threshold recalibrated on equally impaired validation traces.
"""
import numpy as np, json, sys, time, pickle, gzip
from exp import *
from sim import make_split, perturb, ENROL, add_attack, benign_trace, DEVICE_TYPES
from detect import zscores, train_models
from sim_ood import make_ood

seed = int(sys.argv[1])
t_start = time.time()
rng, X, meta, sp = gen_seed(seed)
M = lambda ix: [meta[i] for i in ix]
mtr, mv, mte = M(sp['train']), M(sp['val']), M(sp['test'])
gbm, iso = train_models(zscores(X[sp['train']]), mtr, rng)
Xv, Xt = X[sp['val']], X[sp['test']]
dv, dt = prep(Xv, gbm, iso), prep(Xt, gbm, iso)
ben_v = np.array([not is_attack(m) for m in mv])
q_if = float(np.quantile(dv['S'][ben_v][:, ENROL:], 0.995))
gwv, gwt = gateways(len(mv), rng), gateways(len(mte), rng)
R = dict(seed=seed, n_test=len(mte), n_val=len(mv),
         test_counts={k: sum(m['kind'] == k for m in mte) for k in sorted({m['kind'] for m in mte})})
LOGS = {}; TIERS = {}; EXTRA = {}


def do(name, policy, params=None, d_v=dv, d_t=dt, m_v=mv, m_t=mte, g_v=gwv, g_t=gwt, X_t=Xt,
       keep_tiers=False, th_frozen=None, val=True):
    p = dict(params or {})
    if policy == 'AT':
        p.setdefault('q_if', q_if)
    if policy == 'HY':
        policy = 'SA'
    th = None
    if val:
        ov = run_policy(policy, d_v, m_v, rng, p, g_v)
        th = calibrate(ov['score'], m_v)
    ot = run_policy(policy, d_t, m_t, rng, p, g_t)
    out = {}
    for lab, thr in (('', th), ('_frozen', th_frozen)):
        if thr is None:
            continue
        r, log = evaluate(ot['score'], thr, ot, m_t, X_t)
        r['threshold'] = thr
        LOGS[name + lab] = log
        out[lab or 'res'] = r
    if 'gaps' in ot and ot['gaps']:
        EXTRA[name + '_gaps'] = ot['gaps']
    if 'contention' in ot:
        cont = ot['contention']
        c = []
        for i, m in enumerate(m_t):
            if is_attack(m):
                c.append(float(np.mean(cont[g_t[i], m['t1']:m['t3']])) - float((ot['tiers'][i, m['t1']:m['t3']] == 2).mean()))
            else:
                c.append(None)
        EXTRA[name + '_contention'] = c
    if keep_tiers:
        TIERS[name] = ot['tiers']
    return out, th


res = {}
TH = {}
def rec(name, policy, params=None, **kw):
    o, th = do(name, policy, params, **kw)
    for k, v in o.items():
        res[name if k == 'res' else name + k] = v
    TH[name] = th
    return o

# ---------------- main comparison: fixed tiers, uncapped AT, and capped adaptive policies -------
for pol in ('AF', 'AL', 'AC', 'AT'):
    rec(pol, pol, keep_tiers=pol == 'AT')
for b in (0.05, 0.1, 0.2, 0.4, np.inf):
    rec(f'SA_b{b}', 'SA', dict(beta=b, gap_log=150 if b in (0.1, 0.2) else 0), keep_tiers=b == 0.2)
for th in (0.35, 0.6, 0.8, 0.9):
    rec(f'SG_{th}', 'SG', dict(theta_sg=th), keep_tiers=th == 0.6)
for q in (1.5, 2.0, 3.0, 5.0, 8.0):
    rec(f'CS_{q}', 'CS', dict(q_cs=q), keep_tiers=q == 3.0)
for cyc in (1440, 720, 360):
    rec(f'HY_{cyc}', 'HY', dict(sweep_cycle=cyc, sweep_on=36), keep_tiers=cyc == 720)
L = 60
for f in (0.05, 0.1, 0.15, 0.2, 0.3):
    b = 0.2 if f <= 0.2 else 0.4
    rec(f'RE_{f}', 'RE', dict(p_rand=f / (L * (1 - f)), ep_len=L, beta=b), keep_tiers=f == 0.15)
    rec(f'DC_{f}', 'DC', dict(cycle=240, on=max(1, round(f * 240)), beta=b), keep_tiers=f == 0.15)

# ---------------- ablations (paired, same gateways) ----------------
for b in (0.05, 0.1, 0.2, 0.4):
    rec(f'noorder_b{b}', 'SA', dict(order=False, beta=b))
    rec(f'nodecay_b{b}', 'SA', dict(decay=False, beta=b))
for b in (0.1, 0.2):
    rec(f'nohyst_b{b}', 'SA', dict(hold=0, eta=1.0, beta=b))
    rec(f'noaudit_b{b}', 'SA', dict(audit=0, beta=b))
    rec(f'nocoarse_b{b}', 'SA', dict(coarse=False, beta=b))

# ---------------- robustness: recalibrated and frozen thresholds ----------------
def perturbed(kw):
    r2 = np.random.default_rng(seed + 77)
    return (prep(perturb(r2, Xv, **kw), gbm, iso), prep(perturb(r2, Xt, **kw), gbm, iso))
for name, kw in (('noise0.6', dict(noise=0.6)), ('sample64', dict(sample_k=64)), ('doh', dict(doh=True))):
    pv, pt = perturbed(kw)
    rec(f'rob_{name}_SA', 'SA', {}, d_v=pv, d_t=pt, th_frozen=TH['SA_b0.2'])
    rec(f'rob_{name}_AT', 'AT', {}, d_v=pv, d_t=pt, th_frozen=TH['AT'])
for G in (80, 160):
    gv = gateways(len(mv), rng, G); gt = gateways(len(mte), rng, G)
    rec(f'rob_gw{G}_fixedabs_SA', 'SA', dict(beta=0.2 * 40 / G), g_v=gv, g_t=gt, th_frozen=TH['SA_b0.2'])
    rec(f'rob_gw{G}_scaled_SA', 'SA', dict(beta=0.2), g_v=gv, g_t=gt, th_frozen=TH['SA_b0.2'])
# low-and-slow attacks with the same benign test traces; thresholds frozen from clean validation
r3 = np.random.default_rng(seed + 991)
Xs, ms = [], []
for kind in ('flood', 'exfil'):
    for _ in range(30):
        dtp = DEVICE_TYPES[r3.integers(5)]; x = benign_trace(r3, dtp)
        st = add_attack(r3, x, kind, slow=3.0); Xs.append(x); ms.append(dict(kind='attack_' + kind, dtype=dtp, **st))
ben_idx = [i for i, m in enumerate(mte) if not is_attack(m)]
Xls = np.concatenate([Xt[ben_idx], np.stack(Xs)]); mls = [mte[i] for i in ben_idx] + ms
dls = prep(Xls, gbm, iso); gls = gateways(len(mls), np.random.default_rng(seed + 5))
for pol, nm in (('AF', 'AF'), ('AT', 'AT'), ('SA', 'SA_b0.2'), ('CS', 'CS_3.0'), ('SG', 'SG_0.6'), ('DC', 'DC_0.15')):
    pp = {'CS': dict(q_cs=3.0), 'SG': dict(theta_sg=0.6), 'DC': dict(cycle=240, on=36)}.get(pol, {})
    rec(f'lowslow_{pol}', pol, pp, d_t=dls, m_t=mls, g_t=gls, X_t=Xls, th_frozen=TH[nm], val=False)

# ---------------- independently designed scenario, everything frozen ----------------
r4 = np.random.default_rng(seed + 5000)
Xo, mo = make_ood(r4)
do_ = prep(Xo, gbm, iso); go = gateways(len(mo), np.random.default_rng(seed + 6))
# separate benign-only OOD calibration set (threshold recalibration only; controller frozen)
r5 = np.random.default_rng(seed + 7000)
Xoc, moc = make_ood(r5, n_benign=160, n_update=40, n_per_variant=0)
doc = prep(Xoc, gbm, iso); goc = gateways(len(moc), np.random.default_rng(seed + 8))
ood_cfg = [('AF', 'AF', {}), ('AT', 'AT', {}), ('SA_b0.2', 'SA', {})]
ood_cfg += [(f'SG_{th}', 'SG', dict(theta_sg=th)) for th in (0.35, 0.6, 0.8, 0.9)]
ood_cfg += [(f'CS_{q}', 'CS', dict(q_cs=q)) for q in (1.5, 2.0, 3.0, 5.0, 8.0)]
ood_cfg += [(f'HY_{c}', 'HY', dict(sweep_cycle=c, sweep_on=36)) for c in (1440, 720, 360)]
ood_cfg += [(f'DC_{f}', 'DC', dict(cycle=240, on=max(1, round(f * 240)), beta=0.2)) for f in (0.05, 0.1, 0.15, 0.2)]
ood_cfg += [(f'RE_{f}', 'RE', dict(p_rand=f / (L * (1 - f)), ep_len=L, beta=0.2)) for f in (0.05, 0.1, 0.15, 0.2)]
for nm, pol, pp in ood_cfg:
    rec(f'ood_{nm}', pol, pp, d_v=doc, m_v=moc, g_v=goc, d_t=do_, m_t=mo, g_t=go, X_t=Xo, th_frozen=TH[nm], val=True)

R['res'] = res; R['thresholds'] = TH; R['q_if'] = q_if
R['runtime_s'] = time.time() - t_start
json.dump(R, open(f'../results/seed_{seed}.json', 'w'), default=float)
with gzip.open(f'../results/logs_{seed}.pkl.gz', 'wb') as f:
    pickle.dump(dict(logs=LOGS, extra=EXTRA, test_meta=mte, ood_meta=mo), f)
np.savez_compressed(f'../results/tiers_{seed}.npz', **TIERS)
print('done', seed, round(R['runtime_s']))
