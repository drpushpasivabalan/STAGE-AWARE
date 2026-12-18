"""Aggregate holdout seeds into summary.json.

Statistics (stated in the revised manuscript, Section 5.2):
  * Detection shares are pooled over all test attacks of all seeds (count / total); 95% CIs are
    percentile intervals from a cluster bootstrap that resamples seeds (2,000 replicates).
  * Lead and delay are pooled medians over the detections concerned, with the same bootstrap CI.
    A median over an empty set is reported as n/a.
  * Cost is the mean over seeds of the per-seed mean CPU time per device-tick (after enrolment),
    relative to always-full monitoring, with the seed SD.
  * False-alarm rates are pooled (traces with any alert / benign traces) with Wilson 95% CIs.
  * Paired differences (stage-aware minus control) are computed per seed on identical traces and
    gateways and summarised by mean and t-based 95% CI over seeds.
"""
import json, glob, gzip, pickle, sys, numpy as np
from scipy import stats

files = sorted(glob.glob('../results/seed_3*.json'))
runs = [json.load(open(f)) for f in files]
seeds = [r['seed'] for r in runs]
L = {}
for s in seeds:
    with gzip.open(f'../results/logs_{s}.pkl.gz', 'rb') as f:
        L[s] = pickle.load(f)
    om = L[s]['ood_meta']
    for k, lg in L[s]['logs'].items():
        if k.startswith('ood_'):
            for r, m in zip(lg, om):
                r['variant'] = m.get('variant')
B = 2000
rng = np.random.default_rng(12345)
BOOT = [rng.integers(0, len(seeds), len(seeds)) for _ in range(B)]
MIN = 6
att = lambda r: r['kind'].startswith('attack')


def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


def stat_logs(per_seed, filt=lambda r: True):
    """per_seed: list of logs (one per seed).  Returns pooled stats + bootstrap CIs."""
    def comp(logs):
        A = [r for lg in logs for r in lg if att(r) and filt(r)]
        Bn = [r for lg in logs for r in lg if not att(r)]
        pre = [r for r in A if 0 <= r['alert'] < r['t3']]
        det = [r for r in A if r['alert'] >= 0]
        leads = [(r['t3'] - r['alert']) / MIN for r in pre]
        delays = [(r['alert'] - r['t1']) / MIN for r in det]
        o = dict(n_attack=len(A), n_pre=len(pre), n_det=len(det),
                 pre=len(pre) / len(A) if A else None, det=len(det) / len(A) if A else None,
                 lead=float(np.median(leads)) if leads else None,
                 delay=float(np.median(delays)) if delays else None,
                 n_neg_delay=sum(d < 0 for d in delays),
                 n_benign=len(Bn), n_fa=sum(r['alert'] >= 0 for r in Bn))
        for h in (0, 1, 5, 10, 30):
            o[f'h{h}'] = (sum((r['t3'] - r['alert']) / MIN >= max(h, 1 / MIN) for r in pre) / len(A)) if A else None
        return o
    base = comp(per_seed)
    for key in ('pre', 'det', 'lead', 'delay', 'h1', 'h5', 'h10', 'h30'):
        vals = [comp([per_seed[i] for i in b])[key] for b in BOOT[:400]] if base[key] is not None else []
        vals = [v for v in vals if v is not None]
        base[key + '_ci'] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None
    base['fpr'] = base['n_fa'] / base['n_benign'] if base['n_benign'] else None
    base['fpr_ci'] = wilson(base['n_fa'], base['n_benign'])
    return base


def cfg(name, filt=lambda r: True, extra=True):
    if not all(name in L[s]['logs'] for s in seeds):
        return None
    o = stat_logs([L[s]['logs'][name] for s in seeds], filt)
    rk = name
    rr = [r['res'].get(rk) for r in runs]
    if extra and all(x is not None for x in rr):
        for k in ('cost_rel', 'cost_rel_incl_enrol', 'cost_rel_load'):
            v = np.array([x.get(k, np.nan) for x in rr], float)
            o[k] = [float(np.nanmean(v)), float(np.nanstd(v, ddof=1))]
        v = np.array([x['pre_impact'] for x in rr]); o['pre_seed'] = [float(v.mean()), float(v.std(ddof=1))]
        o['cap_ratio_max'] = float(max(x['cap_ratio'] for x in rr))
        o['audit_skipped'] = int(sum(x['audit_skipped'] for x in rr))
        o['occ'] = np.mean([x['occ'] for x in rr], 0).tolist()
        o['occ_benign_t2'] = float(np.mean([x['occ_benign_t2'] for x in rr]))
        o['occ_attack_t2'] = float(np.mean([x['occ_attack_t2'] for x in rr]))
        o['per_seed'] = [dict(seed=s, n_attack=x['n_attack'], n_pre=x['n_pre'], n_det=x['n_detected'],
                              n_benign=x['n_benign'], n_fa=x['n_fa'], cost=x['cost_rel'], thr=x.get('threshold'))
                         for s, x in zip(seeds, rr)]
    return o


S = dict(seeds=seeds, n_seeds=len(seeds))
names = sorted(set.intersection(*[set(L[s]['logs']) for s in seeds]))
S['cfg'] = {n: cfg(n) for n in names}

# ---- matched-cost interpolation (per seed, on identical traces) ----
FAM = {'SG': ['SG_0.9', 'SG_0.8', 'SG_0.6', 'SG_0.35'], 'CS': ['CS_8.0', 'CS_5.0', 'CS_3.0', 'CS_2.0', 'CS_1.5'],
       'HY': ['HY_1440', 'HY_720', 'HY_360'], 'RE': ['RE_0.05', 'RE_0.1', 'RE_0.15', 'RE_0.2', 'RE_0.3'],
       'DC': ['DC_0.05', 'DC_0.1', 'DC_0.15', 'DC_0.2', 'DC_0.3']}


def seed_metric(s, name, key):
    lg = L[s]['logs'][name]; A = [r for r in lg if att(r)]
    pre = [r for r in A if 0 <= r['alert'] < r['t3']]
    if key == 'pre': return len(pre) / len(A)
    if key.startswith('h'):
        h = int(key[1:]); return sum((r['t3'] - r['alert']) / MIN >= max(h, 1 / MIN) for r in pre) / len(A)
    if key == 'lead':
        v = [(r['t3'] - r['alert']) / MIN for r in pre]; return float(np.median(v)) if v else np.nan


def matched(ref, fam, prefix='', keys=('pre', 'h5', 'h10', 'h30'), suf=''):
    out = {}
    rr0 = runs[0]['res']
    names = [n for n in FAM[fam] if prefix + n + suf in rr0]
    for key in keys:
        diffs, vals, flags, cref = [], [], 0, []
        for i, s in enumerate(seeds):
            rr = runs[i]['res']
            c_ref = rr[prefix + ref + suf]['cost_rel']; cref.append(c_ref)
            pts = sorted((rr[prefix + n + suf]['cost_rel'], seed_metric(s, prefix + n + suf, key)) for n in names)
            c = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
            if c_ref < c[0] or c_ref > c[-1]: flags += 1
            yi = float(np.interp(c_ref, c, y))
            vals.append(yi); diffs.append(seed_metric(s, prefix + ref + suf, key) - yi)
        d = np.array(diffs); m = d.mean(); h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        out[key] = dict(control=float(np.mean(vals)), ref=float(np.mean([seed_metric(s, prefix + ref + suf, key) for s in seeds])),
                        ref_cost=float(np.mean(cref)), diff=float(m), ci=[float(m - h), float(m + h)], out_of_range=flags)
    return out


S['matched'] = {f: matched('SA_b0.2', f) for f in FAM}
S['matched_ood'] = {f: matched('SA_b0.2', f, prefix='ood_', suf='_frozen', keys=('pre', 'h10')) for f in FAM}
S['matched_ood_recal'] = {f: matched('SA_b0.2', f, prefix='ood_', keys=('pre', 'h10')) for f in FAM}
S['matched_lowbudget'] = {f: matched('SA_b0.05', f, keys=('pre', 'h10')) for f in ('RE', 'DC', 'CS', 'SG')}
S['matched_b01'] = {f: matched('SA_b0.1', f, keys=('pre', 'h10')) for f in ('RE', 'DC', 'CS', 'SG')}

# ---- paired differences for fixed configurations ----
def paired(a, b, key='pre'):
    d = np.array([seed_metric(s, a, key) - seed_metric(s, b, key) for s in seeds])
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(diff=float(d.mean()), ci=[float(d.mean() - h), float(d.mean() + h)])
S['paired'] = {f'SA_b0.2-{b}': {k: paired('SA_b0.2', b, k) for k in ('pre', 'h10')} for b in ('AT', 'AF', 'AL')}
for b in (0.05, 0.1, 0.2, 0.4):
    for v in ('noorder', 'nodecay'):
        S['paired'][f'SA_b{b}-{v}_b{b}'] = {k: paired(f'SA_b{b}', f'{v}_b{b}', k) for k in ('pre', 'h10')}

# ---- mutually exclusive attack variants (exact counts per seed) ----
VAR = {'Full chain, flood': lambda r: r['recon'] and r['lateral'] and r['kind'] == 'attack_flood',
       'Full chain, exfiltration': lambda r: r['recon'] and r['lateral'] and r['kind'] == 'attack_exfil',
       'No reconnaissance only': lambda r: (not r['recon']) and r['lateral'],
       'No lateral movement only': lambda r: r['recon'] and not r['lateral'],
       'Both skipped': lambda r: (not r['recon']) and not r['lateral']}
S['variants'] = {}
for vn, f in VAR.items():
    S['variants'][vn] = {'counts_per_seed': [sum(1 for r in L[s]['logs']['AF'] if att(r) and f(r)) for s in seeds]}
    for n in ('AF', 'AT', 'SA_b0.2', 'SG_0.6', 'CS_3.0', 'HY_720', 'DC_0.15', 'RE_0.15'):
        o = stat_logs([L[s]['logs'][n] for s in seeds], f)
        S['variants'][vn][n] = {k: o[k] for k in ('n_attack', 'n_pre', 'pre', 'pre_ci', 'lead')}

# ---- look-alike subgroups ----
S['mimic'] = {}
kinds = sorted({r['kind'] for s in seeds for r in L[s]['logs']['AF'] if not att(r)})
for kd in kinds:
    S['mimic'][kd] = {}
    for n in ('AF', 'AT', 'SA_b0.2', 'SG_0.6', 'CS_3.0', 'HY_720', 'DC_0.15', 'RE_0.15'):
        rs = [r for s in seeds for r in L[s]['logs'][n] if r['kind'] == kd]
        k = sum(r['alert'] >= 0 for r in rs)
        S['mimic'][kd][n] = dict(n=len(rs), n_fa=k, fpr=k / len(rs), ci=wilson(k, len(rs)),
                                 t2=float(np.mean([r['t2_share_all'] for r in rs])))
kinds_o = sorted({r['kind'] for s in seeds for r in L[s]['logs']['ood_AF_frozen'] if not att(r)})
S['mimic_ood'] = {}
for kd in kinds_o:
    S['mimic_ood'][kd] = {}
    for n in ('AF', 'AT', 'SA_b0.2', 'SG_0.6', 'CS_3.0', 'HY_720', 'DC_0.15'):
        rs = [r for s in seeds for r in L[s]['logs'][f'ood_{n}_frozen'] if r['kind'] == kd]
        k = sum(r['alert'] >= 0 for r in rs)
        S['mimic_ood'][kd][n] = dict(n=len(rs), n_fa=k, fpr=k / len(rs), ci=wilson(k, len(rs)))
# OOD variants
S['ood_variants'] = {}
for v in ('cloud_takeover', 'local_lateral', 'chunked_dropper', 'classic_wide'):
    S['ood_variants'][v] = {}
    for n in ('AF', 'AT', 'SA_b0.2', 'SG_0.6', 'CS_3.0', 'HY_720', 'DC_0.15'):
        o = stat_logs([L[s]['logs'][f'ood_{n}_frozen'] for s in seeds], lambda r, v=v: r.get('variant') == v)
        S['ood_variants'][v][n] = {k: o[k] for k in ('n_attack', 'n_pre', 'pre', 'pre_ci', 'lead')}
        rs = [r for s in seeds for r in L[s]['logs'][f'ood_{n}_frozen'] if r.get('variant') == v]
        S['ood_variants'][v][n]['t2'] = float(np.mean([r['t2_share'] for r in rs]))

# ---- greedy vs exact planner ----
S['gap'] = {}
for b in ('0.1', '0.2'):
    g = [x for s in seeds for x in L[s]['extra'].get(f'SA_b{b}_gaps', [])]
    if g:
        g = np.array(g); rel = (g[:, 1] - g[:, 0]) / np.maximum(g[:, 1], 1e-12)
        S['gap'][b] = dict(n_ticks=len(g), mean_rel=float(rel.mean()), p95_rel=float(np.percentile(rel, 95)),
                           max_rel=float(rel.max()), share_optimal=float((rel < 1e-9).mean()),
                           median_competing=float(np.median(g[:, 2])))

# ---- contention strata ----
S['contention'] = {}
bins = [(-1, 2), (2, 5), (5, 1e9)]
labels = ['<2', '2-5', '>=5']
for n in ('SA_b0.1', 'SA_b0.2', 'noorder_b0.1', 'nodecay_b0.1', 'noorder_b0.2', 'nodecay_b0.2'):
    rows = []
    for s in seeds:
        lg = L[s]['logs'][n]; c = L[s]['extra'][n + '_contention']
        rows += [(r, c[i]) for i, r in enumerate(lg) if att(r)]
    S['contention'][n] = {}
    for (lo, hi), lb in zip(bins, labels):
        sel = [r for r, c in rows if lo <= c < hi]
        k = sum(0 <= r['alert'] < r['t3'] for r in sel)
        S['contention'][n][lb] = dict(n=len(sel), pre=k / len(sel) if sel else None, ci=wilson(k, len(sel)))

S['test_counts'] = [r['test_counts'] for r in runs]
S['runtime_s'] = [r['runtime_s'] for r in runs]


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)) and not np.isfinite(o): return None
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    return o
json.dump(clean(S), open('../results/summary.json', 'w'), indent=1)
c = S['cfg']
for n in ('AF', 'AT', 'AL', 'AC', 'SA_b0.2', 'SG_0.6', 'CS_3.0', 'HY_720', 'DC_0.15', 'RE_0.15'):
    o = c[n]
    print(f"{n:9s} pre {o['pre']:.3f} det {o['det']:.3f} lead {o['lead']} fpr {o['fpr']:.3f} cost {o['cost_rel'][0]:.3f} cap {o['cap_ratio_max']:.3f}")
print(json.dumps(S['matched'], indent=0)[:1500])
