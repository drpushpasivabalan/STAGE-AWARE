"""Experiment driver (version 2): stratified splits, causal policy runs, metrics and per-trace logs.

Timing conventions (Section 5.2 of the revised manuscript)
  * Ticks are 10 s.  The tier decided at the end of tick t applies to tick t+1.
  * Stage start ticks t0 (reconnaissance), t1 (foothold), t2 (lateral), t3 (impact) are the
    ground-truth onsets written by the generator when the attack is injected; they are never
    estimated from alerts.
  * An alert at tick ta is issued at the end of the gateway's processing of tick ta, using only
    data recorded up to and including tick ta.
  * Detection = first alert at or after t0.  Alerts before t0 on an attacked trace are logged
    separately (pre-attack false alerts) and do not count as detection.
  * Before impact  <=>  ta < t3.   Lead = (t3 - ta) minutes for detections before impact.
  * Delay after foothold = (ta - t1) minutes for every detection; it is negative when the alert
    is raised during reconnaissance.
  * Missed attacks have no lead or delay; they enter the "fraction detected >= h minutes before
    impact" curves as failures.
"""
import numpy as np, json
from sim import make_split, perturb, T, ENROL, DT
from detect import zscores, fine_events, coarse_events_and_score, train_models, score_all
from controller import run, fixed_tiers, OnlineFeatures

_C = json.load(open('../results/tier_costs.json'))
COST = np.array([_C['c0_us'], _C['c1_us'], _C['c2_us']])
LOAD = _C.get('load_model')            # per-tier (intercept, slope per flow record)
GW_SIZE = 40
MIN = 60 // DT
HORIZONS = (0, 1, 5, 10, 30)


def prep(X, gbm, iso, fixed=True):
    Ec, Sc = coarse_events_and_score(X)
    d = dict(X=X, Ec=Ec, Sc=Sc, onl=lambda: OnlineFeatures(X, gbm))
    if fixed:                       # fully recorded policies (AF, AL, AT) can use offline features
        Z = zscores(X)
        R, Rn, S = score_all(gbm, iso, Z)
        d.update(R=R, Rn=Rn, S=S)
    return d


def stratified(rng, meta, fr=(0.30, 0.25)):
    """Split per trace kind (benign, each look-alike type, each attack type)."""
    kinds = sorted({m['kind'] for m in meta})
    sp = dict(train=[], val=[], test=[])
    for k in kinds:
        ix = rng.permutation([i for i, m in enumerate(meta) if m['kind'] == k])
        a, b = int(fr[0] * len(ix)), int(fr[1] * len(ix))
        sp['train'] += list(ix[:a]); sp['val'] += list(ix[a:a + b]); sp['test'] += list(ix[a + b:])
    return {k: np.array(sorted(v)) for k, v in sp.items()}


def gen_seed(seed, n=(560, 120, 60, 60)):
    rng = np.random.default_rng(seed)
    X, meta = make_split(rng, *n)
    sp = stratified(rng, meta)
    return rng, X, meta, sp


def gateways(n, rng, size=GW_SIZE):
    g = np.arange(n) // size
    if n % size and n % size < size // 2 and g.max() > 0:
        g[g == g.max()] = g.max() - 1
    return rng.permutation(g)


def run_policy(policy, d, meta, rng, params=None, gw=None):
    n = len(meta)
    if gw is None:
        gw = gateways(n, rng)
    if policy in ('AF', 'AL', 'AC'):
        out = fixed_tiers(policy, n)
        if policy == 'AF':
            tt = np.arange(T)[None, :]
            out['score'] = np.where(tt >= ENROL, np.where(tt >= ENROL + 36, d['R'], d['Rn']), -np.inf)
        elif policy == 'AL':
            s = d['S'].copy(); s[:, :ENROL] = -np.inf; out['score'] = s
        else:
            s = d['Sc'].copy(); s[:, :ENROL] = -np.inf; out['score'] = s
        return out
    return run(policy, d, gw, COST, params, rng)


def is_attack(m):
    return m['kind'].startswith('attack')


def calibrate(sc, meta, fpr=0.05):
    """Threshold such that at most floor(fpr * n_benign) benign validation traces raise any alert."""
    ben = np.array([not is_attack(m) for m in meta])
    mx = np.sort(np.nan_to_num(sc[ben][:, ENROL:], neginf=-np.inf).max(1))[::-1]
    k = int(np.floor(fpr * len(mx)))
    th = mx[k]
    return float(th + 1e-6) if np.isfinite(th) else float('-inf')


def flows_per_tick(X):
    """Proxy for the number of flow records the gateway handles per device-tick."""
    return np.maximum(1.0, X[..., 3] + X[..., 5] + X[..., 6] + X[..., 8] + X[..., 2] / 50.0)


def evaluate(sc, th, out, meta, X=None, cost=COST):
    """Returns (summary metrics, per-trace log)."""
    al = (sc >= th) & np.isfinite(sc)
    tiers = out['tiers']
    log = []
    for i, m in enumerate(meta):
        r = dict(kind=m['kind'], dtype=m['dtype'])
        if is_attack(m):
            t0, t1, t3 = m['t0'], m['t1'], m['t3']
            a = np.nonzero(al[i, t0:])[0]
            ta = int(t0 + a[0]) if len(a) else -1
            r.update(t0=t0, t1=t1, t2=m['t2'], t3=t3, recon=m['recon'], lateral=m['lateral'],
                     alert=ta, pre_attack_alert=bool(al[i, ENROL:t0].any()),
                     t2_share=float((tiers[i, t0:] == 2).mean()), variant=m.get('variant'))
        else:
            fa = np.nonzero(al[i, ENROL:])[0]
            r.update(alert=int(ENROL + fa[0]) if len(fa) else -1)
        r['t2_share_all'] = float((tiers[i, ENROL:] == 2).mean())
        log.append(r)
    res = summarize(log)
    tw = tiers[:, ENROL:]
    res['cost_rel'] = float(cost[tw].mean() / cost[2])
    res['cost_rel_incl_enrol'] = float(cost[tiers].mean() / cost[2])
    if X is not None and LOAD is not None:
        Fl = flows_per_tick(X)
        a = np.array([LOAD[k][0] for k in range(3)]); b = np.array([LOAD[k][1] for k in range(3)])
        cl = a[tiers] + b[tiers] * Fl
        clf = a[2] + b[2] * Fl
        res['cost_rel_load'] = float(cl[:, ENROL:].sum() / clf[:, ENROL:].sum())
    res['occ'] = [float((tw == k).mean()) for k in range(3)]
    res['cap_ratio'] = float(out.get('cap_ratio', 0.0))
    res['audit_skipped'] = int(out.get('audit_skipped', 0))
    return res, log


def summarize(log):
    att = [r for r in log if is_attack(r)]
    ben = [r for r in log if not is_attack(r)]
    res = dict(n_attack=len(att), n_benign=len(ben))
    det = [r for r in att if r['alert'] >= 0]
    pre = [r for r in det if r['alert'] < r['t3']]
    res['n_detected'] = len(det); res['n_pre'] = len(pre)
    res['recall'] = len(det) / max(len(att), 1)
    res['pre_impact'] = len(pre) / max(len(att), 1)
    res['leads'] = [(r['t3'] - r['alert']) / MIN for r in pre]
    res['delays'] = [(r['alert'] - r['t1']) / MIN for r in det]
    res['lead_med'] = float(np.median(res['leads'])) if pre else None
    res['delay_med'] = float(np.median(res['delays'])) if det else None
    res['n_neg_delay'] = int(sum(d < 0 for d in res['delays']))
    res['horizon'] = {str(h): sum((r['t3'] - r['alert']) / MIN >= max(h, 1 / MIN) for r in pre) / max(len(att), 1)
                      for h in HORIZONS}
    res['n_fa'] = int(sum(r['alert'] >= 0 for r in ben))
    res['fpr'] = res['n_fa'] / max(len(ben), 1)
    pb = [r for r in ben if r['kind'] == 'benign']
    res['fpr_plain'] = sum(r['alert'] >= 0 for r in pb) / max(len(pb), 1)
    res['n_pre_attack_alert'] = int(sum(r['pre_attack_alert'] for r in att))
    res['occ_benign_t2'] = float(np.mean([r['t2_share_all'] for r in ben])) if ben else None
    res['occ_attack_t2'] = float(np.mean([r['t2_share'] for r in att])) if att else None
    return res
