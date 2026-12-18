"""MAPE-K stage-aware monitoring controller and baseline monitoring policies (version 2).

Changes from version 1 (manuscript first submission), made in response to review:
  * Causal feature pipeline.  For every policy that can leave a device at Tier 0, fine-grained
    features, their adaptive baselines, fine events and classifier windows are computed online
    from the ticks the gateway actually recorded.  A device at Tier 0 contributes only its 60-s
    counters (volume, downlink, packets, connections); the baselines of all other features are
    frozen until the device is next recorded.
  * Enforced total budget.  Per gateway and tick, the summed cost of ALL devices, including the
    Tier-0 floor and watchdog audit ticks, never exceeds  N*c0 + beta*N*(c2 - c0)  (Eq. 9).
    Audit ticks are charged first; the remaining budget is allocated to evidence requests.
    Every tick's spend is checked against the cap and the worst ratio is returned.
  * New controls: stage-agnostic evidence (SG), coarse-score triggered (CS) and the hybrid
    stage-aware + scheduled sweep (HY = SA with sweep_cycle > 0).
  * Logging for the planner optimality gap and for Tier-2 contention per gateway.

Tier decided at the end of tick t applies to tick t+1.  All comparisons are inclusive (>=).
"""
import numpy as np
from sim import T, ENROL, DT
from detect import EVENTS, COARSE, ADAPT, FLOOR

EV_STAGE = np.array([e[1] for e in EVENTS]); EV_W = np.array([e[2] for e in EVENTS])
EV_TIER = np.array([e[3] for e in EVENTS])
C_STAGE = np.array([c[1] for c in COARSE]); C_W = np.array([c[2] for c in COARSE])
TOL = 1e-9                                         # numerical tolerance for inclusive tests

DEFAULT = dict(
    half_life_min=np.array([20., 30., 20., 10.]),   # evidence decay per stage
    peak_half_life_min=120.,                        # memory of earlier stages for gating
    eps=0.3,                                        # gate floor
    alpha=np.array([0.1, 0.2, 0.3, 0.4]),
    theta1=0.35,                                    # any-stage evidence -> Tier 1
    theta2=0.10,                                    # gated risk index -> Tier 2
    confirm=np.array([np.inf, 0.35, 0.75, 0.5]),    # per-stage evidence that alone requests Tier 2
    reg_ticks=36,                                   # Tier-2 dwell needed to estimate flow-timing regularity
    win=6,                                          # classifier window (ticks of recorded fine data)
    eta=0.5,                                        # hysteresis band (fraction of threshold)
    hold=30,                                        # ticks below band before de-escalating
    audit=30,                                       # watchdog: 1 tick at Tier 1 every N ticks (0=off)
    sweep_cycle=0, sweep_on=36,                     # hybrid HY: scheduled Tier-2 sweep, lowest priority
    refractory=6,                                   # same event counted at most once per minute
    beta=0.2,                                       # budget: fraction of always-full extra cost
    coarse=True, order=True, decay=True,
    sg_half_life_min=20., theta_sg=0.6,             # stage-agnostic control (SG)
    q_cs=6.0,                                       # coarse-score control (CS): 60-s max z to request Tier 2
    gap_log=0,                                      # number of binding ticks to log for the optimality gap
)

ONLINE = ('SA', 'SG', 'CS', 'RE', 'DC')             # policies that can leave devices at Tier 0
AUDITED = ('SA', 'SG')


class OnlineFeatures:
    """Tier-aware per-device feature pipeline (z-scores, fine events, classifier windows)."""

    def __init__(self, X, gbm, win=6, half_life_ticks=60):
        self.X = X
        n = X.shape[0]
        base = X[:, :ENROL]
        self.med = np.median(base, axis=1)
        mad = np.median(np.abs(base - self.med[:, None]), axis=1) * 1.4826
        self.sc = np.maximum(mad, FLOOR)
        self.mu = self.med.copy()
        self.a = 1 - 0.5 ** (1 / half_life_ticks)
        self.prevz = np.full((n, 12), -np.inf, np.float32)
        self.buf = np.zeros((n, win, 12), np.float32)
        self.win = win
        self.gbm = gbm
        self.n = n

    def step(self, t, rec):
        """rec: bool (n,) devices recorded at fine granularity this tick (tier >= 1)."""
        x = self.X[:, t]
        s = np.where(ADAPT, np.maximum(self.sc, 0.25 * np.abs(self.mu)), self.sc)
        z = ((x - self.mu) / s).astype(np.float32)
        self.s = s
        if t >= ENROL:
            r = np.where(np.abs(z) < 3, self.a, self.a / 2)
            upd = (1 - r) * self.mu + r * x
            self.mu = np.where(rec[:, None] & ADAPT[None, :], upd, self.mu)
            # Tier-0 devices: only the 60-s counters (up, down, packets) are known; update their
            # baselines once a minute from the minute mean.  Other baselines stay frozen.
            if t % 6 == 5:
                cm = self.X[:, t - 5:t + 1, :3].mean(1)
                zc = (cm - self.mu[:, :3]) / s[:, :3]
                r6 = 1 - (1 - np.where(np.abs(zc) < 3, self.a, self.a / 2)) ** 6
                upd = (1 - r6) * self.mu[:, :3] + r6 * cm
                self.mu[:, :3] = np.where(~rec[:, None], upd, self.mu[:, :3])
        # fine events (Table 3), only meaningful where rec
        pz = self.prevz
        E = np.zeros((self.n, len(EVENTS)), bool)
        E[:, 0] = (x[:, 7] >= 3) & (z[:, 6] > 4)
        E[:, 1] = (z[:, 1] > 6) & (x[:, 4] >= 1)
        E[:, 2] = (x[:, 10] >= 1) & (x[:, 4] >= 1)
        E[:, 3] = x[:, 11] >= 0.6
        E[:, 4] = (x[:, 5] >= 8) & (z[:, 5] > 4)
        E[:, 5] = (x[:, 8] >= 5) & (z[:, 8] > 4)
        E[:, 6] = (x[:, 9] >= 6) & (z[:, 9] > 4)
        E[:, 7] = (z[:, 0] > 8) & (pz[:, 0] > 8) & (x[:, 0] >= 150)
        E[:, 8] = (z[:, 2] > 10) & (pz[:, 2] > 10) & (x[:, 2] >= 1000)
        E &= rec[:, None]
        self.prevz = np.where(rec[:, None], z, -np.inf).astype(np.float32)
        self.buf[:, t % self.win] = z
        self.z = z
        return E

    def classify(self, idx, full):
        """Classifier probability for devices idx whose last `win` ticks were all recorded.
        full: bool per idx, True if the timing-regularity feature is valid (>= reg_ticks at Tier 2)."""
        if len(idx) == 0:
            return np.zeros(0, np.float32)
        Wb = self.buf[idx].copy()                          # (k, win, 12), ring order irrelevant
        z11_0 = ((0 - self.mu[idx, 11]) / self.s[idx, 11]).astype(np.float32)
        Wb[~full, :, 11] = z11_0[~full, None]
        zn = self.z[idx].copy(); zn[~full, 11] = z11_0[~full]
        W = np.concatenate([zn, Wb.mean(1), Wb.max(1)], -1)
        return self.gbm.predict_proba(W)[:, 1].astype(np.float32)


def exact_mckp(prio, req, budget, xc, unit=0.1):
    """Exact max sum prio_i * k_i  s.t.  sum xc[k_i] <= budget, 0 <= k_i <= req_i  (DP on cost grid)."""
    cu = np.round(xc / unit).astype(int); Bu = int(np.floor(budget / unit + 1e-9))
    V = np.zeros(Bu + 1)
    for p, r in zip(prio, req):
        best = V.copy()
        for k in range(1, r + 1):
            c = cu[k]
            if c <= Bu:
                cand = np.full(Bu + 1, -np.inf); cand[c:] = V[:Bu + 1 - c] + p * k
                best = np.maximum(best, cand)
        V = best
    return V.max()


def run(policy, data, gw, cost, params=None, rng=None, record=None):
    """policy: 'SA','SG','CS','RE','DC' (online, capped) or 'AT' (always >= Tier 1, uncapped).
    data: dict with X, onl (OnlineFeatures factory), Ec, Sc (coarse) and, for AT, R, Rn, S.
    Returns dict(tiers, score, cap_ratio, gaps, contention, n_audit_skipped)."""
    P = dict(DEFAULT); P.update(params or {})
    n = data['X'].shape[0]
    G = gw.max() + 1
    gsize = np.bincount(gw, minlength=G)
    online = policy in ONLINE
    F = data['onl']() if online else None
    Ec, Sc = data['Ec'], data['Sc']
    tiers = np.zeros((n, T), np.int8)
    score = np.full((n, T), -np.inf, np.float32)
    t2s = np.zeros(n, np.int32); streak = np.zeros(n, np.int32)
    tier = np.ones(n, np.int8)                       # enrolment at Tier 1
    held = np.zeros(n, np.int8); calm = np.zeros(n, np.int32)
    e = np.zeros((n, 4)); m = np.zeros((n, 4)); ep = np.zeros(n)
    last = np.full((n, len(EVENTS)), -999); lastc = np.full((n, 4), -999)
    d = 0.5 ** (DT / (P['half_life_min'] * 60)) if P['decay'] else np.ones(4)
    dm = 0.5 ** (DT / (P['peak_half_life_min'] * 60)) if P['decay'] else 1.0
    dsg = 0.5 ** (DT / (P['sg_half_life_min'] * 60))
    eps = P['eps'] if P['order'] else 1.0
    alpha = P['alpha']
    offs = (np.arange(n) * 7) % max(P['audit'], 1)
    floor = 1 if policy == 'AT' else 0
    xc = cost - cost[0]
    capped = policy != 'AT' and np.isfinite(P['beta'])
    B = P['beta'] * gsize * (cost[2] - cost[0]) if capped else np.full(G, np.inf)
    cap_total = gsize * cost[0] + B
    ep_left = np.zeros(n, np.int32)
    cs_last = np.full(n, -np.inf)
    rec_ev = {k: [] for k in ('e', 'pi')} if record is not None else None
    gaps = []; cont = np.zeros((G, T), np.int16); worst = 0.0; skipped = 0
    q_if = P.get('q_if', np.inf)
    for t in range(T):
        tiers[:, t] = tier
        rec = tier >= 1
        streak = np.where(rec, streak + 1, 0)
        t2s = np.where(tier == 2, t2s + 1, 0)
        if capped and t >= ENROL:
            spent = np.bincount(gw, weights=cost[tier], minlength=G)
            worst = max(worst, float((spent / cap_total).max()))
        # ---------------- Monitor ----------------
        if online:
            E = F.step(t, rec)
        else:
            E = None
        # alert scoring at Tier 2 (classifier needs `win` recorded ticks; regularity after reg_ticks)
        elig = (tier == 2) & (streak >= P['win']) & (t >= ENROL)
        if elig.any():
            idx = np.nonzero(elig)[0]
            full = t2s[idx] >= P['reg_ticks']
            if online:
                score[idx, t] = F.classify(idx, full)
            else:
                score[idx, t] = np.where(full, data['R'][idx, t], data['Rn'][idx, t])
        if t < ENROL - 1:
            continue
        if t == ENROL - 1:
            tier = np.full(n, floor, np.int8)
            continue
        # ---------------- Analyse ----------------
        if policy in ('SA', 'SG'):
            vis = (tier[:, None] >= EV_TIER[None, :]) & ((EV_TIER[None, :] < 2) | (t2s[:, None] >= P['reg_ticks']))
            ev = E & vis & (t - last >= P['refractory'])
            last[ev] = t
            surv = np.ones((n, 4)); survp = np.ones(n)
            for k in range(len(EVENTS)):
                f = np.where(ev[:, k], 1 - EV_W[k], 1.0)
                surv[:, EV_STAGE[k]] *= f; survp *= f
            if P['coarse']:
                cv = Ec[:, t, :] & (tier == 0)[:, None] & (t - lastc >= P['refractory'])
                lastc[cv] = t
                for k in range(4):
                    f = np.where(cv[:, k], 1 - C_W[k], 1.0)
                    surv[:, C_STAGE[k]] *= f; survp *= f
        if policy == 'SA':
            e = 1 - (1 - d * e) * surv
            m = np.maximum(m * dm, e)
            g = np.ones((n, 4))
            for s in range(1, 4):
                g[:, s] = g[:, s - 1] * (eps + (1 - eps) * m[:, s - 1])
            pi = (e * g) @ alpha / alpha.sum()
            if rec_ev is not None:
                rec_ev['e'].append(e[record].copy()); rec_ev['pi'].append(pi[record].copy())
            # ---------------- Plan ----------------
            th2 = np.where(held == 2, P['theta2'] * P['eta'], P['theta2'])
            th1 = np.where(held >= 1, P['theta1'] * P['eta'], P['theta1'])
            req = np.where((pi >= th2 - TOL) | (e >= P['confirm'][None, :] - TOL).any(1), 2,
                           np.where(e.max(1) >= th1 - TOL, 1, 0)).astype(np.int8)
            prio = pi + 0.01 * e.max(1)
        elif policy == 'SG':
            ep = 1 - (1 - dsg * ep) * survp
            th2 = np.where(held == 2, P['theta_sg'] * P['eta'], P['theta_sg'])
            th1 = np.where(held >= 1, P['theta1'] * P['eta'], P['theta1'])
            req = np.where(ep >= th2 - TOL, 2, np.where(ep >= th1 - TOL, 1, 0)).astype(np.int8)
            prio = ep.copy()
        elif policy == 'CS':
            if t % 6 == 5:
                cs_last = Sc[:, t].astype(float)
            th = np.where(held == 2, P['q_cs'] * 0.8, P['q_cs'])
            req = np.where(cs_last >= th - TOL, 2, 0).astype(np.int8)
            prio = np.maximum(cs_last, -1e6)
        elif policy == 'AT':
            sc = data['S'][:, t]
            hi = np.where(tier == 2, q_if * 0.97, q_if)
            req = np.where(sc >= hi, 2, 1).astype(np.int8); prio = sc
        elif policy == 'RE':
            start = (ep_left == 0) & (rng.random(n) < P['p_rand'])
            ep_left = np.where(start, P['ep_len'], np.maximum(ep_left - 1, 0))
            req = np.where(ep_left > 0, 2, 0).astype(np.int8)
            prio = np.where(ep_left > 0, P['ep_len'] - ep_left + 1, 0).astype(float)   # ongoing visits first
        elif policy == 'DC':
            ph = (t + np.arange(n) * 13) % P['cycle']; on = ph < P['on']
            req = np.where(on, 2, 0).astype(np.int8)
            prio = np.where(on, ph + 1, 0).astype(float)                              # ongoing visits first
        # hysteresis hold: keep the held tier until the request stays lower for `hold` ticks
        if policy in ('SA', 'SG', 'CS', 'AT') and P['hold'] > 0:
            cur = held if policy != 'AT' else tier
            lower = req < cur
            calm = np.where(lower, calm + 1, 0)
            req = np.where(lower & (calm < P['hold']), cur, req)
        req_ev = req.copy()
        if policy == 'SA' and P['sweep_cycle'] > 0:          # hybrid HY
            sw = ((t + np.arange(n) * 37) % P['sweep_cycle']) < P['sweep_on']
            req = np.where(sw, np.maximum(req, 2), req).astype(np.int8)
            prio = np.where(sw & (req_ev < 2), -1.0, prio)
        cont[:, t] = np.bincount(gw, weights=(req_ev == 2), minlength=G)
        # ---------------- Execute under the per-gateway total budget ----------------
        aud = np.zeros(n, bool)
        if policy in AUDITED and P['audit'] > 0:
            aud = (((t + offs) % P['audit']) == 0) & (req == 0)
        if capped:
            left = B.astype(float).copy()
            if aud.any():                                   # audits are charged first
                for gi in np.unique(gw[aud]):
                    ia = np.nonzero(aud & (gw == gi))[0]
                    k = int(min(len(ia), np.floor(left[gi] / xc[1] + 1e-9)))
                    if k < len(ia):
                        aud[ia[k:]] = False; skipped += len(ia) - k
                    left[gi] -= k * xc[1]
            dem = np.bincount(gw, weights=xc[req] * ~aud, minlength=G)
            for gi in np.nonzero(dem > left + 1e-9)[0]:     # demand exceeds what is left: greedy
                idx = np.nonzero((gw == gi) & ~aud)[0]
                order = idx[np.argsort(-prio[idx], kind='stable')]
                lg = left[gi]; newr = np.zeros(len(order), np.int8)
                for j, i in enumerate(order):
                    r = req[i]
                    while r > 0 and xc[r] > lg + 1e-9:
                        r -= 1
                    newr[j] = r; lg -= xc[r]
                if len(gaps) < P['gap_log'] and rng is not None and rng.random() < 0.25:
                    act = req[order] > 0
                    if act.sum() > 1:
                        gv = float((prio[order] * newr)[act].sum())
                        ex = exact_mckp(prio[order][act], req[order][act], left[gi], xc)
                        gaps.append((gv, float(ex), int(act.sum())))
                req[order] = newr
        held = np.minimum(req, req_ev).astype(np.int8)
        req = np.where(aud, np.maximum(req, 1), req).astype(np.int8)
        tier = req
    out = dict(tiers=tiers, score=score, cap_ratio=worst, gaps=gaps, contention=cont,
               audit_skipped=skipped)
    if rec_ev is not None:
        out['e'] = np.array(rec_ev['e']); out['pi'] = np.array(rec_ev['pi'])
    return out


def fixed_tiers(policy, n):
    t = {'AF': 2, 'AL': 1, 'AC': 0}[policy]
    tiers = np.full((n, T), t, np.int8); tiers[:, :ENROL] = 1
    return dict(tiers=tiers, cap_ratio=0.0, gaps=[], audit_skipped=0)
