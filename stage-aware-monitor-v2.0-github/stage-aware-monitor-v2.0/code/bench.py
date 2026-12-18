"""Measure the CPU cost of each monitoring tier per device-tick on this machine.

Tier 0: update 4 byte/packet/connection counters; once a minute compute 4 robust z-scores
        and the coarse event checks; plus the controller's evidence update (SA overhead).
Tier 1: build a per-tick flow table from individual flow records (dict keyed by 5-tuple),
        derive the 11 flow features, z-scores, fine event checks, Isolation-Forest score
        (batched across the gateway's devices).
Tier 2: tier 1 + per-flow timestamp buffer for new destinations (inter-arrival regularity),
        6-tick window features and gradient-boosting probability (batched).
"""
import time, json, sys
import numpy as np
sys.path.insert(0, '.')
from sim import make_split, ENROL
from detect import zscores, train_models, window_features

rng = np.random.default_rng(7)
X, meta = make_split(rng, 60, 8, 6, 6)
Z = zscores(X)
gbm, iso = train_models(Z, meta, rng)
G = 40
N = 3000
FL = 40

def make_flows(k):
    return [(int(rng.integers(0, 50)), int(rng.integers(1, 65535)), int(rng.integers(40, 1500)),
             float(rng.random() * 10)) for _ in range(k)]
flows = None
base_med = np.zeros(12, np.float32); base_mad = np.ones(12, np.float32)

def tier0(i, st):
    st[0] += 1200; st[1] += 300; st[2] += 14; st[3] += 2
    if i % 6 == 5:
        z = (np.asarray(st) - 10) / 3.0
        _ = (z[3] > 5, z[1] > 6, z[0] > 8, z[2] > 8)
        st[:] = [0, 0, 0, 0]
    # controller evidence update for one device (noisy-OR with decay, gates, risk index)
    e = st_e[0]; e *= 0.99; m = np.maximum(st_e[1] * 0.999, e)
    g = np.cumprod(np.r_[1, 0.3 + 0.7 * m[:3]]); _ = (e * g) @ ALPHA

st_e = [np.zeros(4), np.zeros(4)]; ALPHA = np.array([.1, .2, .3, .4])
seen = set()

def tier1_features(fl):
    tab = {}
    up = down = pk = 0
    for dst, port, size, ts in fl:
        key = (dst, port)
        r = tab.get(key)
        if r is None:
            tab[key] = [size, 1, ts]
        else:
            r[0] += size; r[1] += 1
        up += size; pk += 1
    dsts = {k[0] for k in tab}; ports = {k[1] for k in tab}
    new = len(dsts - seen)
    f = np.array([up / 1e3, down, pk, len(dsts), new, 0, 0, 0, 0, len(ports), 0, 0], np.float32)
    z = (f - base_med) / base_mad
    _ = (z[6] > 4, z[1] > 6, z[5] > 4, z[8] > 4, z[9] > 4, z[0] > 8, z[2] > 8)
    return z

def tier2_extra(fl, buf):
    for dst, port, size, ts in fl:
        if dst < 5:
            buf.setdefault(dst, []).append(ts)
    reg = 0.0
    for v in buf.values():
        if len(v) > 3:
            a = np.diff(np.sort(np.asarray(v[-20:])))
            reg = max(reg, 1 - a.std() / (a.mean() + 1e-9))
    return reg

def timeit(fn, reps):
    t = time.perf_counter(); fn(); return (time.perf_counter() - t) / reps

def run0():
    st = [0, 0, 0, 0]
    for i in range(N): tier0(i, st)

Zw = Z[:G, ENROL:ENROL + N // G + 6]
def run1():
    for b in range(N // G):
        zs = np.stack([tier1_features(flows[(b * G + j) % 200]) for j in range(G)])
        iso.score_samples(np.sign(zs[:, :11]) * np.log1p(np.abs(zs[:, :11])))

def run2():
    bufs = [dict() for _ in range(G)]
    for b in range(N // G):
        zs = np.stack([tier1_features(flows[(b * G + j) % 200]) for j in range(G)])
        iso.score_samples(np.sign(zs[:, :11]) * np.log1p(np.abs(zs[:, :11])))
        for j in range(G): tier2_extra(flows[(b * G + j) % 200], bufs[j])
        W = window_features(Zw[:, b:b + 6][:, None].reshape(G, 6, 12))[:, -1]
        gbm.predict_proba(W)


import platform, os, subprocess, sklearn, scipy
def measure(fl, g):
    global flows, G, FL, Zw
    FL, G = fl, g
    flows = [make_flows(FL) for _ in range(200)]
    Zw = Z[np.arange(G) % Z.shape[0], ENROL:ENROL + N // G + 6]
    out = {}
    for name, fn in (('c0', run0), ('c1', run1), ('c2', run2)):
        fn()
        out[name] = min(timeit(fn, (N // G) * G if name != 'c0' else N) for _ in range(5)) * 1e6
    return out

res = {}
base = measure(40, 40)
res.update(c0_us=base['c0'], c1_us=base['c1'], c2_us=base['c2'], flows_per_tick=40, gateway_batch=40)
res['by_flows'] = {}
for fl in (5, 10, 20, 40, 80, 160):
    res['by_flows'][fl] = measure(fl, 40)
res['by_batch'] = {}
for g in (10, 40, 160):
    res['by_batch'][g] = measure(40, g)
# linear load model c_k(F) = a_k + b_k F fitted on the flow sweep (batch 40)
fl = np.array(sorted(res['by_flows'])); 
res['load_model'] = []
for k in ('c0', 'c1', 'c2'):
    y = np.array([res['by_flows'][f][k] for f in fl]); b, a = np.polyfit(fl, y, 1)
    res['load_model'].append([float(a), float(b)])
# classifier warm-up (first call after model load) and controller update cost per device vs N
import pickle, io
buf = io.BytesIO(); pickle.dump(gbm, buf)
t = time.perf_counter(); g2 = pickle.loads(buf.getvalue()); g2.predict_proba(np.zeros((1, 36), np.float32)); res['gbm_warmup_ms'] = (time.perf_counter() - t) * 1e3
ctrl = {}
for n in (40, 160, 640):
    e = np.random.rand(n, 4); m = e.copy(); al = np.array([.1, .2, .3, .4]); d = np.full(4, 0.99)
    def step():
        global e, m
        surv = np.random.rand(n, 4)
        e = 1 - (1 - d * e) * surv; m = np.maximum(m * 0.999, e)
        g = np.cumprod(np.c_[np.ones(n), 0.3 + 0.7 * m[:, :3]], 1); pi = (e * g) @ al / al.sum()
        req = np.where(pi >= 0.1, 2, np.where(e.max(1) >= 0.35, 1, 0))
        order = np.argsort(-pi); left = 1e9
        for i in order[: n // 5]:
            left -= 1.0
    reps = 300
    t = time.perf_counter()
    for _ in range(reps): step()
    ctrl[n] = (time.perf_counter() - t) / reps / n * 1e6
res['controller_us_per_device'] = ctrl
try:
    cpu = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
except Exception:
    cpu = platform.processor()
res['hardware'] = dict(cpu=cpu, logical_cpus=os.cpu_count(), threads_used=1, python=platform.python_version(),
                       numpy=np.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
                       os=platform.platform())
print(json.dumps(res, indent=1))
json.dump(res, open('../results/tier_costs.json', 'w'), indent=1)
