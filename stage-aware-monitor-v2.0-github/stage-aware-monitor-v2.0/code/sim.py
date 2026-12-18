"""Seeded simulator of IoT device traffic seen at an edge gateway, with staged intrusions.

Each trace = one device observed for T ticks of DT seconds.  Raw per-tick features (fine
granularity, available when the gateway keeps flow records, i.e. tier >= 1):

 0 up_kb        uplink kilobytes
 1 down_kb      downlink kilobytes
 2 pkts         packets (both directions)
 3 n_ext        distinct external destinations
 4 n_new_ext    external destinations never seen before for this device
 5 n_int        distinct LAN peers contacted
 6 in_conn      inbound connection attempts
 7 in_new_src   inbound attempts from previously unseen sources
 8 failed       failed / reset outbound connections
 9 n_ports      distinct destination ports
10 dns_new      first-seen domain names (visible only without DoH/ECH)
11 reg_new      timing regularity of flows to recently-new destinations (needs per-flow
                timestamps, i.e. tier 2)
"""
import numpy as np

DT = 10                 # seconds per tick
T = 2880                # 8 hours
ENROL = 180             # 30-minute enrolment (baseline) period
F = 12
FEAT = ['up_kb', 'down_kb', 'pkts', 'n_ext', 'n_new_ext', 'n_int', 'in_conn', 'in_new_src',
        'failed', 'n_ports', 'dns_new', 'reg_new']

DEVICE_TYPES = ['camera', 'sensor', 'plug', 'hub', 'media']
# baseline means per tick: up, down, pkts, n_ext, n_int, in_conn, failed, ports
BASE = {
    'camera': dict(up=120., down=4., pkts=140., ext=2., int_=0.3, inc=0.2, fail=0.05, ports=2.),
    'sensor': dict(up=0.4, down=0.25, pkts=2., ext=0.6, int_=0.05, inc=0.05, fail=0.02, ports=1.),
    'plug':   dict(up=0.2, down=0.2, pkts=1.5, ext=0.5, int_=0.05, inc=0.05, fail=0.02, ports=1.),
    'hub':    dict(up=3., down=3., pkts=30., ext=2., int_=3., inc=1.0, fail=0.1, ports=3.),
    'media':  dict(up=2., down=20., pkts=25., ext=3., int_=0.5, inc=0.2, fail=0.1, ports=2.),
}


def _lognorm(rng, mean, sigma, size):
    return mean * rng.lognormal(-sigma ** 2 / 2, sigma, size)


def benign_trace(rng, dtype):
    b = BASE[dtype]
    X = np.zeros((T, F), np.float32)
    act = np.ones(T)
    if dtype == 'media':                       # viewing sessions
        for _ in range(rng.integers(1, 4)):
            s = rng.integers(0, T - 60); L = rng.integers(60, 720)
            act[s:s + L] = rng.uniform(8, 30)
    if dtype == 'camera':                      # motion events raise bitrate briefly
        for _ in range(rng.integers(2, 10)):
            s = rng.integers(0, T - 20); act[s:s + rng.integers(3, 20)] = rng.uniform(1.5, 3)
    if dtype == 'sensor':                      # periodic report every 6 ticks
        act = np.where(np.arange(T) % 6 == rng.integers(0, 6), 5.0, 0.2)
    X[:, 0] = _lognorm(rng, b['up'], 0.35, T) * act ** (0.3 if dtype == 'media' else 1)
    X[:, 1] = _lognorm(rng, b['down'], 0.35, T) * act
    X[:, 2] = rng.poisson(b['pkts'] * act)
    X[:, 3] = rng.poisson(b['ext'], T) + (act > 2) * rng.poisson(1.0, T)
    X[:, 5] = rng.poisson(b['int_'], T)
    X[:, 6] = rng.poisson(b['inc'], T)
    X[:, 8] = rng.poisson(b['fail'], T)
    X[:, 9] = np.maximum(1, rng.poisson(b['ports'], T))
    # background novelty: CDN rotation, NTP pools, app updates, phones joining the LAN
    X[:, 4] = rng.random(T) < (0.003 if dtype in ('sensor', 'plug') else 0.01)
    X[:, 7] = rng.random(T) < 0.004
    X[:, 10] = (X[:, 4] > 0) & (rng.random(T) < 0.6)
    X[:, 11] = np.where(X[:, 4] > 0, rng.beta(2, 5, T), 0)
    return X


# ----------------------------------------------------------------- benign mimics
def add_mimic(rng, X, kind):
    t = int(rng.integers(ENROL + 30, T - 200))
    if kind == 'firmware':           # S1-like: large download from a new CDN, reconnects
        L = rng.integers(2, 8)
        X[t:t + L, 1] += _lognorm(rng, rng.uniform(800, 3000), 0.3, L)
        X[t:t + L, 2] += rng.poisson(600, L)
        X[t, 4] += 1; X[t, 10] += rng.random() < 0.8
        X[t + L:t + L + 3, 4] += rng.poisson(1.0, 3)
        X[t + L:t + L + 40, 11] = np.maximum(X[t + L:t + L + 40, 11], rng.uniform(0.3, 0.7))
    elif kind == 'discovery':        # S2-like: SSDP / mDNS sweep from a companion app
        for _ in range(rng.integers(1, 4)):
            s = t + rng.integers(0, 150)
            L = rng.integers(1, 4)
            X[s:s + L, 5] += rng.poisson(rng.uniform(8, 25), L)
            X[s:s + L, 9] += rng.poisson(3, L)
            X[s:s + L, 8] += rng.poisson(2, L)
    elif kind == 'upload':           # S3-like: event-clip / backup upload
        L = rng.integers(4, 20)
        X[t:t + L, 0] += _lognorm(rng, rng.uniform(300, 1500), 0.3, L)
        X[t:t + L, 2] += rng.poisson(500, L)
        if rng.random() < 0.3: X[t, 4] += 1
    elif kind == 'pairing':          # S0-like: phone app / LAN scanner probing the device
        L = rng.integers(2, 10)
        X[t:t + L, 6] += rng.poisson(rng.uniform(3, 10), L)
        X[t:t + L, 7] += rng.poisson(2, L)
    return X


MIMICS = ['firmware', 'discovery', 'upload', 'pairing']


# ----------------------------------------------------------------- staged attacks
def add_attack(rng, X, kind, kappa=None, slow=1.0):
    """kind: 'flood' (Mirai-like DDoS impact) or 'exfil' (APT-like data theft).
    kappa scales intensity, slow stretches inter-stage gaps (low-and-slow adversary).
    Returns dict of stage start ticks."""
    m = 6  # ticks per minute
    if kappa is None:                      # heterogeneous attacker tooling
        kappa = rng.uniform(0.25, 1.0) if slow == 1 else rng.uniform(0.15, 0.4)
    recon = rng.random() < 0.7             # 30% arrive via cloud/app credential, no probing
    lateral = rng.random() < 0.7           # 30% go straight from foothold to impact
    t0 = int(rng.integers(ENROL + 30, 2 * 360))
    t1 = t0 + int(rng.uniform(5, 20) * m * slow)
    t2 = t1 + int(rng.uniform(10, 45) * m * slow)
    t3 = t2 + int(rng.uniform(10, 45) * m * slow)
    t3 = min(t3, T - 60)
    t2 = min(t2, t3 - 6); t1 = min(t1, t2 - 6)
    # S0 reconnaissance: inbound credential probing
    L = t1 - t0
    if recon:
      X[t0:t1, 6] += rng.poisson(8 * kappa, L)
      X[t0:t1, 7] += rng.poisson(4 * kappa, L)
      X[t0:t1, 2] += rng.poisson(30 * kappa, L)
    # S1 foothold: payload download + C2 beaconing for the rest of the trace
    Ld = int(rng.integers(1, 4))
    X[t1:t1 + Ld, 1] += _lognorm(rng, rng.uniform(150, 700), 0.3, Ld)
    X[t1, 4] += 1; X[t1, 10] += rng.random() < 0.7
    period = int(rng.uniform(3, 12) * (3 if slow > 1 else 1))     # ticks between beacons
    jitter = rng.uniform(0.05, 0.4) if slow == 1 else rng.uniform(0.25, 0.5)
    beacons = np.arange(t1 + Ld, T, period)
    X[beacons, 0] += _lognorm(rng, 0.6, 0.3, len(beacons))
    X[beacons, 3] += 1
    reg = np.clip(rng.normal(1 - jitter * 1.4, 0.08, T - t1), 0, 1)
    X[t1 + Ld:, 11] = np.maximum(X[t1 + Ld:, 11], reg[Ld:])
    X[t1 + Ld, 4] += 1
    # S2 lateral movement: LAN scanning and brute force
    L = t3 - t2
    if lateral:
      X[t2:t3, 5] += rng.poisson(15 * kappa, L)
      X[t2:t3, 8] += rng.poisson(10 * kappa, L)
      X[t2:t3, 9] += rng.poisson(5 * kappa, L)
      X[t2:t3, 2] += rng.poisson(60 * kappa, L)
    # S3 impact
    L = int(rng.integers(60, 240))
    e = min(T, t3 + L); L = e - t3
    if kind == 'flood':
        X[t3:e, 2] += rng.poisson(4000 * kappa, L)
        X[t3:e, 0] += _lognorm(rng, 2500 * kappa, 0.3, L)
        X[t3:e, 3] += rng.integers(1, 4)
    else:
        X[t3:e, 0] += _lognorm(rng, 700 * kappa, 0.3, L)
        X[t3:e, 2] += rng.poisson(500 * kappa, L)
        X[t3, 4] += 1; X[t3:e, 3] += 1
    return dict(t0=t0, t1=t1, t2=t2, t3=t3, recon=bool(recon), lateral=bool(lateral), kappa=float(kappa))


def make_split(rng, n_benign, n_mimic, n_flood, n_exfil, kappa=None, slow=1.0):
    Xs, meta = [], []
    for _ in range(n_benign):
        d = DEVICE_TYPES[rng.integers(len(DEVICE_TYPES))]
        Xs.append(benign_trace(rng, d)); meta.append(dict(kind='benign', dtype=d))
    for i in range(n_mimic):
        d = DEVICE_TYPES[rng.integers(len(DEVICE_TYPES))]
        k = MIMICS[i % 4]
        Xs.append(add_mimic(rng, benign_trace(rng, d), k)); meta.append(dict(kind='mimic_' + k, dtype=d))
    for kind, n in (('flood', n_flood), ('exfil', n_exfil)):
        for _ in range(n):
            d = DEVICE_TYPES[rng.integers(len(DEVICE_TYPES))]
            X = benign_trace(rng, d)
            st = add_attack(rng, X, kind, kappa, slow)
            meta.append(dict(kind='attack_' + kind, dtype=d, **st)); Xs.append(X)
    return np.stack(Xs), meta


def perturb(rng, X, noise=0.0, sample_k=1, doh=False):
    """Measurement impairments applied to a copy of X."""
    X = X.copy()
    if noise > 0:
        X[:, :, [0, 1]] *= rng.lognormal(0, noise, X[:, :, [0, 1]].shape)
        for j in (2, 3, 5, 6, 8, 9):
            X[:, :, j] = np.maximum(0, X[:, :, j] * rng.lognormal(0, noise, X[:, :, j].shape))
        X[:, :, 11] = np.clip(X[:, :, 11] + rng.normal(0, noise / 2, X[:, :, 11].shape) * (X[:, :, 11] > 0), 0, 1)
    if sample_k > 1:   # 1-in-k packet sampling: counts thinned, volumes re-scaled with error
        p = 1.0 / sample_k
        for j in (2, 6, 7, 8):
            X[:, :, j] = rng.binomial(np.round(X[:, :, j]).astype(np.int64), p) / p
        for j in (3, 5, 9):    # distinct-count features lose rare members
            n = np.round(X[:, :, j]).astype(np.int64)
            X[:, :, j] = rng.binomial(n, 1 - (1 - p) ** 3)
        X[:, :, [0, 1]] = rng.poisson(X[:, :, [0, 1]] * p) / p
    if doh:
        X[:, :, 10] = 0
    return X
