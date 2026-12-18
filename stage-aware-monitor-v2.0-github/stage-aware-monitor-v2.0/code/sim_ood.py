"""Independently designed evaluation scenario (Reviewer 2, comment 2).

Written separately from sim.py and never used for training, calibration or parameter choice.
The controller, the classifier and every threshold are frozen from the main experiment and
applied unchanged.  The scenario deliberately breaks cues that the main generator shares with
the event lexicon:

Benign side
  * Different device population (thermostat, doorbell, smart TV, voice speaker, NVR) with
    heavy-tailed (Pareto) burst sizes, regime switching and diurnal drift, i.e. naturally
    variable encrypted traffic with frequent new CDN destinations.
  * Benign software updates: staged downloads from several new servers with retries, a reboot
    that reconnects to many destinations, and post-update periodic polling that is as regular
    as a C2 beacon.
Attack side (stage onsets t0..t3 recorded by this generator)
  * 'cloud_takeover': no reconnaissance and no new download server; the payload arrives over an
    already-known cloud destination and C2 reuses it (no novel destination for regularity).
  * 'local_lateral': lateral movement is switched locally (same Wi-Fi/LAN segment) and never
    crosses the gateway, so stage S2 is invisible at the gateway.
  * 'chunked_dropper': the payload is fetched in small chunks over several minutes, beacons
    are heavily jittered (0.45-0.7), impact is a flood.
  * 'classic_wide': the full chain with timings drawn log-uniformly over 2-120 min.
"""
import numpy as np
from sim import T, ENROL, F

DTYPES = {  # up, down, pkts, ext, int, inc, fail, ports, novelty rate
    'thermostat': (0.3, 0.3, 2., 0.4, 0.02, 0.03, 0.01, 1., 0.004),
    'doorbell':   (3., 1.5, 20., 1.5, 0.1, 0.2, 0.05, 2., 0.008),
    'tv':         (2., 40., 60., 4., 0.4, 0.3, 0.2, 3., 0.03),
    'speaker':    (0.8, 2., 10., 1.5, 0.3, 0.2, 0.05, 2., 0.02),
    'nvr':        (80., 3., 120., 1.2, 2.0, 0.5, 0.05, 2., 0.006),
}
NAMES = list(DTYPES)


def benign(rng, dt):
    up, dn, pk, ext, it, inc, fl, po, nov = DTYPES[dt]
    X = np.zeros((T, F), np.float32)
    hours = np.arange(T) / 360.0
    diurnal = 1 + 0.5 * np.sin(2 * np.pi * (hours + rng.uniform(0, 24)) / 24)
    regime = np.ones(T)
    s = 0
    while s < T:                                   # regime switching (idle / active / heavy)
        L = int(rng.geometric(1 / 120)); regime[s:s + L] = rng.choice([0.4, 1.0, 3.0], p=[0.3, 0.5, 0.2]); s += L
    act = diurnal * regime
    burst = np.minimum(rng.pareto(2.2, T) + 1, 30)  # heavy-tailed bursts
    X[:, 0] = up * act * burst ** 0.5 * rng.lognormal(0, 0.5, T)
    X[:, 1] = dn * act * burst * rng.lognormal(0, 0.5, T)
    X[:, 2] = rng.poisson(pk * act * burst ** 0.7)
    X[:, 3] = rng.poisson(ext * act)
    X[:, 5] = rng.poisson(it * regime)
    X[:, 6] = rng.poisson(inc, T)
    X[:, 8] = rng.poisson(fl * act)
    X[:, 9] = np.maximum(1, rng.poisson(po * regime))
    X[:, 4] = rng.random(T) < nov * act
    X[:, 7] = rng.random(T) < 0.006
    X[:, 10] = (X[:, 4] > 0) & (rng.random(T) < 0.5)
    X[:, 11] = np.where(X[:, 4] > 0, rng.beta(2, 4, T), 0)
    return X


def software_update(rng, X):
    t = int(rng.integers(ENROL + 30, T - 400))
    for k in range(rng.integers(2, 5)):            # staged pieces from several new servers, retries
        s = t + k * int(rng.integers(3, 30)); L = int(rng.integers(2, 10))
        X[s:s + L, 1] += rng.lognormal(np.log(rng.uniform(300, 2500)), 0.4, L)
        X[s:s + L, 2] += rng.poisson(500, L)
        X[s, 4] += 1; X[s, 10] += rng.random() < 0.8
        X[s:s + L, 8] += rng.poisson(1.5, L)
    r = t + int(rng.integers(40, 120))             # reboot: reconnect burst
    X[r:r + 3, 3] += rng.poisson(6, 3); X[r:r + 3, 4] += rng.poisson(2, 3); X[r:r + 3, 9] += 3
    per = int(rng.integers(3, 12))                 # post-update polling: regular like a beacon
    pol = np.arange(r + 3, min(T, r + 3 + int(rng.integers(60, 400))), per)
    X[pol, 0] += 0.5; X[pol, 3] += 1
    X[r + 3:pol[-1] if len(pol) else r + 3, 11] = np.maximum(X[r + 3:pol[-1] if len(pol) else r + 3, 11],
                                                             rng.uniform(0.55, 0.85))
    return X


def attack(rng, X, variant):
    m = 6
    kappa = rng.uniform(0.3, 1.0)
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    recon = variant in ('local_lateral', 'chunked_dropper', 'classic_wide')
    lateral = variant in ('cloud_takeover', 'chunked_dropper', 'classic_wide')   # gateway-visible lateral
    t0 = int(rng.integers(ENROL + 30, 3 * 360))
    gaps = [lu(2, 120) for _ in range(3)] if variant == 'classic_wide' else [rng.uniform(3, 25), rng.uniform(5, 60), rng.uniform(5, 60)]
    t1 = t0 + int(gaps[0] * m); t2 = t1 + int(gaps[1] * m); t3 = min(t2 + int(gaps[2] * m), T - 60)
    t2 = min(t2, t3 - 6); t1 = min(t1, t2 - 6)
    if recon:
        L = t1 - t0
        X[t0:t1, 6] += rng.poisson(6 * kappa, L); X[t0:t1, 7] += rng.poisson(3 * kappa, L)
        X[t0:t1, 2] += rng.poisson(20 * kappa, L)
    # foothold
    if variant == 'cloud_takeover':                # payload over a known destination: no novelty
        X[t1:t1 + 2, 1] += rng.lognormal(np.log(rng.uniform(100, 400)), 0.3, 2)
    elif variant == 'chunked_dropper':
        L = int(rng.integers(12, 40))
        X[t1:t1 + L, 1] += rng.lognormal(np.log(rng.uniform(10, 40)), 0.3, L)
        X[t1, 4] += 1
    else:
        Ld = int(rng.integers(1, 4))
        X[t1:t1 + Ld, 1] += rng.lognormal(np.log(rng.uniform(150, 900)), 0.3, Ld)
        X[t1, 4] += 1; X[t1, 10] += rng.random() < 0.6
    period = int(rng.uniform(2, 18))
    jit = rng.uniform(0.45, 0.7) if variant == 'chunked_dropper' else rng.uniform(0.05, 0.4)
    b = np.arange(t1 + 2, T, period)
    X[b, 0] += rng.lognormal(np.log(0.5), 0.3, len(b))
    if variant != 'cloud_takeover':
        X[b, 3] += 1
        X[t1 + 2:, 11] = np.maximum(X[t1 + 2:, 11], np.clip(rng.normal(1 - jit * 1.4, 0.08, T - t1 - 2), 0, 1))
    # lateral (only gateway-visible variants touch gateway features)
    if lateral:
        L = t3 - t2
        X[t2:t3, 5] += rng.poisson(12 * kappa, L); X[t2:t3, 8] += rng.poisson(8 * kappa, L)
        X[t2:t3, 9] += rng.poisson(4 * kappa, L); X[t2:t3, 2] += rng.poisson(40 * kappa, L)
    # impact
    L = int(rng.integers(60, 240)); e = min(T, t3 + L); L = e - t3
    if variant in ('chunked_dropper',) or (variant == 'classic_wide' and rng.random() < 0.5):
        X[t3:e, 2] += rng.poisson(3500 * kappa, L); X[t3:e, 0] += rng.lognormal(np.log(2000 * kappa), 0.3, L)
        kind = 'flood'
    else:
        X[t3:e, 0] += rng.lognormal(np.log(600 * kappa), 0.3, L); X[t3:e, 2] += rng.poisson(400 * kappa, L)
        kind = 'exfil'
        if variant != 'cloud_takeover':
            X[t3, 4] += 1
        X[t3:e, 3] += 1
    return dict(t0=t0, t1=t1, t2=t2, t3=t3, recon=recon, lateral=lateral, kappa=float(kappa),
                variant=variant, impact=kind)


VARIANTS = ['cloud_takeover', 'local_lateral', 'chunked_dropper', 'classic_wide']


def make_ood(rng, n_benign=240, n_update=60, n_per_variant=15):
    Xs, meta = [], []
    for _ in range(n_benign):
        d = NAMES[rng.integers(len(NAMES))]; Xs.append(benign(rng, d)); meta.append(dict(kind='benign', dtype=d))
    for _ in range(n_update):
        d = NAMES[rng.integers(len(NAMES))]; Xs.append(software_update(rng, benign(rng, d)))
        meta.append(dict(kind='mimic_update', dtype=d))
    for v in VARIANTS:
        for _ in range(n_per_variant):
            d = NAMES[rng.integers(len(NAMES))]; X = benign(rng, d)
            st = attack(rng, X, v); meta.append(dict(kind='attack_' + st['impact'], dtype=d, **st)); Xs.append(X)
    return np.stack(Xs), meta
