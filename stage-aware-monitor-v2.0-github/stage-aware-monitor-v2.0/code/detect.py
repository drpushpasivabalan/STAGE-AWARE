"""Feature normalisation, event lexicon, and the learned detectors (GBM, Isolation Forest)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sim import ENROL, T

FLOOR = np.array([5., 5., 10., 1., 1., 1., 1., 1., 1., 1., 1., 0.1], np.float32)

# name, stage, weight, minimum tier needed to observe it
EVENTS = [
    ('probe',   0, 0.5, 1),
    ('dl_new',  1, 0.6, 1),
    ('dns_new', 1, 0.1, 1),
    ('beacon',  1, 0.7, 2),
    ('lanscan', 2, 0.6, 1),
    ('failed',  2, 0.5, 1),
    ('ports',   2, 0.3, 1),
    ('upsurge', 3, 0.7, 1),
    ('flood',   3, 0.8, 1),
]
COARSE = [('c_conn', 0, 0.35), ('c_down', 1, 0.35), ('c_up', 3, 0.6), ('c_pkts', 3, 0.6)]


ADAPT = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0], bool)   # features with adaptive baselines


def zscores(X, half_life_ticks=60):
    """Robust per-device z-scores.  Volume/count features use an EWMA baseline (slowed while
    anomalous) with a relative tolerance, so long benign sessions become the new normal."""
    base = X[:, :ENROL]
    med = np.median(base, axis=1)
    mad = np.median(np.abs(base - med[:, None]), axis=1) * 1.4826
    sc = np.maximum(mad, FLOOR)
    a = 1 - 0.5 ** (1 / half_life_ticks)
    Z = np.empty_like(X, dtype=np.float32)
    mu = med.copy()
    for t in range(X.shape[1]):
        s = np.where(ADAPT, np.maximum(sc, 0.25 * np.abs(mu)), sc)
        z = (X[:, t] - mu) / s
        Z[:, t] = z
        if t >= ENROL:
            r = np.where(np.abs(z) < 3, a, a / 2)
            mu = np.where(ADAPT, (1 - r) * mu + r * X[:, t], mu)
    return Z


def fine_events(X, Z):
    n = X.shape[0]
    E = np.zeros((n, T, len(EVENTS)), bool)
    prev = lambda A: np.concatenate([np.zeros_like(A[:, :1]), A[:, :-1]], axis=1)
    E[..., 0] = (X[..., 7] >= 3) & (Z[..., 6] > 4)
    E[..., 1] = (Z[..., 1] > 6) & (X[..., 4] >= 1)
    E[..., 2] = (X[..., 10] >= 1) & (X[..., 4] >= 1)
    E[..., 3] = X[..., 11] >= 0.6
    E[..., 4] = (X[..., 5] >= 8) & (Z[..., 5] > 4)
    E[..., 5] = (X[..., 8] >= 5) & (Z[..., 8] > 4)
    E[..., 6] = (X[..., 9] >= 6) & (Z[..., 9] > 4)
    E[..., 7] = (Z[..., 0] > 8) & (prev(Z[..., 0]) > 8) & (X[..., 0] >= 150)
    E[..., 8] = (Z[..., 2] > 10) & (prev(Z[..., 2]) > 10) & (X[..., 2] >= 1000)
    return E


def coarse_counters(X):
    """60-s sums available at tier 0 (every tick holds the sum of the last 6 ticks)."""
    conn = X[..., 6] + X[..., 3] + X[..., 5] + X[..., 8]
    C = np.stack([X[..., 0], X[..., 1], X[..., 2], conn], -1)
    cs = np.cumsum(C, axis=1)
    S = cs.copy(); S[:, 6:] = cs[:, 6:] - cs[:, :-6]
    return S


def coarse_events_and_score(X, half_life_min=10.0):
    """Tier-0 view: 60-s sums compared with a slowly adapting per-device baseline
    (EWMA of the minute sums, frozen while an anomaly is in progress)."""
    S = coarse_counters(X)
    mins = np.arange(5, T, 6)
    M = S[:, mins]                                   # (n, minutes, 4)
    nb = ENROL // 6
    med = np.median(M[:, :nb], axis=1)
    mad = np.median(np.abs(M[:, :nb] - med[:, None]), axis=1) * 1.4826
    sc = np.maximum(mad, np.array([20., 20., 40., 3.]))
    a = 1 - 0.5 ** (1 / half_life_min)
    Zc = np.zeros_like(M)
    mu = med.copy()
    for k in range(M.shape[1]):
        z = (M[:, k] - mu) / np.maximum(sc, 0.25 * mu)   # relative tolerance for busy devices
        Zc[:, k] = z
        if k >= nb:
            upd = np.abs(z) < 3                          # do not learn from anomalies
            mu = np.where(upd, (1 - a) * mu + a * M[:, k], (1 - a / 2) * mu + (a / 2) * M[:, k])
    E = np.zeros((X.shape[0], T, 4), bool)
    Em = np.stack([Zc[..., 3] > 5, Zc[..., 1] > 6,
                   (Zc[..., 0] > 8) & (M[..., 0] >= 900), (Zc[..., 2] > 8) & (M[..., 2] >= 6000)], -1)
    E[:, mins] = Em
    score = np.full((X.shape[0], T), -np.inf, np.float32)
    score[:, mins] = Zc.max(-1)
    return E, score


def window_features(Z):
    """GBM input at tick t: current z-scores plus mean and max over the last 6 ticks."""
    n, T_, F = Z.shape
    cs = np.cumsum(Z, axis=1)
    m = cs.copy(); m[:, 6:] = cs[:, 6:] - cs[:, :-6]; m /= 6
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.concatenate([np.repeat(Z[:, :1], 5, axis=1), Z], axis=1)
    mx = sliding_window_view(pad, 6, axis=1).max(-1)
    return np.concatenate([Z, m, mx], -1).astype(np.float32)


def labels(meta):
    y = np.zeros((len(meta), T), np.int8)
    for i, m in enumerate(meta):
        if m['kind'].startswith('attack'):
            y[i, m['t1']:] = 1
    return y


def train_models(Ztr, meta_tr, rng):
    W = window_features(Ztr)
    y = labels(meta_tr)
    W = W[:, ENROL:].reshape(-1, W.shape[-1]); y = y[:, ENROL:].ravel()
    keep = (y == 1) | (rng.random(len(y)) < 0.08)
    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=5,
                                         class_weight='balanced', random_state=int(rng.integers(1 << 30)))
    gbm.fit(W[keep], y[keep])
    Zb = Ztr[:, ENROL:][y.reshape(Ztr.shape[0], -1) == 0]
    Zb = Zb[rng.random(len(Zb)) < 0.05]
    iso = IsolationForest(n_estimators=100, max_samples=256, random_state=int(rng.integers(1 << 30)))
    Zb = Zb[:, :11]
    iso.fit(np.sign(Zb) * np.log1p(np.abs(Zb)))
    return gbm, iso


def score_all(gbm, iso, Z):
    n = Z.shape[0]
    W = window_features(Z)
    R = gbm.predict_proba(W.reshape(-1, W.shape[-1]))[:, 1].reshape(n, T).astype(np.float32)
    Z0 = Z.copy(); Z0[..., 11] = 0          # timing regularity not yet estimable
    W0 = window_features(Z0)
    Rn = gbm.predict_proba(W0.reshape(-1, W0.shape[-1]))[:, 1].reshape(n, T).astype(np.float32)
    Zl = np.sign(Z[..., :11]) * np.log1p(np.abs(Z[..., :11]))
    S = (-iso.score_samples(Zl.reshape(-1, 11))).reshape(n, T).astype(np.float32)
    return R, Rn, S
