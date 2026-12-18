"""Development-seed calibration of the new controls' operating grids (seeds 1000-1004 only).
Chooses theta_sg and q_cs grids so that their validation cost brackets the stage-aware cost."""
import sys, time, json, numpy as np
from exp import *
seed = int(sys.argv[1])
rng, X, meta, sp = gen_seed(seed)
M = lambda ix: [meta[i] for i in ix]
mtr, mv = M(sp['train']), M(sp['val'])
gbm, iso = train_models(zscores(X[sp['train']]), mtr, rng)
dv = prep(X[sp['val']], gbm, iso, fixed=False)
gv = gateways(len(mv), rng)
out = {}
def go(pol, p):
    t = time.time(); o = run_policy(pol, dv, mv, rng, p, gv)
    th = calibrate(o['score'], mv); r, _ = evaluate(o['score'], th, o, mv)
    return dict(cost=r['cost_rel'], pre=r['pre_impact'], cap=r['cap_ratio'], s=round(time.time() - t, 1))
out['SA'] = go('SA', {})
for th in (0.35, 0.5, 0.6, 0.7, 0.8, 0.9): out[f'SG_{th}'] = go('SG', dict(theta_sg=th))
for q in (3, 4, 5, 6, 8, 10): out[f'CS_{q}'] = go('CS', dict(q_cs=q))
print(seed, json.dumps(out))
json.dump(out, open(f'../results/dev_{seed}.json', 'w'))
