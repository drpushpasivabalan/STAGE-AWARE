# Stage-Aware Self-Adaptive Security Monitoring for IoT Edge Gateways — reproduction package v2.0

Code and results for the revised manuscript *Stage-Aware Self-Adaptive Security Monitoring for Internet of
Things Edge Gateways under Processing Budgets* (R. Pushpalakshmi, VIT Vellore), IJIES paper 20267661,
revision in response to review.

## What changed from v1 (first submission)

| Area | v1 | v2 |
|---|---|---|
| Fine features at Tier 0 | computed at every tick regardless of tier | computed only from recorded ticks; counter baselines updated once a minute at Tier 0, others frozen (`controller.OnlineFeatures`) |
| Budget | cap on cost above each policy's floor; audits outside | **total** cap `N*c0 + beta*N*(c2-c0)` incl. Tier-0 floor and audits; audits charged first; spend checked every tick (`cap_ratio`) |
| Anomaly-triggered | given "the same budget" | reported **uncapped** (its Tier-1 floor exceeds the cap) |
| Split | random permutation | stratified by trace kind (exact counts) |
| Controls | AF, AL, AC, AT, RE, DC | + stage-agnostic evidence `SG`, coarse-score trigger `CS`, hybrid `HY` (SA + sweeps); knob grids; matched-cost interpolation |
| Planner | greedy, claimed optimal | greedy + exact DP on sampled binding ticks (`exact_mckp`) to measure the gap |
| Seeds | evaluation 2000-2009 (examined during writing) | **holdout 3000-3009**, generated after the code was frozen; dev 1000-1009 |
| Independent scenario | — | `sim_ood.py`, separately designed; frozen models/thresholds, plus benign-only recalibration set |
| Statistics | mean of per-seed medians | pooled shares + seed-cluster bootstrap CIs, pooled medians, Wilson CIs, paired seed differences, horizon curves |
| Benchmark | 40 flows, batch 40 | + hardware record, load (5-160 flows) and batch (10/40/160) sweeps, controller cost vs N, warm-up; fixed 12-vs-11 feature bug |

Post-hoc change disclosed in the paper (Section 5.5): after the first holdout run, the RE/DC baselines'
priority tie-break (by device index, which starved the same devices when the cap bound) was changed to
"ongoing visits first", and all seeds were rerun. The stage-aware controller was not changed.

## Layout

```
code/
  sim.py          main traffic simulator (unchanged generator)
  sim_ood.py      independently designed scenario (never used for training/calibration/tuning)
  detect.py       z-scores, 13-event lexicon, coarse events, GBM + Isolation Forest training
  controller.py   online feature pipeline, stage-aware controller, SG/CS/HY/RE/DC/AT, enforced cap, exact allocator
  exp.py          stratified splits, calibration, metrics, per-trace logs (timing conventions in the docstring)
  bench.py        CPU cost per tier, load/batch sweeps, hardware record -> results/tier_costs.json
  dev_calib.py    grid setting for SG and CS on development seed 1000 (validation partition only)
  run_all.py      one holdout seed: all configurations, ablations, stress tests, independent scenario
  aggregate.py    -> results/summary.json (all numbers in the paper)
  figs.py         Figs. 4-7 ; fig_example.py  Fig. 3 (+ results/example.json)
figs/             all figures; fig1.dot, fig2.dot are Graphviz sources of Figs. 1-2
results/
  tier_costs.json           measured costs, load model, hardware
  seed_<s>.json             per-configuration metrics and frozen thresholds
  logs_<s>.pkl.gz           per-trace logs (alert tick, stage onsets, Tier-2 share) for every configuration,
                            planner-gap samples, contention, test and OOD metadata
  tiers_<s>.npz             per-tick tier sequences for the main policies
  summary.json              aggregated results
```

## Reproduce

Python 3.11+ (tested 3.13), packages in `requirements.txt`. From `code/`:

```bash
OMP_NUM_THREADS=1 python bench.py          # machine-dependent; shipped tier_costs.json reproduces the paper
for s in 3000 3001 3002 3003 3004 3005 3006 3007 3008 3009; do OMP_NUM_THREADS=1 python run_all.py $s; done   # ~14 min/seed
python aggregate.py && python figs.py && python fig_example.py
dot -Tpng ../figs/fig1.dot -o ../figs/fig1_architecture.png; dot -Tpng ../figs/fig2.dot -o ../figs/fig2_tiers.png
```

Table/figure map: Table 2 `tier_costs.json`; Tables 4-12 and Figs. 4-7 `summary.json` (built by `aggregate.py`);
Fig. 3 `fig_example.py`. All data are synthetic and deterministic given the seed.

## Licence

Code is released under the MIT License (see `LICENSE`). The synthetic results in `results/` and the figures in
`figs/` may be reused under the same terms.

## Citation

If you use this package, please cite the article (see `CITATION.cff`; GitHub shows a "Cite this repository"
button for it). Version 2.0 corresponds to the release tag `v2.0`.
