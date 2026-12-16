# Changelog

## 2026-12-15 — HPVsim 4 port and GLOBOCAN 2024 calibration
- Ported to HPVsim 4 / Starsim 4 (scenarios now use `ss.vaccinate`/`ss.screen`/`ss.treat`).
- Sexual network fitted to the 2022 Tanzania DHS (`fit_network.py`).
- Recalibrated to GLOBOCAN 2024 cancers by age, ASR and genotype shares, with a gamma CIN duration
  and onset-to-detection lag fitted; best fit in `results/tanzania_pars.json`, top 50 trials in
  `results/tanzania_pars_top.csv`.
- `make_sim(use_calib=True|i)` and `make_sims(n_pars=N, n_seeds=M)` run the calibrated parameter sets;
  scenarios run over the top parameter sets.
- Removed the HPVsim 2/3 artifacts (`tanzania_pars.obj`, GLOBOCAN 2020 targets, legacy debut data).

## 2026-06-05 — v2.3.0 modernization
- Rebuilt onto hpvsim v2.3.0; Tanzania parameters folded into `make_sim` (single-country
  convention).
- Ported data and calibration framework from `hpvsim_1dose`; replaced the dead
  Nov-2023 parameter object.
- Validated the existing calibration under v2.3.0 (baseline ASR ≈ 60.7 vs Globocan 62.5)
  — no recalibration required.
- Added illustrative VIA-vs-HPV screen-&-treat scenarios, smoke + validation tests, CI,
  README, and packaging.
