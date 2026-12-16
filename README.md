# hpvsim_tanzania

An [HPVsim](https://hpvsim.org) model of cervical cancer for Tanzania, calibrated to
Globocan/IARC incidence data. Built on **hpvsim v2.3.0**.

## Install

```bash
pip install -r requirements.txt
```

Requires `hpvsim==2.3.0`.

## What's here

| File | Purpose |
|------|---------|
| `run_sim.py` | Defines the Tanzania simulation (`make_sim`, `run_sim`). Tanzania-specific parameters (sexual behaviour, mixing, layer probabilities) are inlined here. |
| `run_calibration.py` | Calibrates the model to Tanzania data (`hpv.Calibration`). |
| `run_scenarios.py` | Illustrative screen-&-treat scenarios (VIA vs HPV-test). |
| `utils.py` | Fonts, sexual-behaviour data, calibration datafiles. |
| `analyzers.py` | `cohort_cancers` analyzer for projection runs. |
| `data/` | Calibration targets (cancer cases, ASR, genotype distributions) + sexual-behaviour parameters. |
| `results/tanzania_pars.obj` | Calibrated parameter set (validated under v2.3.0). |
| `tests/` | Smoke + validation tests. |

## Data provenance

- `tanzania_asr_cancer_incidence.csv`, `tanzania_cancer_cases.csv` — Globocan/IARC
  cervical cancer incidence (ASR ≈ 62.5 per 100,000, 2020).
- `tanzania_cancer_types.csv`, `tanzania_cin3_types.csv` — HPV genotype distribution in
  cancers / CIN3 (ICO/IARC HPV Information Centre).
- `sb_pars_{women,men}_lognormal.csv` — DHS-fitted sexual-debut distributions.

Data and the calibration framework were ported from `hpvsim_1dose`.

## How to run

```python
import run_sim as rs

sim = rs.make_sim(use_calib=True)        # the best fit (results/tanzania_pars.json)
sim.run(); sim.plot()

sim = rs.make_sim(use_calib=2)           # the 3rd-best trial (results/tanzania_pars_top.csv)

msim = rs.make_sims(n_pars=5, n_seeds=2) # the top 5 parameter sets x 2 seeds, as a MultiSim
msim.run(); msim.plot()
```

`make_sims()` passes other arguments to `make_sim()` (e.g. `stop=2100`, `debug=1`); give
`interventions` as a function returning a list, since each sim needs its own copy.

```bash
python run_calibration.py   # refit (multi-core VM, ~30 min for 2000 trials x 3 runs)
python run_scenarios.py     # screening/vaccination scenarios over the top parameter sets
```

## Calibration

Fitted to GLOBOCAN 2024 cervical cancer cases by age (ages 55+ down-weighted), the ASR
(24.8 per 100,000) and genotype shares in cancers, by Optuna (2000 trials, 3 runs per trial).
Fitted parameters: `beta`, CIN progression rate (`cin_fn.k`) and cancer probability
(`cancer_fn.transform_prob`) for HPV16, HPV18 and the others, the onset-to-detection lag,
and the shape and mean of a gamma CIN duration. `results/tanzania_pars.json` is the best fit,
taken as the trial whose neighbours score best, so it is not always the first row of
`results/tanzania_pars_top.csv`, which lists the best 50 trials.

The fit matches cancers by age up to 50-55 and is 20-35% low above that. Model CIN2+
prevalence (8-11% at 30-60) is above the HSIL prevalence of HIV-negative women in PROTECT
(2-7%).

## Testing

```bash
pytest tests/ -k "debug or load or scenarios"   # fast subset (also run in CI)
pytest tests/                                   # full, incl. ~1-2 min ASR validation
```
