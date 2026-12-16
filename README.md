# hpvsim_tanzania

An [HPVsim](https://hpvsim.org) model of cervical cancer in Tanzania, built on HPVsim 4 / Starsim 4.
It is calibrated to GLOBOCAN 2024 cancer incidence, and its sexual network is fitted to the 2022
Tanzania DHS.

## Install

Python 3.12 or later (Starsim 4 requires it).

```bash
git clone https://github.com/hpvsim/hpvsim_tanzania.git
cd hpvsim_tanzania
python -m venv .venv && source .venv/bin/activate   # or a conda environment
pip install -r requirements.txt
hpvsim-download-data                                # HPVsim's demographic data (~30 MB, once)
pytest tests/ -n 4                                  # 5 tests, under a minute
```

`requirements.txt` installs HPVsim from the `combined-tanzania-fixes` branch of
[starsimhub/hpvsim](https://github.com/starsimhub/hpvsim). It contains the fixes this calibration
needs and is under review; once they are merged it will point at the released HPVsim. Run
everything from the repository root, since the scripts read `data/` and `results/` by relative path.

## How to run

```python
import run_sim as rs

sim = rs.make_sim(use_calib=True)        # the best fit (results/tanzania_pars.json)
sim.run(); sim.plot()

sim = rs.make_sim(use_calib=2)           # the 3rd-best trial (results/tanzania_pars_top.csv)

msim = rs.make_sims(n_pars=5, n_seeds=2) # the top 5 parameter sets x 2 seeds, as a MultiSim
msim.run(); msim.plot()
```

By default a sim runs 1960-2100 with 20,000 agents and quarterly steps (about 1.5 minutes); `debug=1`
gives a quick, coarse run (2,000 agents, yearly steps, from 1980). `make_sims()` passes other
arguments to `make_sim()` (e.g. `stop=2050`, `debug=1`). Give it `interventions` as a function
that returns a list, since each sim needs its own copies.

```bash
python run_scenarios.py     # Baseline vs WHO 90-70-90, over the top 5 parameter sets
python plot_scenarios.py    # the same, plus the ASR figure (figures/tanzania_scenarios_asr.png)
python plot_prevalence.py   # HPV prevalence by age with no vaccination, to 2100 (figures/tanzania_prevalence_by_age.png; ~3 min)
python run_calibration.py   # refit: multi-core VM only (~30 min with 150 workers for 2000 trials x 3 runs)
python fit_network.py       # refit the sexual network to the DHS (before recalibrating)
```

## What's here

| File | Purpose |
|------|---------|
| `run_sim.py` | The Tanzania sim: `make_sim()`, `make_sims()`, `run_sim()`. Tanzania's network parameters (DHS-fitted layer probabilities, debut ages) and the natural-history structure are defined here. |
| `run_calibration.py` | The calibration (`sim.fit()` with Optuna): targets, weights, parameter bounds, and `plot_calib()`, which reruns the top trials and draws `figures/tanzania_calib.png`. |
| `fit_network.py` | Fits the sexual network's layer probabilities and casual partnership duration to the DHS; writes `results/network_fit.json`. Its values are copied into `run_sim.py`. |
| `run_scenarios.py`, `plot_scenarios.py` | Baseline (status quo) vs WHO 90-70-90 vaccination and screen-and-treat scenarios, to 2100. |
| `plot_prevalence.py` | HPV prevalence in women by age, 1980-2100, with no vaccination: ages 25-60 crude and age-standardised, to separate population ageing from changes within age groups. |
| `analyzers.py` | `cohort_cancers` (cancers in a birth cohort) and `dhs_behaviour` (model equivalents of the DHS indicators, for `fit_network.py`). |
| `utils.py` | Plotting font. |
| `results/tanzania_pars.json` | The best-fit parameter values. |
| `results/tanzania_pars_top.csv` | The best 50 calibration trials, best first, with their objective. |
| `data/` | Calibration targets, DHS behaviour indicators, and validation data (see below). |
| `tests/` | Smoke tests, the best fit's ASR, and the scenarios. |

## Calibration

The calibration fits GLOBOCAN 2024 cervical cancer cases by 5-year age group (25-29 to 75+), the ASR
(24.8 per 100,000) and the genotype shares in cancers. It uses Optuna, with 2000 trials, each
scored by the mean of 3 runs. Ages 55+ are down-weighted (0.5 at 55-64, 0.25 at 65+). The
registries agree on the age shape up to the mid-50s but not on how steeply rates rise after that.

The fitted parameters are:
- `beta`
- the CIN progression rate (`cin_fn.k`) for HPV16, HPV18 and the other high-risk types
- the cancer probability (`cancer_fn.transform_prob`) for the same three groups
- the mean time from cancer onset to detection
- the shape and mean of a gamma CIN duration

The CIN duration's shape is below 1, so the chance of regressing falls the longer a lesion lasts:
most CIN regresses within a couple of years, and a minority persists for decades. Cancer death is
timed from onset (lognormal, mean 5 years).

`results/tanzania_pars.json` is the best fit. Starsim takes it as the trial whose neighbours score
best, rather than the single lowest score, since with fresh seeds at each trial the lowest is partly
luck. So it is not always the first row of `results/tanzania_pars_top.csv`.

How well it fits:
- Cancers by age match GLOBOCAN up to 50-55. Above that the model is 20-35% low.
- The median age at cancer detection is 52; Tanzanian registries report a mean of about 55.
- Genotype shares in cancers are close to the data.
- HPV prevalence peaks at about 23% at ages 25-35. Tanzanian surveys give about 19-20% overall.
- Model CIN2+ prevalence (8-11% at ages 30-60) is above the HSIL prevalence of HIV-negative women in
  the PROTECT study (2-7%).

HIV is not modelled.

## Data

| File | Source |
|------|--------|
| `tanzania_cancer_cases_2024.csv`, `tanzania_asr_cancer_incidence_2024.csv` | GLOBOCAN 2024 (IARC); see `data/README_globocan2024.md` |
| `tanzania_cancer_types.csv` | HPV genotypes in cervical cancer (ICO/IARC HPV Information Centre) |
| `tanzania_dhs2022_behaviour.csv` | 2022 Tanzania DHS: marriage, non-marital partners in the last 12 months, and lifetime partners, by sex and age |
| `tanzania_prevalence_validation.csv` | Validation only, not fitted: HPV prevalence, HSIL and VIA positivity by age (sources in the file) |
