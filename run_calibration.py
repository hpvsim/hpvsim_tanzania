"""
Calibrate HPVsim Tanzania (HPVsim 4 / Starsim 4).

Fits to GLOBOCAN 2024 cervical cancers by age and ASR, and the genotype distribution
of cancers, with ``sim.fit()`` and Optuna. Ages 55+ are down-weighted (TARGET_WEIGHTS):
the registries agree on the shape up to the mid-50s but not on how steeply rates
keep rising after that (Jedy-Agba 2020; Tanzania MoH cancer registry 2019-23). The sexual
network is fitted beforehand to DHS 2022 (fit_network.py) and fixed here.

Fitted: ``beta`` and, through the ``natural_history`` function module (Starsim
fits the keyword arguments of a function given as a module), the time from
cancer onset to detection (``dur_undetected``), the per-genotype CIN and cancer
progression pars, and the shape and mean of the gamma CIN duration. Women
acquire HPV soon after debut, so the age of cancers is set mostly by how long
the persistent minority of CIN lasts (the tail of the CIN duration).

Run on a multi-core VM; plotting (``plot_calib``) re-runs the top trials with
the ``age_causal_infection`` analyzer, to check that the age at causal
infection is realistic.
"""
import os
os.environ.update(
    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1',
)

import functools
import inspect
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import hpvsim as hpv
import matplotlib.pyplot as plt

import run_sim as rs


to_run = [
    'run_calibration',
    'plot_calibration',
]
debug = False
n_trials = [2000, 4][debug]
n_workers = [150, 2][debug]
n_runs = [3, 1][debug]  # Runs a point is scored by, so the best trial isn't one lucky run
N_TOP = 20  # Top trials re-run for the plots and the age at causal infection

DATAFILES = ['data/tanzania_cancer_cases_2024.csv', 'data/tanzania_asr_cancer_incidence_2024.csv',
             'data/tanzania_cancer_types.csv']
DATA_YEAR = 2024
PREVFILE = 'data/tanzania_prevalence_validation.csv'  # Validation only, not fitted (sources in the file)

# Loosely weight the old-age tail and the small 25-29 count; genotype shares sum to one target
TARGET_WEIGHTS = {'all_hpv.cancers.25-30': 0.5, 'all_hpv.cancers.55-60': 0.5, 'all_hpv.cancers.60-65': 0.5,
                  'all_hpv.cancers.65-70': 0.25, 'all_hpv.cancers.70-75': 0.25, 'all_hpv.cancers.75+': 0.25,
                  **{f'by_genotype.cancerous_genotype_dist.{g}': 0.25 for g in ['hi5', 'hpv16', 'hpv18', 'ohr']}}


def natural_history(sim,
        dur_undetected=ss.par(3.0, bounds=[1.5, 6.0]),    # Mean years from cancer onset to detection (model-based sojourn 2-5 y; Burger 2020 CISNET)
        k16=ss.par(0.30, bounds=[0.15, 0.45]),             # cin_fn.k: how fast CIN develops
        k18=ss.par(0.25, bounds=[0.10, 0.40]),
        k_other=ss.par(0.20, bounds=[0.10, 0.35]),          # hi5 and ohr
        tp16=ss.par(5e-4, bounds=[1e-4, 5e-3]),            # cancer_fn.transform_prob
        tp18=ss.par(5e-4, bounds=[1e-4, 5e-3]),
        tp_other=ss.par(3e-4, bounds=[5e-5, 3e-3]),
        cin_shape=ss.par(rs.CIN_SHAPE, bounds=[0.15, 0.8]),  # Gamma CIN duration: shape (< 1: falling regression hazard)
        cin_mean=ss.par(rs.CIN_MEAN, bounds=[3.0, 12.0]),    # and mean (years); CIN prevalence rises with the mean
    ):
    """The natural-history values to fit, with their bounds (see run_sim.set_natural_history)"""
    return rs.set_natural_history(sim, dur_undetected, k16, k18, k_other, tp16, tp18, tp_other, cin_shape, cin_mean)


def make_calib_sim(pars=None, nh_pars=None, **kwargs):
    """The sim to fit: beta with bounds, plus the natural_history module"""
    pars = sc.mergedicts(dict(beta=ss.par(0.25, bounds=[0.10, 0.40])), pars)
    nh = natural_history
    if nh_pars:  # Fixed values, e.g. a calibration's best
        nh = rs.natural_history(**nh_pars)
    return rs.make_sim(pars=pars, data=DATAFILES, calib=True, interventions=[nh], **kwargs)


def run_calib(n_trials=None, n_workers=None, n_runs=None, filestem=''):
    sim = make_calib_sim(debug=debug)
    method = ss.fitting.method('optuna', n_trials=n_trials, workers=n_workers, n_runs=n_runs)
    loss = functools.partial(hpv.calibration.gof, weights=TARGET_WEIGHTS)
    fit = sim.fit(loss=loss, method=method, verbose=True)
    trials = fit.trials.sort_values('objective')
    trials.to_csv(f'results/tanzania_calib_trials{filestem}.csv', index=False)
    sc.savejson(f'results/tanzania_pars{filestem}.json', dict(fit.pars))
    trials.head(50).to_csv(f'results/tanzania_pars_top{filestem}.csv', index=False)  # For rs.make_sims(n_pars=...)
    print('Best pars:', dict(fit.pars))
    return fit


def split_pars(row):
    """Split a trial's values into the sim's pars and the natural_history pars"""
    nh_keys = [k for k in inspect.signature(natural_history).parameters if k != 'sim']
    nh = {k: float(row[k]) for k in nh_keys if k in row}
    pars = {k: float(row[k]) for k in ['beta'] if k in row}
    return pars, nh


def run_top(filestem='', n_top=N_TOP):
    """Re-run the top trials with the age_causal_infection analyzer"""
    trials = pd.read_csv(f'results/tanzania_calib_trials{filestem}.csv').head(n_top)
    def run_one(i):
        pars, nh = split_pars(trials.iloc[i])
        sim = make_calib_sim(pars=pars, nh_pars=nh, seed=i,
                             analyzers=[hpv.age_causal_infection(start=DATA_YEAR-5)])
        sim.run()
        return sim
    return sc.parallelize(run_one, iterarg=range(len(trials)))


def weighted_percentiles(x, w, q):
    """Percentiles (0-100) of x with weights w"""
    order = np.argsort(x)
    x, w = np.asarray(x)[order], np.asarray(w)[order]
    cw = np.cumsum(w) - 0.5*w
    return np.interp(np.asarray(q)/100*w.sum(), cw, x)


def plot_calib(sims, filestem=''):
    data = pd.read_csv(DATAFILES[0])
    data = data[data.year == DATA_YEAR]
    types = pd.read_csv(DATAFILES[2], encoding='utf-8-sig')

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    # Cancers by age
    ax = axes[0]
    rows = []
    for sim in sims:
        cols = hpv.calibration._extract_columns(sim, sim.calib_data)
        rows.append(cols)
    model = pd.concat(rows)
    age_cols = [c for c in model.columns if c.startswith('all_hpv.cancers.')]
    labels = [c.split('.')[-1] for c in age_cols]
    x = np.arange(len(age_cols))
    vals = model.loc[float(DATA_YEAR), age_cols].values if float(DATA_YEAR) in model.index else model[age_cols].values
    vals = np.atleast_2d(vals)
    ax.fill_between(x, np.percentile(vals, 10, axis=0), np.percentile(vals, 90, axis=0), alpha=0.3, label='Model, top trials (10-90%)')
    ax.plot(x, np.median(vals, axis=0), 'o-', label='Model, median')
    ax.plot(x, data.value.values[:len(x)], 'kd', label=f'GLOBOCAN {DATA_YEAR}')
    ax.set_xticks(x, labels, rotation=45)
    ax.set_title(f'Cervical cancers by age, {DATA_YEAR}')
    ax.legend()

    # Genotype distribution of cancers
    ax = axes[1]
    g_cols = [c for c in model.columns if c.startswith('by_genotype.cancerous_genotype_dist.')]
    gvals = np.atleast_2d(model[g_cols].dropna().values)
    gl = [c.split('.')[-1] for c in g_cols]
    ax.boxplot(gvals, tick_labels=gl)
    dmap = dict(zip(types.genotype.astype(str), types.value))
    ax.plot(np.arange(1, len(gl)+1), [dmap.get(g.replace('hpv', ''), np.nan) for g in gl], 'kd')
    ax.set_title('Genotype distribution of cancers')

    # Age at causal infection, CIN, cancer onset, and cancer detection,
    # weighted by each cancer's multiscale weight
    ax = axes[2]
    keys = ['age_causal', 'age_cin', 'age_onset', 'age_cancer']
    ages = {k: np.concatenate([getattr(s.analyzers.age_causal_infection, k) for s in sims]) for k in keys}
    w = np.concatenate([s.analyzers.age_causal_infection.weights for s in sims])
    stats = []
    for k, label in zip(keys, ['Causal\ninfection', 'CIN', 'Cancer\nonset', 'Cancer\ndetection']):
        q = weighted_percentiles(ages[k], w, [5, 25, 50, 75, 95])
        stats.append(dict(label=label, whislo=q[0], q1=q[1], med=q[2], q3=q[3], whishi=q[4]))
    ax.bxp(stats, showfliers=False)
    ax.set_ylim(0, 100)
    ax.set_title(f'Age at key events, cancers detected {DATA_YEAR-5}-{DATA_YEAR}\n(box: 25-75%, whiskers: 5-95%)')

    # Validation: HPV and CIN prevalence by age in women at the end of the run, weighted by multiscale weight
    ax = axes[3]
    edges = np.arange(15, 75, 5)
    prev = {k: [] for k in ['hpv', 'cin']}
    for sim in sims:
        ppl = sim.people; w = np.array(ppl.scale); f = np.array(ppl.female & ppl.alive); age = np.array(ppl.age)
        inf = np.zeros(len(age), bool); cin = np.zeros(len(age), bool)
        for d in sim.diseases.values():
            if isinstance(d, hpv.HPV):
                inf |= np.array(d.infected); cin |= np.array(d.cin)
        for k, state in [('hpv', inf), ('cin', cin)]:
            prev[k].append([(w*state)[f & (age >= a) & (age < a+5)].sum()/w[f & (age >= a) & (age < a+5)].sum() for a in edges])
    for k, label in [('hpv', 'HPV (any genotype)'), ('cin', 'CIN2+')]:
        v = np.array(prev[k])
        ax.fill_between(edges + 2.5, np.percentile(v, 10, axis=0), np.percentile(v, 90, axis=0), alpha=0.3)
        ax.plot(edges + 2.5, np.median(v, axis=0), 'o-', label=f'Model {label}')
    if os.path.exists(PREVFILE):
        v = pd.read_csv(PREVFILE)
        styles = dict(hpv_prevalence=('k', '-', 'HR-HPV, all ages (PROTECT; Mchome)'),
                      hsil_prevalence=('C3', 'd', 'HSIL, HIV- (PROTECT)'),
                      via_positivity=('C1', 's', 'VIA+ (ORCI screening)'))
        for name, (c, m, label) in styles.items():
            d = v[v.name == name]
            if m == '-':
                for i, (_, r) in enumerate(d.iterrows()):
                    ax.hlines(r.value, r.age, r.age_end, colors=c, lw=2, label=label if i == 0 else None)
            else:
                ax.plot((d.age + d.age_end)/2, d.value, m, color=c, label=label)
    ax.set_xlabel('Age'); ax.set_ylabel('Prevalence'); ax.legend()
    ax.set_title('Validation: prevalence in women, end of run')

    fig.tight_layout()
    fig.savefig(f'figures/tanzania_calib{filestem}.png', dpi=120)

    summary = {k: np.round(weighted_percentiles(v, w, [25, 50, 75]), 1).tolist() for k, v in ages.items()}
    print('Age quartiles [25, 50, 75]:', summary)
    sc.savejson(f'results/tanzania_age_causal{filestem}.json', summary)
    return fig


if __name__ == '__main__':
    T = sc.timer()
    if 'run_calibration' in to_run:
        run_calib(n_trials=n_trials, n_workers=n_workers, n_runs=n_runs)
    if 'plot_calibration' in to_run:
        plot_calib(run_top())
    T.toc('Done')
