"""
Tune the sexual network (LAYER_PROBS and DUR_CASUAL in run_sim.py) to the 2022
Tanzania DHS (data/tanzania_dhs2022_behaviour.csv).

Targets, by sex and 5-year age band 15-49:
    - married: currently married or living in union -> marital layer_probs
    - nonmarital_12m: sex with a non-marital, non-cohabiting partner in the
      last 12 months -> casual layer_probs
    - lifetime_partners: mean lifetime partners, among those who have had sex
      -> casual partnership duration (turnover), a single number

Men report about three times as many partners as women (11.7 vs 3.4 lifetime
partners at 45-49), which cannot both be true in a closed heterosexual
population. With RECONCILE, the casual targets are the average of men's and
women's reports in each age band, for both sexes; marriage is fitted to each
sex's own reports. Fitted to women's reports alone, HPV does not persist at
anything like Tanzania's cervical cancer incidence.

For each casual duration in DUR_GRID, the layer_probs are fitted by iterative
rescaling (each band's annual probability times (data/model)**DAMPING). Bands
50+ have no data and keep their shape relative to 45-49. Prints the fit for each
duration, with the HPV prevalence and cancer ASR it gives at the default beta.
"""
import numpy as np
import pandas as pd
import sciris as sc
import matplotlib.pyplot as plt

import run_sim as rs
import analyzers as an

RECONCILE = True
DUR_GRID = [1.0]  # 1.0 fitted best of [0.5, 1.0, 1.5, 2.5] (2026-12-15)
N_SEEDS = 8
N_ITER = 6
DAMPING = 0.8
LAYER_FOR = dict(married='marital', nonmarital_12m='casual')
NAMES = ['married', 'nonmarital_12m', 'lifetime_partners']


def load_targets(reconcile=RECONCILE):
    d = pd.read_csv('data/tanzania_dhs2022_behaviour.csv')
    d = d[d.name.isin(NAMES)][['name', 'sex', 'age', 'value']]
    if reconcile:
        casual = d.name.isin(['nonmarital_12m', 'lifetime_partners'])
        avg = d[casual].groupby(['name', 'age']).value.transform('mean')
        d.loc[casual, 'value'] = avg
    return d


def run_one(seed, layer_probs, dur_casual):
    sim = rs.make_sim(layer_probs=layer_probs, dur_casual=dur_casual, stop=2023, seed=seed,
                      analyzers=[an.dhs_behaviour()])
    sim.run()
    df = sim.analyzers.dhs_behaviour.df
    yrs = np.floor(sim.timevec.years)
    r = sim.results.all_hpv
    epi = dict(prevalence=float(np.mean(r.prevalence[yrs == 2019])),
               asr=float(np.mean(r.asr_cancer_incidence[yrs == 2019])))
    return df, epi


def model_behaviour(layer_probs, dur_casual):
    out = sc.parallelize(run_one, iterarg=range(N_SEEDS), kwargs=dict(layer_probs=layer_probs, dur_casual=dur_casual))
    df = pd.concat([o[0] for o in out]).groupby(['name', 'sex', 'age'], as_index=False).value.mean()
    epi = pd.DataFrame([o[1] for o in out]).mean().to_dict()
    return df, epi


def compare(targets, model):
    return targets.merge(model, on=['name', 'sex', 'age'], suffixes=('_data', '_model'))


def update(layer_probs, cmp):
    lp = sc.dcp(layer_probs)
    i45 = rs.AGE_BINS.index(45)
    for name, layer in LAYER_FOR.items():
        for sx, sex in [('f', 'female'), ('m', 'male')]:
            probs = np.array(lp[layer][sx], dtype=float)
            old45 = probs[i45]
            for _, r in cmp[(cmp.name == name) & (cmp.sex == sex)].iterrows():
                i = rs.AGE_BINS.index(r.age)
                ratio = np.clip(r.value_data / max(r.value_model, 1e-3), 0.25, 4)
                probs[i] = np.clip(probs[i] * ratio**DAMPING, 0.001, 0.99)
            probs[i45+1:] *= probs[i45] / old45  # Keep the shape above 50
            lp[layer][sx] = np.round(probs, 4).tolist()
    return lp


def fit_layer_probs(targets, dur_casual, lp=None):
    lp = sc.dcp(sc.ifelse(lp, rs.LAYER_PROBS))
    for it in range(N_ITER):
        model, epi = model_behaviour(lp, dur_casual)
        cmp = compare(targets, model)
        fitted = cmp[cmp.name.isin(LAYER_FOR)]
        err = np.abs(fitted.value_data - fitted.value_model).mean()
        print(f'  dur={dur_casual}, iteration {it}: mean abs error {err:.3f}')
        if it < N_ITER - 1:
            lp = update(lp, cmp)
    return lp, cmp, epi


def plot(cmp, fname='figures/tanzania_network_vs_dhs2022.png'):
    raw = pd.read_csv('data/tanzania_dhs2022_behaviour.csv')
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex=True)
    for i, name in enumerate(NAMES):
        for j, sex in enumerate(['female', 'male']):
            ax = axes[i, j]
            c = cmp[(cmp.name == name) & (cmp.sex == sex)]
            r = raw[(raw.name == name) & (raw.sex == sex)]
            ax.plot(c.age + 2.5, c.value_model, 'o-', label='Model')
            ax.plot(r.age + 2.5, r.value, 'kd', label='DHS 2022, own reports')
            if RECONCILE and name != 'married':
                ax.plot(c.age + 2.5, c.value_data, 'x', c='gray', label='Target (men/women average)')
            ax.set_title(f'{name}, {sex}')
            ax.set_ylim(bottom=0)
            ax.set_xlabel('Age')
    axes[1, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    return fig


if __name__ == '__main__':
    T = sc.timer()
    targets = load_targets()
    results = {}
    lp = None
    for dur in DUR_GRID:
        lp, cmp, epi = fit_layer_probs(targets, dur, lp)
        lt = cmp[cmp.name == 'lifetime_partners']
        lt_err = np.abs(lt.value_data - lt.value_model).mean()
        results[dur] = dict(lp=lp, cmp=cmp, epi=epi, lt_err=lt_err)
        print(f'dur={dur}: lifetime-partners error {lt_err:.2f}, HPV prevalence {epi["prevalence"]:.3f}, ASR {epi["asr"]:.1f}')
    best = min(results, key=lambda d: results[d]['lt_err'])
    res = results[best]
    print(f'Best casual duration: {best}')
    print(res['cmp'].pivot_table(index='age', columns=['name', 'sex'], values=['value_data', 'value_model']).round(2).to_string())
    print('LAYER_PROBS =', sc.pp(res['lp'], output=True))
    sc.savejson('results/network_fit.json', dict(dur_casual=best, layer_probs=res['lp'],
                                                    summary={d: dict(lt_err=r['lt_err'], **r['epi']) for d, r in results.items()}))
    plot(res['cmp'])
    T.toc()
