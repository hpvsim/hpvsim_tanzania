"""
Define the HPVsim simulation for Tanzania (HPVsim 4 / Starsim 4).

Tanzania-specific parameters are inlined here (single-country repo convention).
Sexual debut, partnership participation and casual partnership duration are
fitted to the 2022 Tanzania DHS (data/tanzania_dhs2022_behaviour.csv); see
fit_network.py.
"""
import os
os.environ.update(
    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1',
)

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import hpvsim as hpv


LOCATION = 'tanzania'
GENOTYPES = [16, 18, 'hi5', 'ohr']
AGE_BINS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]

# Initial (pre-epidemic) genotype split; HPVsim default assumption.
INIT_GENOTYPE_DIST = dict(hpv16=0.4, hpv18=0.25, hi5=0.25, ohr=0.1)

# Annual probability of seeking a partner in each layer, by age band (rows:
# female, male), fitted by fit_network.py to the 2022 Tanzania DHS: marriage to
# each sex's own reports, casual partnerships to the average of men's and
# women's reports (men report about three times as many partners as women,
# which cannot both hold; fitted to women's reports alone, HPV does not persist).
LAYER_PROBS = dict(
    marital=dict(
        f=[0, 0, 0.01, 0.99, 0.99, 0.521, 0.3867, 0.1692, 0.2905, 0.3276, 0.3276, 0.2456, 0.1639, 0.0819, 0.033, 0.0163],
        m=[0, 0, 0, 0.0191, 0.1775, 0.2077, 0.1655, 0.1853, 0.1797, 0.2399, 0.1199, 0.09, 0.0598, 0.03, 0.0119, 0.0061],
    ),
    casual=dict(
        f=[0, 0, 0.05, 0.5283, 0.7204, 0.7428, 0.5454, 0.6719, 0.6216, 0.7263, 0.363, 0.1816, 0.0727, 0.0362, 0.0362, 0.0362],
        m=[0, 0, 0, 0.7344, 0.4951, 0.3539, 0.354, 0.3767, 0.3412, 0.3956, 0.2375, 0.1582, 0.0792, 0.0395, 0.0158, 0.0158],
    ),
)


def layer_probs_array(lp):
    """Convert a {f: [...], m: [...]} dict to HPVsim's (3, N) layer_probs array."""
    return np.array([AGE_BINS, lp['f'], lp['m']], dtype=float)


# Mean duration of casual partnerships (years; lognormal, std = 2*mean as in the
# HPVsim default), which sets partner turnover; fitted to lifetime partners.
DUR_CASUAL = 1.0


def network_pars(layer_probs=None, dur_casual=None):
    """Tanzania network pars, layered over the ``hpv.NetworkPars`` defaults."""
    lp = sc.mergedicts(LAYER_PROBS, layer_probs)
    dur = sc.ifelse(dur_casual, DUR_CASUAL)
    return dict(
        dur_pship_casual=ss.lognormal(mean=dur, std=2*dur),
        debut_f=ss.lognormal(mean=17.37, std=2.44),  # DHS 2022, women 25-49
        debut_m=ss.lognormal(mean=19.04, std=3.26),  # DHS 2022, men 25-49
        layer_probs_marital=layer_probs_array(lp['marital']),
        layer_probs_casual=layer_probs_array(lp['casual']),
    )


CALIB_PARS = 'results/tanzania_pars.json'      # Best fit, written by run_calibration.py
CALIB_TOP = 'results/tanzania_pars_top.csv'     # Best trials, lowest objective first, likewise


# CIN duration: a gamma with shape < 1, i.e. a regression hazard that falls the longer a lesion lasts,
# so most CIN regresses within a couple of years and a minority persists for decades (a lognormal has
# too little weight at 15-30 years). Shape and mean are calibrated; these are the defaults.
CIN_SHAPE = 0.3
CIN_MEAN = 8.0

# Time from cancer onset to cancer death (lognormal, from onset, whether or not the cancer is detected):
# untreated onset-to-death of roughly 4-6 years (preclinical sojourn ~3 y, Burger 2020 CISNET;
# survival after diagnosis ~1-2 y in SSA, e.g. Wabinga 2003).
DUR_CANCER = dict(mean=5.0, std=2.5)


def genotype_pars(genotypes):
    """Per-genotype natural-history pars set at construction (distribution types can't change after init)"""
    names = {16: 'hpv16', 18: 'hpv18'}
    return {names.get(g, g): dict(
                dur_cin=ss.gamma(shape=CIN_SHAPE, scale=ss.years(CIN_MEAN/CIN_SHAPE)),
                dur_cancer=ss.lognormal(mean=ss.years(DUR_CANCER['mean']), std=ss.years(DUR_CANCER['std'])),
            ) for g in genotypes}


def set_natural_history(sim, dur_undetected, k16, k18, k_other, tp16, tp18, tp_other, cin_shape=CIN_SHAPE, cin_mean=CIN_MEAN):
    """Set each genotype's time to detection, CIN and cancer progression, once, at the first step.

    Args:
        dur_undetected (float): mean years from cancer onset to detection (lognormal, std = mean)
        k16, k18, k_other (float): ``cin_fn.k`` for HPV16, HPV18, and hi5/ohr
        tp16, tp18, tp_other (float): ``cancer_fn.transform_prob``, likewise
        cin_shape, cin_mean (float): shape and mean (years) of the gamma CIN duration, for all genotypes
    """
    if sim.ti != 0:
        return
    k = dict(hpv16=k16, hpv18=k18)
    tp = dict(hpv16=tp16, hpv18=tp18)
    for name in ['hpv16', 'hpv18', 'hi5', 'ohr']:
        if name not in sim.diseases:
            continue
        p = sim.diseases[name].pars
        p.dur_undetected.set(mean=ss.years(dur_undetected), std=ss.years(dur_undetected))
        p.cin_fn['k'] = k.get(name, k_other)
        p.dur_cin.set(shape=cin_shape, scale=ss.years(cin_mean/cin_shape))
        p.cancer_fn['transform_prob'] = tp.get(name, tp_other)
    return


def load_calib_pars(i=None):
    """The calibrated values, split into HPVsim pars and set_natural_history() arguments.

    Args:
        i (int): None for the best fit (CALIB_PARS), or the i-th best trial (CALIB_TOP, 0 = lowest objective)
    """
    if i is None:
        best = sc.loadjson(CALIB_PARS)
    else:
        best = pd.read_csv(CALIB_TOP).drop(columns='objective').iloc[i].to_dict()
    pars = dict(beta=best.pop('beta'))
    return pars, best


def natural_history(**nh_pars):
    """set_natural_history() with fixed values, as a function to give as an intervention"""
    def natural_history(sim):
        return set_natural_history(sim, **nh_pars)
    return natural_history


def make_sim(pars=None, use_calib=False, layer_probs=None, dur_casual=None, debug=0, n_agents=None,
             dt=None, start=None, stop=2100, genotypes=None, ms_agent_ratio=100, data=None,
             interventions=None, analyzers=None, seed=1, calib=False, verbose=0):
    """Build the Tanzania sim.

    Args:
        pars (dict): scoped HPVsim parameter overrides
        use_calib (bool/int): True for the best fit (CALIB_PARS), or an int i for the i-th best trial
            (CALIB_TOP, 0 = lowest objective); ``pars`` overrides them
        layer_probs (dict): overrides for LAYER_PROBS
        dur_casual (float): override for DUR_CASUAL
        data: calibration targets (``hpv.Sim(data=...)``)
        calib (bool): stop in 2025 (after the last year of the cancer targets)
    """
    if n_agents is None:
        n_agents = [20_000, 2_000][debug]
    if dt is None:
        dt = [0.25, 1.0][debug]
    if start is None:
        start = [1960, 1980][debug]
    if genotypes is None:
        genotypes = GENOTYPES
    if calib:
        stop = 2025  # Covers the GLOBOCAN 2024 targets
    interventions = sc.tolist(interventions)
    pars = sc.mergedicts(genotype_pars(genotypes), pars)
    if use_calib is not False:
        calib_pars, nh_pars = load_calib_pars(None if use_calib is True else use_calib)
        pars = sc.mergedicts(calib_pars, pars)
        interventions = [natural_history(**nh_pars)] + interventions

    sim = hpv.Sim(
        location=LOCATION,
        n_agents=n_agents,
        dt=dt,
        start=start,
        stop=stop,
        genotypes=genotypes,
        init_hpv_dist=INIT_GENOTYPE_DIST if genotypes == GENOTYPES else None,
        ms_agent_ratio=ms_agent_ratio,
        nw_pars=network_pars(layer_probs, dur_casual),
        pars=pars,
        data=data,
        interventions=interventions,
        analyzers=analyzers,
        rand_seed=seed,
        verbose=verbose,
    )
    return sim


def make_sims(n_pars=5, n_seeds=1, **kwargs):
    """One sim per top-``n_pars`` parameter set and seed, as a MultiSim (``msim.run()``, ``msim.plot()``).

    The sims are labelled ``par{i}-seed{s}``; kwargs go to make_sim(), e.g. ``interventions``. Give
    interventions as a function returning a list, since each sim needs its own.
    """
    interventions = kwargs.pop('interventions', None)
    sims = []
    for i in range(n_pars):
        for s in range(n_seeds):
            ints = interventions() if callable(interventions) else interventions
            sim = make_sim(use_calib=i, seed=s, interventions=ints, **kwargs)
            sim.label = f'par{i}-seed{s}'
            sims.append(sim)
    return ss.MultiSim(sims=sims)


def run_sim(pars=None, seed=1, do_save=False, do_shrink=True, use_calib=True, **kwargs):
    sim = make_sim(pars=pars, seed=seed, use_calib=use_calib, **kwargs)
    sim.label = f'tanzania--{seed}'
    sim.run()
    if do_shrink:
        sim.shrink()
    if do_save:
        sim.save('results/tanzania.sim')
    return sim


if __name__ == '__main__':
    T = sc.timer()
    sim = run_sim(stop=2020, do_shrink=False)
    sim.plot()
    T.toc('Done')
