"""
Define the HPVsim simulation for Tanzania (hpvsim v2.3.0).

Tanzania-specific parameters are inlined here (single-country repo convention).
"""
import os
os.environ.update(
    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1',
)

import numpy as np
import sciris as sc
import hpvsim as hpv

import utils as ut
import analyzers as an

LOCATION = 'tanzania'


# %% v2.3 compatibility helpers (layer_probs / cross-layer probs are annual in v2.3+)
def _to_annual_prob(p, dt):
    p = np.clip(p, 0, 1 - 1e-10)
    return 1 - (1 - p) ** (1 / dt)


def _layer_probs_to_annual(layer_probs, dt):
    out = {}
    for lkey, lp in layer_probs.items():
        lp_new = np.asarray(lp).copy().astype(float)
        for row in [1, 2]:
            lp_new[row, :] = _to_annual_prob(lp_new[row, :], dt)
        out[lkey] = lp_new
    return out


def _convert_calib_pars_to_annual(calib_pars, dt):
    if calib_pars is None:
        return calib_pars
    out = dict(calib_pars)
    for key in ('m_cross_layer', 'f_cross_layer'):
        if key in out and out[key] is not None:
            out[key] = float(_to_annual_prob(out[key], dt))
    if 'layer_probs' in out and out['layer_probs'] is not None:
        out['layer_probs'] = _layer_probs_to_annual(out['layer_probs'], dt)
    return out


# %% Tanzania parameter blocks (folded in; previously pars_data.py in multi-country repos)
# Marital ('m') and casual ('c') partnership probabilities by age, fitted to 2015-16
# Tanzania DHS; ported from hpvsim_1dose. Rows: [age bins], [female], [male].
def _tanzania_layer_probs():
    return dict(
        m=np.array([
            [0, 5, 10,   15,   20,   25,   30,   35,  40,   45,  50,  55,  60,  65,   70,   75],
            [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10, 0.1, 0.10, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
            [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10, 0.1, 0.25, 0.2, 0.1, 0.9, 0.1, 0.05, 0.01]]),
        c=np.array([
            [0, 5, 10,   15,   20,   25,   30,   35,  40,   45,  50,  55,  60,  65,   70,   75],
            [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10, 0.2, 0.90, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
            [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10, 0.2, 0.95, 0.3, 0.3, 0.1, 0.1, 0.05, 0.01]]),
    )


_DEFAULT_MIXING = np.array([
    [0,  0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    [5,  0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    [10, 0, 0, 1, 0, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    [15, 0, 0, 1, 1, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    [20, 0, 0, .5, 1, 1, .01, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    [25, 0, 0, 0, .5, 1, 1, .01, 0,  0,  0,  0,  0,  0,  0,  0,  0],
    [30, 0, 0, 0, 0, .5, 1, 1, .01, 0,  0,  0,  0,  0,  0,  0,  0],
    [35, 0, 0, 0, 0, .1, .5, 1, 1, .01, 0,  0,  0,  0,  0,  0,  0],
    [40, 0, 0, 0, 0, 0, .1, .5, 1, 1, .01, 0,  0,  0,  0,  0,  0],
    [45, 0, 0, 0, 0, 0, 0, .1, .5, 1, 1, .01, 0,  0,  0,  0,  0],
    [50, 0, 0, 0, 0, 0, 0, 0, .1, .5, 1, 1, .01, 0,  0,  0,  0],
    [55, 0, 0, 0, 0, 0, 0, 0, 0, .1, .5, 1, 1, .01, 0,  0,  0],
    [60, 0, 0, 0, 0, 0, 0, 0, 0, 0, .1, .5, 1, 1, .01, 0,  0],
    [65, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .1, .5, 1, 1, .01, 0],
    [70, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .1, .5, 1, 1, .01],
    [75, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .1, .5, 1, 1],
])

_MIXING = dict(m=_DEFAULT_MIXING, c=_DEFAULT_MIXING)
_M_PARTNERS = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
_F_PARTNERS = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
# Initial (pre-epidemic) genotype split; HPVsim default assumption, ported from hpvsim_1dose.
_INIT_GENOTYPE_DIST = dict(hpv16=0.4, hpv18=0.25, hi5=0.25, ohr=0.1)


# %% Simulation factory
def make_sim(calib=False, calib_pars=None, debug=0, debut_bias=None,
             interventions=None, analyzers=None, seed=1, end=None, datafile=None):
    if end is None:
        end = 2100
    if calib:
        end = 2020

    dt = [0.25, 1.0][debug]
    layer_probs = _layer_probs_to_annual(_tanzania_layer_probs(), dt)

    pars = dict(
        n_agents=[10e3, 1e3][debug],
        dt=dt,
        start=[1960, 1980][debug],
        end=end,
        network='default',
        genotypes=[16, 18, 'hi5', 'ohr'],
        location=LOCATION,
        debut=ut.make_sb_data(debut_bias=debut_bias),
        mixing=_MIXING,
        layer_probs=layer_probs,
        f_partners=_F_PARTNERS,
        m_partners=_M_PARTNERS,
        init_hpv_dist=_INIT_GENOTYPE_DIST,
        # Initial HPV prevalence by age bracket (epidemic seed); ported from hpvsim_1dose.
        init_hpv_prev={
            'age_brackets': np.array([12, 17, 24, 34, 44, 64, 80, 150]),
            'm': np.array([0.0, 0.25, 0.6, 0.25, 0.05, 0.01, 0.0005, 0]),
            'f': np.array([0.0, 0.35, 0.7, 0.25, 0.05, 0.01, 0.0005, 0]),
        },
        ms_agent_ratio=100,
        verbose=0.0,
    )

    if calib_pars is not None:
        calib_pars = _convert_calib_pars_to_annual(calib_pars, dt)
        pars = sc.mergedicts(pars, calib_pars)

    if calib:
        analyzers = []
    else:
        analyzers = [an.cohort_cancers()] + sc.tolist(analyzers)

    return hpv.Sim(pars=pars, interventions=interventions, analyzers=analyzers,
                   datafile=datafile, rand_seed=seed)


def run_sim(calib_pars=None, interventions=None, analyzers=None, debug=0, seed=1,
            verbose=0.2, debut_bias=None, do_save=True, end=2100, do_shrink=True):
    if calib_pars is None:
        calib_pars = sc.loadobj('results/tanzania_pars.obj')
        calib_pars.pop('hiv_pars', None)
    sim = make_sim(debug=debug, debut_bias=debut_bias, end=end,
                   interventions=interventions, analyzers=analyzers, calib_pars=calib_pars)
    sim['rand_seed'] = seed
    sim.label = f'tanzania--{seed}'
    sim['verbose'] = verbose
    sim.run()
    if do_shrink:
        sim.shrink()
    if do_save:
        sim.save('results/tanzania.sim')
    return sim


if __name__ == '__main__':
    T = sc.timer()
    sim = run_sim(end=2020, debug=0, do_save=False)
    sim.plot()
    T.toc('Done')
