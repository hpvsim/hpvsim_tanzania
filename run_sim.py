"""
Define the HPVsim simulation for Tanzania (hpvsim v3.2).

Tanzania-specific parameters are inlined here (single-country repo convention).
Partnership probabilities fit to 2015-16 Tanzania DHS; debut distribution
from the DHS-fitted lognormal in data/sb_pars_women_lognormal.csv.
"""
import os
os.environ.update(
    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1',
)

import numpy as np
import sciris as sc
import starsim as ss
import hpvsim as hpv

import utils as ut


LOCATION = 'tanzania'


# Marital ('m') and casual ('c') partnership probabilities by age, fitted to
# 2015-16 Tanzania DHS. Rows: [age bins], [female], [male].
def _tanzania_layer_probs():
    return dict(
        marital=np.array([
            [0, 5, 10,   15,   20,   25,   30,   35,  40,   45,  50,  55,  60,  65,   70,   75],
            [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10, 0.1, 0.10, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
            [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10, 0.1, 0.25, 0.2, 0.1, 0.9, 0.1, 0.05, 0.01]]),
        casual=np.array([
            [0, 5, 10,   15,   20,   25,   30,   35,  40,   45,  50,  55,  60,  65,   70,   75],
            [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10, 0.2, 0.90, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
            [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10, 0.2, 0.95, 0.3, 0.3, 0.1, 0.1, 0.05, 0.01]]),
    )


# Initial (pre-epidemic) genotype split; HPVsim default assumption, ported from hpvsim_1dose.
_INIT_GENOTYPE_DIST = dict(hpv16=0.4, hpv18=0.25, hi5=0.25, ohr=0.1)


def network_pars(debut_bias=None):
    """Tanzania-specific network pars to layer over ``hpv.NetworkPars`` defaults.

    Debut draws its mean/std from utils.make_sb_data (DHS lognormal fit);
    debut_bias shifts those means by [female, male] years for sensitivity work.
    """
    sb = ut.make_sb_data(debut_bias=debut_bias)
    lp = _tanzania_layer_probs()
    pars = dict(
        debut_f=ss.lognorm_ex(mean=sb['f']['par1'], std=sb['f']['par2']),
        debut_m=ss.lognorm_ex(mean=sb['m']['par1'], std=sb['m']['par2']),
        m_partners_marital=0.01,
        m_partners_casual=0.2,
        f_partners_marital=0.01,
        f_partners_casual=0.2,
        layer_probs_marital=lp['marital'],
        layer_probs_casual=lp['casual'],
    )
    return pars


def make_sim(pars=None, debug=0, n_agents=None, dt=None, start=None, stop=2100,
             genotypes=None, ms_agent_ratio=100, debut_bias=None,
             interventions=None, analyzers=None, seed=1, calib=False):
    """Build the Tanzania sim."""
    if n_agents is None:
        n_agents = [10_000, 1_000][debug]
    if dt is None:
        dt = [0.25, 1.0][debug]
    if start is None:
        start = [1960, 1980][debug]
    if genotypes is None:
        genotypes = [16, 18, 'hi5', 'ohr']
    if calib:
        stop = 2020
    pars = sc.mergedicts(network_pars(debut_bias=debut_bias), pars)

    sim = hpv.Sim(
        location=LOCATION,
        n_agents=n_agents,
        dt=dt,
        start=start,
        stop=stop,
        genotypes=genotypes,
        init_hpv_dist=_INIT_GENOTYPE_DIST,
        ms_agent_ratio=ms_agent_ratio,
        interventions=interventions,
        analyzers=analyzers,
        rand_seed=seed,
        pars=pars,
    )
    return sim


def run_sim(pars=None, seed=1, do_save=False, do_shrink=True, **kwargs):
    sim = make_sim(pars=pars, seed=seed, **kwargs)
    sim.label = f'tanzania--{seed}'
    sim.run()
    if do_shrink:
        sim.shrink()
    if do_save:
        sim.save('results/tanzania.sim')
    return sim


if __name__ == '__main__':
    T = sc.timer()
    sim = run_sim(stop=2020)
    sim.plot()
    T.toc('Done')
