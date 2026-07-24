"""
Illustrative screen-&-treat scenarios for Tanzania (hpvsim v2.3.0).

A generic example comparing a low-coverage VIA-based programme against a
higher-coverage HPV-test-based programme. These coverages are illustrative,
NOT a specific national plan — adjust to the question at hand.
"""
import numpy as np
import pylab as pl
import sciris as sc
import hpvsim as hpv
import run_sim as rs
import utils as ut


def make_st(product='via', screen_coverage=0.15, treat_coverage=0.7, start_year=2020):
    """Screen-&-treat cascade: screening -> triage -> ablation/excision/radiation."""
    age_range = [30, 50]
    span = (age_range[1] - age_range[0]) / 2
    annual_screen_prob = 1 - (1 - screen_coverage) ** (1 / span)

    screen_eligible = lambda sim: np.isnan(sim.people.date_screened) | \
        (sim.t > (sim.people.date_screened + 5 / sim['dt']))
    screening = hpv.routine_screening(
        prob=annual_screen_prob, eligibility=screen_eligible, start_year=start_year,
        product=product, age_range=age_range, label='screening')

    screen_positive = lambda sim: sim.get_intervention('screening').outcomes['positive']
    triage = hpv.routine_triage(
        start_year=start_year, prob=1.0, annual_prob=False, product='tx_assigner',
        eligibility=screen_positive, label='triage')

    ablation_eligible = lambda sim: sim.get_intervention('triage').outcomes['ablation']
    ablation = hpv.treat_num(prob=treat_coverage, product='ablation',
                             eligibility=ablation_eligible, label='ablation')

    excision_eligible = lambda sim: list(set(
        sim.get_intervention('triage').outcomes['excision'].tolist() +
        sim.get_intervention('ablation').outcomes['unsuccessful'].tolist()))
    excision = hpv.treat_num(prob=treat_coverage, product='excision',
                             eligibility=excision_eligible, label='excision')

    radiation_eligible = lambda sim: sim.get_intervention('triage').outcomes['radiation']
    radiation = hpv.treat_num(prob=treat_coverage / 4, product=hpv.radiation(),
                              eligibility=radiation_eligible, label='radiation')

    return [screening, triage, ablation, excision, radiation]


def make_routine_vx(product='nonavalent', start_year=2018):

    routine_age = (9, 10)
    eligibility = lambda sim: (sim.people.doses == 0)

    # Baseline vaccination scenarios
    vx_years = np.arange(start_year, 2100 + 1)
    scaleup = [0.49, 0.75, 0.80, 0.71, 0.81, 0.90]  # From WHO dashboard

    # Maintain 90%
    final_cov = 0.9
    vx_cov = np.concatenate([scaleup+[final_cov]*(len(vx_years)-len(scaleup))])

    routine_vx = hpv.routine_vx(
        prob=vx_cov,
        years=vx_years,
        product=product,
        age_range=routine_age,
        eligibility=eligibility,
        # interpolate=False,
        # annual_prob=False,
        label='Routine vx'
    )

    return [routine_vx]


def run_scenarios(end=2100, seed=1, do_save=True):
    calib_pars = sc.loadobj('results/tanzania_pars.obj')
    calib_pars.pop('hiv_pars', None)
    scenarios = {
        'No vax': None,
        '90% vaccination': make_routine_vx(),
        # 'VIA (low coverage)':        make_st(product='via', screen_coverage=0.15, treat_coverage=0.5),
        # 'HPV test (high coverage)':  make_st(product='hpv', screen_coverage=0.50, treat_coverage=0.7),
    }
    sims = []
    for name, intvs in scenarios.items():
        sim = rs.make_sim(calib_pars=calib_pars, interventions=intvs, end=end, seed=seed)
        sim.label = name
        sims.append(sim)
    msim = hpv.MultiSim(sims)
    msim.run()
    if do_save:
        sc.saveobj('results/tanzania_scenarios.msim', msim)
    return msim


def plot_scenarios(msim=None, start_year=2006, end_year=2100):
    """Plot ASR cervical cancer incidence by scenario."""
    if msim is None:
        msim = sc.loadobj('results/tanzania_scenarios.msim')

    ut.set_font()
    fig, ax = pl.subplots(figsize=(8, 6))
    for sim in msim.sims:
        res = sim.results['asr_cancer_incidence']
        years = sim.results['year']
        inds = (years >= start_year) & (years <= end_year)
        ax.plot(years[inds], res[inds], label=sim.label)

    ax.set_xlabel('Year')
    ax.set_ylabel('ASR cervical cancer incidence (per 100,000)')
    ax.set_title('Tanzania: cervical cancer incidence by vaccination scenario')
    ax.legend()
    fig.tight_layout()
    fig.savefig('figures/tanzania_scenarios.png', dpi=150)
    return fig


def plot_genotype_shares(msim=None, scenario='90% vaccination', start_year=2006, end_year=2100):
    """Stacked area plot of cancer genotype share over time, for one scenario."""
    if msim is None:
        msim = sc.loadobj('results/tanzania_scenarios.msim')
    sim = [s for s in msim.sims if s.label == scenario][0]

    genmap = sim.pars['genotype_map']
    dist = np.asarray(sim.results['cancerous_genotype_dist'])
    years = np.asarray(sim.results['year'])
    inds = (years >= start_year) & (years <= end_year)

    ut.set_font()
    fig, ax = pl.subplots(figsize=(8, 6))
    ax.stackplot(years[inds], dist[:, inds], labels=[genmap[gi] for gi in sorted(genmap)])
    ax.set_xlabel('Year')
    ax.set_ylabel('Share of cancers')
    ax.set_title(f'Tanzania: cancer genotype share over time ({scenario})')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig('figures/tanzania_genotype_shares.png', dpi=150)
    return fig


if __name__ == '__main__':
    T = sc.timer()
    msim = run_scenarios(end=2100)
    plot_scenarios(msim)
    plot_genotype_shares(msim)
    T.toc('Done')
