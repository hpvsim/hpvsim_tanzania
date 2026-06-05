"""
Illustrative screen-&-treat scenarios for Tanzania (hpvsim v2.3.0).

A generic example comparing a low-coverage VIA-based programme against a
higher-coverage HPV-test-based programme. These coverages are illustrative,
NOT a specific national plan — adjust to the question at hand.
"""
import numpy as np
import sciris as sc
import hpvsim as hpv
import run_sim as rs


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


def run_scenarios(end=2060, seed=1, do_save=True):
    calib_pars = sc.loadobj('results/tanzania_pars.obj')
    calib_pars.pop('hiv_pars', None)
    scenarios = {
        'VIA (low coverage)':        make_st(product='via', screen_coverage=0.15, treat_coverage=0.5),
        'HPV test (high coverage)':  make_st(product='hpv', screen_coverage=0.50, treat_coverage=0.7),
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


if __name__ == '__main__':
    T = sc.timer()
    msim = run_scenarios(end=2060)
    T.toc('Done')
