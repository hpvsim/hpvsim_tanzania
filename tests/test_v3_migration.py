"""Smoke test: the v3.2 port runs end-to-end without a calibration artifact.

Runs on CI with no v3 pars file; the baseline/scenarios tests cover the
richer paths once ``results/tanzania_pars.obj`` is regenerated under v3.
"""
import hpvsim as hpv
import run_sim as rs
import run_scenarios as rsc
import analyzers as an


def test_hpvsim_version():
    assert hpv.__version__.startswith('3.2'), f'need v3.2, got {hpv.__version__}'


def test_baseline_sim_runs_debug():
    sim = rs.make_sim(debug=1, stop=1990)
    sim.run()
    assert 'all_hpv' in sim.results
    assert 'asr_cancer_incidence' in sim.results['all_hpv']


def test_scenario_sim_runs_debug():
    """A WHO-arm sim with no calibration overrides should still build + run.

    Scenario interventions span 2020-2100, so the sim must reach 2100.
    """
    sim = rs.make_sim(interventions=rsc.who_interventions(), debug=1, stop=2100)
    sim.run()
    assert sim.timevec[-1] >= 2100


def test_cohort_cancers_analyzer_runs():
    """Custom cohort_cancers analyzer attaches and produces an output array."""
    ca = an.cohort_cancers(start=2025, cohort_age=[9, 16])
    sim = rs.make_sim(analyzers=[ca], debug=1, stop=2035)
    sim.run()
    # starsim re-instantiates analyzers inside the sim; read it back.
    ca_sim = next(a for a in sim.analyzers.values() if isinstance(a, an.cohort_cancers))
    assert ca_sim.results_arr is not None and ca_sim.results_arr.shape[0] > 0
