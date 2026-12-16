"""Smoke test: both scenario arms build and run in debug mode."""
import os
import pytest
import run_sim as rs
import run_scenarios as rsc


HAS_PARS = os.path.exists(rs.CALIB_TOP)


def test_scenario_builders():
    """Intervention lists construct without a sim or calib pars."""
    for make in (rsc.baseline_interventions, rsc.who_interventions):
        intvs = make()
        labels = [iv.label for iv in intvs]
        assert 'routine_vx' in labels and 'screening' in labels and 'triage' in labels


@pytest.mark.skipif(not HAS_PARS, reason='no calibrated pars')
def test_scenarios_build_and_run():
    for make in (rsc.baseline_interventions, rsc.who_interventions):
        msim = rs.make_sims(n_pars=2, interventions=make, stop=2100, debug=1)
        msim.run()
        assert all('asr_cancer_incidence' in sim.results['all_hpv'] for sim in msim.sims)
