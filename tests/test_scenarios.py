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
        names = [iv.name for iv in intvs]
        assert 'routine_vx' in names and 'screening' in names and 'triage' in names


@pytest.mark.skipif(not HAS_PARS, reason='no calibrated pars')
def test_scenarios_build_and_run():
    for make in (rsc.baseline_interventions, rsc.who_interventions):
        msim = rs.make_sims(n_pars=2, interventions=make, stop=2100, debug=1)
        msim.run()
        for sim in msim.sims:
            assert sim.results.screening.delivered.values.sum() > 0
            assert sim.results.routine_vx.delivered.values.sum() > 0
