"""Smoke test: both scenario arms build and run a few years in debug mode."""
import sciris as sc
import run_sim as rs
import run_scenarios as rsc


def test_scenarios_build_and_run():
    cp = sc.loadobj('results/tanzania_pars.obj')
    cp.pop('hiv_pars', None)
    arms = [rsc.make_st('via', 0.15, 0.5), rsc.make_st('hpv', 0.50, 0.7)]
    for intvs in arms:
        sim = rs.make_sim(calib_pars=cp, interventions=intvs, end=2030, debug=1)
        sim.run()
        assert 'asr_cancer_incidence' in sim.results
