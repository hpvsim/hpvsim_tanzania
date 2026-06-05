"""Smoke + validation tests for the Tanzania baseline."""
import sciris as sc
import run_sim as rs

TARGET_ASR_2020 = 62.5  # data/tanzania_asr_cancer_incidence.csv (Globocan)


def test_pars_load():
    pars = sc.loadobj('results/tanzania_pars.obj')
    assert isinstance(pars, dict) and 'beta' in pars


def test_make_sim_debug_runs():
    """Fast smoke test (debug=1, calib mode skips the 2024+ projection analyzer)."""
    sim = rs.make_sim(calib=True, debug=1)
    sim.run()
    assert sim.results['year'][-1] >= 2020


def test_baseline_asr_in_range():
    """Full-resolution baseline ASR near the 2020 Globocan target (62.5/100k)."""
    pars = sc.loadobj('results/tanzania_pars.obj')
    pars.pop('hiv_pars', None)
    sim = rs.make_sim(calib=True, calib_pars=pars, debug=0)  # calib mode -> end=2020, no projection analyzer
    sim.run()
    asr = float(sim.results['asr_cancer_incidence'][-1])
    assert 0.7 * TARGET_ASR_2020 <= asr <= 1.3 * TARGET_ASR_2020, \
        f'ASR={asr:.1f} vs target {TARGET_ASR_2020}'
