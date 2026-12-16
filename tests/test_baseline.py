"""Smoke + validation tests for the Tanzania baseline."""
import os
import numpy as np
import pytest
import run_sim as rs
import analyzers as an

TARGET_ASR = 24.82  # data/tanzania_asr_cancer_incidence_2024.csv (GLOBOCAN 2024)
HAS_PARS = os.path.exists(rs.CALIB_PARS)


def test_make_sim_debug_runs():
    """Fast smoke test (debug=1, calib mode -> stop=2020)."""
    sim = rs.make_sim(calib=True, debug=1)
    sim.run()
    assert sim.t.now('year') >= 2020


@pytest.mark.skipif(not HAS_PARS, reason='no calibrated pars')
def test_baseline_asr_in_range():
    """The best fit's ASR is near the GLOBOCAN 2024 target."""
    sim = rs.make_sim(use_calib=True, calib=True)
    sim.run()
    yrs = np.floor(sim.timevec.years)
    asr = float(np.mean(sim.results.all_hpv.asr_cancer_incidence[yrs == 2024]))
    assert 0.7 * TARGET_ASR <= asr <= 1.3 * TARGET_ASR, f'ASR={asr:.1f} vs target {TARGET_ASR}'


def test_cohort_cancers_analyzer_runs():
    """The cohort_cancers analyzer attaches and records results."""
    sim = rs.make_sim(analyzers=[an.cohort_cancers(start=2025, cohort_age=[9, 16])], debug=1, stop=2035)
    sim.run()
    ca = next(a for a in sim.analyzers.values() if isinstance(a, an.cohort_cancers))
    assert ca.results_arr is not None and ca.results_arr.shape[0] > 0
