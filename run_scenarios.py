"""
Tanzania Baseline vs WHO 90-70-90 scale-up scenarios (HPVsim 4).

Mirrors the hpvsim_nigeria scenario structure:
  - Routine HPV vaccination of girls aged 9 (begins 2025 ramp).
  - Screening of women 30-50 (VIA- or HPV-test-based).
  - Triage (colposcopy linkage) of screen-positives.
  - Ablation / excision of precancer; radiation as cancer treatment.

Baseline coverages reflect the status quo in Tanzania (resource-limited
cervical cancer programme); WHO scenario hits the 90% vaccination, 70%
screening, 90% treatment targets.
"""
import numpy as np
import sciris as sc
import starsim as ss
import hpvsim as hpv
import run_sim as rs

HIST = 2020
RAMP0, RAMP1 = 2025, 2030
END_SIM = 2100
YEARS = np.arange(HIST, END_SIM + 1)
SCREEN_GAP_YEARS = 5


def _ramp(v0, v1, y0=RAMP0, y1=RAMP1):
    """Coverage flat at v0 to y0, linear to v1 by y1, flat after (aligned to YEARS)."""
    return np.interp(YEARS, [HIST, y0, y1, END_SIM], [v0, v0, v1, v1])


def _annual_screen_prob(cov):
    """Convert target screening coverage of women 30-50 to a per-year screening
    probability (denominator = half the 20-year age span). The 5-year re-screen
    interval is enforced separately by the screening eligibility function."""
    return 1 - (1 - np.asarray(cov)) ** (1 / ((50 - 30) / 2))


def _by_year(values):
    """Coverage as a function of the sim: ``values`` (aligned to YEARS) at the current year"""
    return lambda sim: float(np.interp(sim.t.now('year'), YEARS, values))


def make_vaccination(cov0, cov1, start=2025):
    """Routine nonavalent HPV vaccination of girls aged 9, from ``start``, coverage ramping cov0 -> cov1."""
    cov = np.interp(YEARS, [HIST, start - 1, start, RAMP1, END_SIM], [0, 0, cov0, cov1, cov1])
    girls = ss.person.female & (ss.person.age >= 9) & (ss.person.age < 10)
    routine_vx = ss.vaccinate(hpv.vx('nonavalent'), who=girls, coverage=_by_year(cov), start=start, name='routine_vx')
    return routine_vx


def make_st(screen_cov0, screen_cov1, product, linkage0, linkage1, linkage_fast,
            treat_coverage, cancer_tx_coverage):
    """Screen -> triage -> ablation/excision/radiation cascade with ramped coverage.

    Women 30-49 are screened in yearly rounds, skipping those screened in the last
    SCREEN_GAP_YEARS; screen-positives are triaged (``tx_assigner``) to ablation,
    excision or radiation; failed ablations go on to excision.
    """
    women = ss.person.female & (ss.person.age >= 30) & (ss.person.age < 50)
    screening = ss.screen(hpv.dx(product), who=women, when=ss.schedule(every=ss.years(1), start=HIST),
                          coverage=_by_year(_annual_screen_prob(_ramp(screen_cov0, screen_cov1))),
                          skip_reached_within=ss.years(SCREEN_GAP_YEARS), name='screening')
    lcov = _ramp(linkage0, linkage1, y0=2024, y1=2025) if linkage_fast else _ramp(linkage0, linkage1)
    triage = ss.screen(hpv.dx('tx_assigner'), when=screening.positive, coverage=_by_year(lcov), name='triage')
    ablation = ss.treat(hpv.tx('ablation'), who=hpv.no_cancer, when=triage.ablation, coverage=treat_coverage, name='ablation')
    excision = ss.treat(hpv.tx('excision'), who=hpv.no_cancer, when=triage.excision, coverage=treat_coverage, name='excision')
    excision_after_ablation = ss.treat(hpv.tx('excision'), who=hpv.no_cancer, when=ablation.failed, coverage=treat_coverage, name='excision_after_ablation')
    radiation = ss.treat(hpv.radiation(), who=hpv.has_cancer, when=triage.radiation, coverage=cancer_tx_coverage, name='radiation')
    return [screening, triage, ablation, excision, excision_after_ablation, radiation]


def baseline_interventions():
    """Status quo: resource-limited coverage, VIA screening, modest treatment."""
    return [make_vaccination(0.80, 0.80)] + make_st(
        screen_cov0=0.05, screen_cov1=0.05, product='via',
        linkage0=0.20, linkage1=0.20, linkage_fast=False,
        treat_coverage=0.50, cancer_tx_coverage=0.40)


def who_interventions():
    """WHO 90-70-90: 90% vaccination, 70% screening (HPV-test), 90% treatment."""
    return [make_vaccination(0.80, 0.90)] + make_st(
        screen_cov0=0.05, screen_cov1=0.70, product='hpv',
        linkage0=0.20, linkage1=0.70, linkage_fast=True,
        treat_coverage=0.90, cancer_tx_coverage=0.90)


def run_scenarios(n_pars=5, n_seeds=1, end=END_SIM, do_save=True, **kwargs):
    """Run each scenario for the top ``n_pars`` calibrated parameter sets x ``n_seeds`` seeds; return {name: MultiSim}.

    kwargs go to run_sim.make_sims(), e.g. ``debug=1``."""
    builders = {'Baseline': baseline_interventions, 'WHO': who_interventions}
    msims = sc.objdict()
    for name, build in builders.items():
        msim = rs.make_sims(n_pars=n_pars, n_seeds=n_seeds, interventions=build, stop=end, **kwargs)
        msim.run()
        msims[name] = msim
    if do_save:
        sc.saveobj('results/tanzania_scenarios.obj', msims)
    return msims


if __name__ == '__main__':
    T = sc.timer()
    msims = run_scenarios()
    T.toc('Done')
