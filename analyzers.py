"""Custom analyzers for hpvsim_tanzania (ported to ss.Analyzer, v3.2)."""
import numpy as np
import sciris as sc
import starsim as ss
import hpvsim as hpv


class cohort_cancers(ss.Analyzer):
    """Scaled cancer-detection counts in an ageing cohort from ``start``.

    The cohort has initial age range ``cohort_age`` at year ``start`` and ages
    at 1 year per calendar year. ``results`` is a 1D (npts,) array of scaled
    cancer counts attributable to that cohort each year of the sim after
    ``start``. HPV detection events are unioned across all genotype modules.
    """

    def __init__(self, cohort_age=None, start=None, **kwargs):
        super().__init__(**kwargs)
        self.start = start or 2024
        self.cohort_age = cohort_age or [9, 16]
        self.years = None
        self.results_arr = None  # 1D np array; ss.Result-free for backward compat.
        self.si = None
        self.hpv_modules = None

    def init_pre(self, sim):
        super().init_pre(sim)
        self.hpv_modules = [d for d in sim.diseases.values() if isinstance(d, hpv.HPV)]
        yv = np.floor(np.asarray(sim.timevec)).astype(int)
        matches = np.where(yv >= self.start)[0]
        self.si = int(matches[0]) if len(matches) else len(yv)
        self.years = yv[self.si:]
        self.results_arr = np.zeros(len(self.years))

    def step(self):
        sim = self.sim
        ti = sim.ti
        now_year = float(sim.timevec[ti])
        if now_year < self.start:
            return
        year_floor = int(np.floor(now_year))
        matches = np.where(self.years == year_floor)[0]
        if not len(matches):
            return
        idx = int(matches[0])
        time_elapsed = now_year - self.start
        age_lo = self.cohort_age[0] + time_elapsed
        age_hi = self.cohort_age[1] + time_elapsed
        ppl = sim.people
        alive = ppl.alive.values
        in_cohort = alive & (ppl.age.values >= age_lo) & (ppl.age.values <= age_hi)
        new_cancer = np.zeros_like(alive)
        for mod in self.hpv_modules:
            new_cancer |= ((mod.ti_cancer_detection.values == ti) & mod.cancerous.values)
        hit = in_cohort & new_cancer
        if hit.any():
            scale = getattr(ppl, 'scale', None)
            w = scale.values[hit] if scale is not None else 1.0
            self.results_arr[idx] += float(np.sum(w))

    @staticmethod
    def reduce(analyzers, use_mean=False, quantiles=None):
        """Collapse a list of per-seed cohort_cancers into median + bands."""
        if quantiles is None:
            quantiles = {'low': 0.1, 'high': 0.9}
        if not isinstance(quantiles, dict):
            try:
                quantiles = {'low': float(quantiles[0]), 'high': float(quantiles[1])}
            except Exception as E:
                raise ValueError(
                    f'Could not convert {quantiles} into a quantiles object: must be a dict '
                    f'with keys low, high or a 2-element array ({E})')

        base = analyzers[0]
        reduced = sc.dcp(base)
        raw = np.stack([a.results_arr for a in analyzers], axis=-1)
        reduced.raw = raw
        reduced.results_arr = np.quantile(raw, 0.5, axis=-1)
        reduced.low = np.quantile(raw, quantiles['low'], axis=-1)
        reduced.high = np.quantile(raw, quantiles['high'], axis=-1)
        sums = raw.sum(axis=0)
        reduced.cum_cancers_best = float(np.quantile(sums, 0.5))
        reduced.cum_cancers_low = float(np.quantile(sums, quantiles['low']))
        reduced.cum_cancers_high = float(np.quantile(sums, quantiles['high']))
        return reduced
