"""Custom analyzers for hpvsim_tanzania (ported to ss.Analyzer, v3.2)."""
import numpy as np
import sciris as sc
import starsim as ss
import hpvsim as hpv
import pandas as pd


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


class dhs_behaviour(ss.Analyzer):
    """DHS-style sexual-behaviour indicators by 5-year age band and sex.

    At ``year`` (mid-year), for alive non-fine agents aged 15-49, records:
        - ``married``: share currently in a marital partnership
        - ``nonmarital_12m``: share with a casual partnership at any time in the
          past 12 months (DHS: sex with a non-marital, non-cohabiting partner)
        - ``lifetime_partners``: mean number of partnerships ever formed, among
          those with at least one
        - ``debut_by_<x>``: share whose sexual debut is before age x (x in 15,
          18, 20, 22, 25), among those at least x years old

    ``self.df`` holds the results in the long format of
    data/tanzania_dhs2022_behaviour.csv.
    """
    AGES = [15, 20, 25, 30, 35, 40, 45]
    DEBUT_AGES = [15, 18, 20, 22, 25]

    def __init__(self, year=2022.5, **kwargs):
        super().__init__(**kwargs)
        self.year = year
        self.last_casual = np.full(0, -np.inf)
        self.n_partners = np.zeros(0)
        self.df = None

    def step(self):
        sim = self.sim
        now = float(sim.t.now('year'))
        if self.df is not None:
            return
        net = sim.networks.sexualnetwork
        n = len(sim.people.uid.raw)
        if len(self.last_casual) < n:
            self.last_casual = np.concatenate([self.last_casual, np.full(n - len(self.last_casual), -np.inf)])
            self.n_partners = np.concatenate([self.n_partners, np.zeros(n - len(self.n_partners))])
        new = np.asarray(net.edges.start_ti) == sim.ti
        for p in [net.edges.p1, net.edges.p2]:
            np.add.at(self.n_partners, np.asarray(p)[new], 1)
        if now < self.year - 1.0:
            return
        mask = net.edges_for_layer('c')
        for p in [net.edges.p1, net.edges.p2]:
            self.last_casual[np.asarray(p)[mask]] = now
        if now >= self.year:
            self.df = self._summarize(net, now)

    def _summarize(self, net, now):
        ppl = self.sim.people
        uids = (ppl.alive & ~ppl.fine).uids
        age = ppl.age[uids]
        female = ppl.female[uids]
        married = np.zeros(len(ppl.uid.raw), dtype=bool)
        mask = net.edges_for_layer('m')
        for p in [net.edges.p1, net.edges.p2]:
            married[np.asarray(p)[mask]] = True
        indicators = dict(
            married=married[uids],
            nonmarital_12m=self.last_casual[uids] > now - 1.0,
            lifetime_partners=self.n_partners[uids],
        )
        debut = net.debut[uids]
        rows = []
        for sex, is_sex in [('female', female), ('male', ~female)]:
            for a in self.AGES:
                inband = is_sex & (age >= a) & (age < a + 5)
                if not inband.any():
                    continue
                for name, vals in indicators.items():
                    sel = inband & (indicators['lifetime_partners'] > 0) if name == 'lifetime_partners' else inband  # DHS: among those who have had sex
                    rows.append(dict(name=name, sex=sex, age=a, value=vals[sel].mean(), n=sel.sum()))
                for x in self.DEBUT_AGES:
                    if a + 5 <= x:
                        continue
                    sel = inband & (age >= x)
                    rows.append(dict(name=f'debut_by_{x}', sex=sex, age=a, value=(debut[sel] < x).mean(), n=sel.sum()))
        return pd.DataFrame(rows)
