"""Plot HR-HPV prevalence in women by age, 1980-2100, with no vaccination.

Runs the top calibrated parameter sets over several seeds and plots prevalence for ages 25-35, 35-45
and 45-60, plus ages 25-60 both crude and standardised to the 2020 age structure, which shows whether
changes in overall prevalence come from the population's ageing or from changes within age groups.
"""
import numpy as np
import sciris as sc
import matplotlib.pyplot as plt
import run_sim as rs
import utils as ut

N_PARS = 5
N_SEEDS = 2
BANDS = [(25, 35), (35, 45), (45, 60), (25, 60)]
GENOTYPES = ['hpv16', 'hpv18', 'hi5', 'ohr']
STD_YEAR = 2020
RESFILE = 'raw_results/prevalence_by_age.obj'
FIGFILE = 'figures/tanzania_prevalence_by_age.png'


def prevalence_recorder(every=5):
    """An intervention function that records HPV prevalence and population size in women by age band,
    weighted by multiscale weight, every ``every`` years; results are in ``rec.out``."""
    out = dict(year=[], **{f'{a}-{b}': [] for a, b in BANDS}, **{f'n{a}-{b}': [] for a, b in BANDS})
    def rec(sim):
        yr = float(sim.t.now('year'))
        if abs(yr - round(yr)) > 1e-6 or round(yr) % every:
            return
        ppl = sim.people
        w = np.array(ppl.scale); f = np.array(ppl.female & ppl.alive); age = np.array(ppl.age)
        inf = np.zeros(len(age), bool)
        for g in GENOTYPES:
            inf |= np.array(sim.diseases[g].infected)
        out['year'].append(round(yr))
        for a, b in BANDS:
            m = f & (age >= a) & (age < b)
            out[f'{a}-{b}'].append((w*inf)[m].sum()/w[m].sum())
            out[f'n{a}-{b}'].append(w[m].sum())
    rec.out = out
    return rec


def run_one(i, seed, stop=2100):
    rec = prevalence_recorder()
    rs.make_sim(use_calib=i, seed=seed, interventions=[rec], stop=stop).run()
    return rec.out


def run(n_pars=N_PARS, n_seeds=N_SEEDS, do_save=True, **kwargs):
    res = sc.parallelize(run_one, iterkwargs=[dict(i=i, seed=s) for i in range(n_pars) for s in range(n_seeds)],
                         kwargs=kwargs)
    if do_save:
        sc.save(RESFILE, res)
    return res


def plot(res, start=1980):
    """Plot the mean across runs, with the range shaded."""
    yrs = np.array(res[0]['year']); keep = yrs >= start; yrs = yrs[keep]
    arr = lambda k: 100*np.array([np.array(r[k])[keep] for r in res])
    sub = [f'{a}-{b}' for a, b in BANDS[:-1]]
    i_std = list(yrs).index(STD_YEAR)
    std = []
    for r in res:  # Ages 25-60, standardised to the STD_YEAR age structure of each run
        n = np.array([np.array(r[f'n{b}'])[keep] for b in sub]); p = np.array([np.array(r[b])[keep] for b in sub])
        w = n[:, i_std] / n[:, i_std].sum()
        std.append(100*(w[:, None]*p).sum(0))
    std = np.mean(std, 0)

    ut.set_font(11)
    fig, ax = plt.subplots(figsize=(8, 5))
    for b, c in zip(sub, ['#257de0', '#f47230', '#00b894']):
        v = arr(b)
        ax.fill_between(yrs, v.min(0), v.max(0), color=c, alpha=0.15, lw=0)
        ax.plot(yrs, v.mean(0), color=c, lw=2, label=f'Ages {b}')
    ax.plot(yrs, arr('25-60').mean(0), color='#191919', lw=2, label='Ages 25-60, crude')
    ax.plot(yrs, std, color='#191919', lw=2, ls='--', label=f'Ages 25-60, standardised to {STD_YEAR} age structure')
    ax.legend(loc='lower center', frameon=False, fontsize=9, ncol=2)
    ax.set_xlim(start, yrs[-1]); ax.set_ylim(0, 30)
    ax.set_ylabel('HR-HPV prevalence in women (%)', color='#666666')
    ax.set_title(f'Tanzania, no vaccination: HPV prevalence by age, {start}-{yrs[-1]}', loc='left', fontsize=12, pad=22)
    ax.text(0, 1.01, f'Mean of {len(res)} runs (top calibrated parameter sets × seeds); shading = range',
            transform=ax.transAxes, fontsize=9, color='#666666')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color('#cccccc')
    ax.tick_params(colors='#666666'); ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGFILE, dpi=150)
    print(f'Ages 25-60: crude {arr("25-60").mean(0)[-1]:.1f}%, standardised {std[-1]:.1f}% in {yrs[-1]}; saved {FIGFILE}')
    return fig


if __name__ == '__main__':
    T = sc.timer()
    plot(run())  # Or plot(sc.load(RESFILE)) to replot saved results
    T.toc('Done')
