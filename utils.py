"""Utilities for hpvsim_tanzania: fonts, sexual-behaviour data, datafiles."""
import sciris as sc
import pandas as pd


def set_font(size=None, font='Libertinus Sans'):
    """Set the plotting font."""
    sc.fonts(add=sc.thisdir(aspath=True) / 'assets' / 'LibertinusSans-Regular.otf')
    sc.options(font=font, fontsize=size)


def make_sb_data(dist_type='lognormal', debut_bias=None):
    """Sexual debut distribution for Tanzania, from DHS-fitted lognormal pars."""
    import os
    if debut_bias is None:
        debut_bias = [0, 0]
    here = os.path.dirname(os.path.abspath(__file__))
    sb_f = pd.read_csv(os.path.join(here, f'data/sb_pars_women_{dist_type}.csv'))
    sb_m = pd.read_csv(os.path.join(here, f'data/sb_pars_men_{dist_type}.csv'))
    rowf = sb_f.loc[sb_f['location'] == 'Tanzania'].iloc[0]
    rowm = sb_m.loc[sb_m['location'] == 'Tanzania'].iloc[0]
    return dict(
        f=dict(dist=rowf['dist'], par1=rowf['par1'] + debut_bias[0], par2=rowf['par2']),
        m=dict(dist=rowm['dist'], par1=rowm['par1'] + debut_bias[1], par2=rowm['par2']),
    )


def make_datafiles():
    """Calibration target files for Tanzania.

    Matches the 1dose Tanzania target set (cancer cases, ASR, cancerous genotype
    distribution). ``tanzania_cin3_types.csv`` is also available in data/ as an
    optional extra target for a future recalibration.
    """
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    return [
        os.path.join(here, 'data/tanzania_cancer_cases.csv'),
        os.path.join(here, 'data/tanzania_asr_cancer_incidence.csv'),
        os.path.join(here, 'data/tanzania_cancer_types.csv'),
    ]
