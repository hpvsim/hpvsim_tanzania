"""Utilities for hpvsim_tanzania: plotting font."""
import sciris as sc


def set_font(size=None, font='Libertinus Sans'):
    """Set the plotting font."""
    sc.fonts(add=sc.thisdir(aspath=True) / 'assets' / 'LibertinusSans-Regular.otf')
    sc.options(font=font, fontsize=size)
