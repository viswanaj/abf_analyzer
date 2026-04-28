"""
Python port of FADE (Fast automated blind deconvolution of EPSCs).

Original: https://github.com/andorardo/fade (BSD-3-Clause).
"""

from .fade import FADE, filter_func

__all__ = ["FADE", "filter_func"]
