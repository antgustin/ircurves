"""Interest rate curve construction in Python 3.

This package provides tools for building and working with interest rate curves
using market-standard bootstrapping algorithms and conventions. It includes curve 
models based on common interpolation methods, specialized containers for market 
data, and various utilities for date arithmetic.

Main Components
---------------
InterestRateCurve
    Main class for fitting and prediction
ZeroQuote, SwapQuote
    Market data containers
offset_business_date, year_fraction
    Business date arithmetic and year-fraction calculations
DayCountConvention, RollConvention
    Market conventions

See Also
--------
Home Page: https://github.com/your-username/ircurves
Documentation: https://github.com/your-username/ircurves

Examples
--------
Basic usage:
>>> import numpy as np
>>> from ircurves import InterestRateCurve, ZeroQuote
>>> 
>>> # Create quotes
>>> quotes = []
>>> for rate, date_mat in [(.01, "2026-03-25"), (.02, "2026-05-25"), (.03, "2026-08-25")]:
...     quotes.append(
...         ZeroQuote(
...             rate=rate, 
...             date_ref="2026-02-23", 
...             date_spot="2026-02-25",
...             date_fix="2026-02-25", 
...             date_mat=date_mat, 
...             day_count="ACT/360"
...         )
...     )
>>>
>>> # Fit curve
>>> curve = InterestRateCurve(method="linear_zero")
>>> curve.fit(quotes)
"""
__version__ = "0.1.0"
__author__ = "Antoine Gustin"

from .bootstrap import InterestRateCurve
from .marketdata import Quote, ZeroQuote, SwapQuote, get_calendar
from .dateutils import (
    DateOffset,
    DateUnit,
    DayCountConvention,
    RollConvention,
    offset_business_date,
    compute_imm_date,
    year_fraction,
)

__all__ = [
    "InterestRateCurve",
    "Quote",
    "ZeroQuote",
    "SwapQuote",
    "DateOffset",
    "DateUnit",
    "DayCountConvention",
    "RollConvention",
    "offset_business_date",
    "compute_imm_date",
    "year_fraction",
    "get_calendar",
]
