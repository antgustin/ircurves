"""Market data containers and utilities.

This module provides utilities for loading and handling market data, including
standard market calendars and ticker registries. It also defines the `Quote` 
class and its subclasses (e.g. `ZeroQuote`, `SwapQuote`) for representing 
different types of market-quoted instruments.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .dateutils import (
    DateUnit,
    DateOffset,
    DayCountConvention,
    RollConvention,
    offset_business_date,
    year_fraction,
)
from .helpers import _normalize_dt64, _normalize_dt64_scalar


# Get the directory containing this module
_MODULE_DIR = Path(__file__).parent

_CALENDAR_FILEPATHS = {  # Ensure UTF-8 encoding
    "target2": _MODULE_DIR / "data" / "calendars" / "calendar_target2.csv",
    "newyork": _MODULE_DIR / "data" / "calendars" / "calendar_newyork.csv",
    "london": _MODULE_DIR / "data" / "calendars" / "calendar_london.csv",
}
_CSV_OPTIONS: dict[str, Any] = {
    "sep": ",",
    "decimal": ".",
    "quotechar": '"',
    "encoding": "utf-8",
}
_REGISTRY_FILEPATHS = {  # Ensure UTF-8 encoding
    "Bloomberg": _MODULE_DIR / "data" / "registries" / "bloomberg_tickers_registery.csv",
    "LSEG": _MODULE_DIR / "data" / "registries" / "lseg_tickers_registery.csv",
}
_REGISTRY_DTYPES: dict[str, Any] = {
    "ticker_prefix": str,
    "ticker_suffix": str,
    "type": str,
    "spot_lag_days": int,
    "tenor": str,
    "day_count": str,
    "fixed_leg_day_count": str,
    "date_roll": str,
}


def get_calendar(name: str) -> NDArray[np.datetime64]:
    """Return a standard market calendar as an array of (future) holidays.

    Parameters
    ----------
    name : {"newyork", "london", "target2"}
        The name of the calendar. See 'Notes' for details.

    Returns
    -------
    numpy.ndarray of numpy.datetime64[D]
        An array of holidays as numpy.datetime64[D] values.

    Notes
    -----
    The supported calendars are:
    - "newyork": NYSE calendar (US federal holidays)
    - "london": LSE calendar (UK bank holidays)
    - "target2": TARGET2 calendar (EU-wide holidays)
    """
    try:
        filepath = _CALENDAR_FILEPATHS[name]
    except KeyError:
        raise ValueError(
            f"Invalid calendar name: {name!r}. "
            f"Expected one of {list(_CALENDAR_FILEPATHS)}"
        )
    df = pd.read_csv(str(filepath), **_CSV_OPTIONS, header=0, index_col=0, dtype=str)
    for col in df.columns:
        df[col] = pd.to_datetime(df[col], format="%Y-%m-%d")
    return df.values.flatten().astype("datetime64[D]")


def _get_registry(name: str) -> pd.DataFrame:
    # TODO: Make public when Quote.from_ticker() is available
    # Load a registry by name, as a DataFrame
    try:
        filepath = _REGISTRY_FILEPATHS[name]
    except KeyError:
        raise ValueError(
            f"Invalid registry name: {name!r}. "
            f"Expected one of {list(_REGISTRY_FILEPATHS)}"
        )
    return pd.read_csv(
        str(filepath),
        **_CSV_OPTIONS,
        dtype=defaultdict(None, **_REGISTRY_DTYPES),
        usecols=list(_REGISTRY_DTYPES),
    )


def _match_ticker_in_registry(ticker: str, registry: pd.DataFrame) -> pd.Series:
    # Get quote information from a registry, using the ticker prefix/suffix
    # Suffix can be '' or NaN (both treated as NaN)
    for idx, pre, suf in zip(
        registry.index, registry["ticker_prefix"], registry["ticker_suffix"]
    ):
        is_match = ticker.startswith(pre)
        if suf and not np.isnan(suf):
            is_match &= ticker.endswith(suf)
        if is_match:
            return idx
    else:
        raise ValueError(f"Ticker '{ticker}' does not match any entry in registry")


class Quote(ABC):
    """Abstract base class for market quotes.

    Subclasses should implement `year_fraction()` to compute the relevant year
    fraction(s) for the quote.

    Parameters
    ----------
    rate : float
        The quoted rate (e.g. deposit rate, swap rate).
    date_ref : date-like scalar
        The reference date of the quote (i.e. trade date).
    date_spot : date-like scalar
        The spot date of the quote.

    Attributes
    ----------
    date_mat : numpy.datetime64[D]
        The maturity date of the quote. For some quote types (e.g. swaps), the 
        maturity date may be inferred during initialization.
    """

    def __init__(self, rate: float, date_ref: ArrayLike, date_spot: ArrayLike) -> None:
        """Initialize a Quote instance with the given parameters."""
        self.rate = rate
        self.date_ref = _normalize_dt64_scalar(date_ref)
        self.date_spot = _normalize_dt64_scalar(date_spot)
        self.date_mat: np.datetime64 | None = None

    @abstractmethod
    def year_fraction(self) -> float | NDArray[np.float64]:
        """Compute the relevant year fraction(s) for the quote.

        Returns
        -------
        float or numpy.ndarray of float
            The year fraction(s) relevant to the quote.
        """
        ...


class ZeroQuote(Quote):
    """A Quote subclass for zero-coupon instruments.
    
    Parameters
    ----------
    rate : float
        The quoted rate (e.g. deposit rate, FRA rate).
    date_ref : date-like scalar
        The reference date of the quote (i.e. trade date).
    date_spot : date-like scalar
        The spot date of the quote.
    date_fix : date-like scalar
        The fixing date of the quote.
    date_mat : date-like scalar
        The maturity date of the quote.
    day_count : str or DayCountConvention
        The day-count convention to use for year fraction calculations.
        
    Notes
    -----
    This class can be used for both cash rates (e.g. deposits), in which case
    `date_fix` should be set to `date_spot`, and forward rates (e.g. FRAs), with
    `date_fix > date_spot`. Zero-coupon quotes are treated identically under 
    both single- and dual-curve methodologies, as they can be directly translated 
    into discount factors.
    """

    def __init__(
        self,
        rate: float,
        date_ref: ArrayLike,
        date_spot: ArrayLike,
        date_fix: ArrayLike,
        date_mat: ArrayLike,
        day_count: str | DayCountConvention,
    ) -> None:
        """Initialize a ZeroQuote instance with the given parameters."""
        super().__init__(rate, date_ref, date_spot)
        self.date_fix = _normalize_dt64_scalar(date_fix)
        self.date_mat = _normalize_dt64_scalar(date_mat)
        self.day_count = DayCountConvention(day_count)

    @classmethod
    def from_offsets(
        cls,
        rate: float,
        date_ref: ArrayLike,
        spot_lag_bdays: int,
        offset_fix: DateOffset,
        offset_mat: DateOffset,
        day_count: str | DayCountConvention,
        roll: str | RollConvention = RollConvention.MOD_FOLLOWING,
        holidays: ArrayLike | None = None,
    ) -> ZeroQuote:
        """Create a ZeroQuote instance using the specified offsets and conventions.
        
        Parameters
        ----------
        rate : float
            The quoted rate (e.g. deposit rate, FRA rate).
        date_ref : date-like scalar
            The reference date of the quote (i.e. trade date).
        spot_lag_bdays : int
            The spot lag in business days.
        offset_fix : DateOffset
            The time span between the spot date and the fixing date.
        offset_mat : DateOffset
            The time span between the spot date and the maturity date.
        day_count : str or DayCountConvention
            The day-count convention to use for year-fraction calculations.
        roll : str or RollConvention, default=RollConvention.MOD_FOLLOWING
            The date-rolling convention to use when computing dates, to ensure
            they fall on business days (default is "modified_following"). See
            `RollConvention` for details.
        holidays : array-like of dates, optional
            An array of holiday dates to consider when computing business days.
            If None, only weekends are considered non-business days.
        
        Returns
        -------
        ZeroQuote
            A ZeroQuote instance.
        """
        date_ref = _normalize_dt64_scalar(date_ref)
        offset_spot = DateOffset(spot_lag_bdays, DateUnit.BUS_DAYS)
        date_spot = offset_business_date(
            date_ref, offset_spot, roll=roll, holidays=holidays
        )
        date_fix = offset_business_date(
            date_spot, offset_fix, roll=roll, holidays=holidays
        )
        date_mat = offset_business_date(
            date_spot, offset_mat, roll=roll, holidays=holidays
        )
        return cls(
            rate=rate,
            date_ref=date_ref,
            date_spot=date_spot,
            date_fix=date_fix,
            date_mat=date_mat,
            day_count=day_count,
        )

    # @classmethod
    # def from_ticker(
    #     cls,
    #     ticker: str,
    #     rate: float,
    #     date_ref: np.datetime64,
    #     source: str,
    # ):
    #     # TODO: Need to use full-ticker registries to allow this (not prefix/suffix)
    #     registry = _get_registry(source)
    #     info = _match_ticker_in_registry(ticker, registry)
    #     code = ticker[len(info['ticker_prefix']):-len(info['ticker_suffix'])]
    #     if info['type'] == 'fra':
    #         p_fix, p_mat = _get_fra_periods(code, source)
    #         unit = 'm'
    #     return cls.from_periods(
    #         rate=rate,
    #         date_ref=date_ref,
    #         spot_lag_days=info['spot_lag_days'],
    #         periods_fix=None,
    #         periods_mat=None,
    #         unit='m',
    #         yf_conv=info['day_count'],
    #         date_roll_conv=info['date_roll'],
    #         calendar=info['calendar'],
    #     )

    def is_forward(self) -> bool:
        """Determine whether the quote is a forward rate, based on the fixing date.

        Returns
        -------
        bool
            True if the quote is a forward rate, False otherwise.
        """
        return self.date_spot != self.date_fix

    def year_fraction(self) -> float:
        """Compute the year fraction between the fixing and maturity dates.

        This method computes the year fraction (i.e. accrual factor) that is
        relevant for translating the quote into a discount factor. The day-count 
        convention is read from the `day_count` attribute.
        
        Returns
        -------
        float
            The year fraction.
        """
        return year_fraction(
            self.date_fix, self.date_mat, day_count=self.day_count,  # type: ignore
        )


def _compute_settles_from_offset(
    date_spot: np.datetime64,
    date_mat: np.datetime64,
    freq: DateOffset,
    roll: str | RollConvention,
    holidays: ArrayLike | None,
) -> NDArray[np.datetime64]:
    # TODO: Rename to something more generic (same spirit as np.arange)
    """Compute settlement dates corresponding to a given frequency and maturity."""
    # Any necessary broken period is inserted first
    dates = []
    for i in range(1, 10_000):
        offset = DateOffset(i * freq.periods, freq.unit)
        d = offset_business_date(date_spot, offset, roll=roll, holidays=holidays)
        if d > date_mat:
            break
        dates.append(d)
    if len(dates) == 0:  # date_spot + freq > date_mat
        raise ValueError(
            f"Invalid frequency {freq}: spot date {date_spot} plus one period "
            f"exceeds maturity date {date_mat}"
        )
    if dates[-1] < date_mat:  # Need broken period first
        dates = [date_mat]
        for i in range(1, 10_000):  # Go backwards from date_mat
            offset = DateOffset(-i * freq.periods, freq.unit)
            d = offset_business_date(date_mat, offset, roll=roll, holidays=holidays)
            if d < date_spot:
                break
            dates.append(d)  # pyright: ignore[reportArgumentType]
        dates = dates[::-1]
    return _normalize_dt64(dates)


class SwapQuote(Quote):
    """A Quote subclass for plain-vanilla interest rate swaps.

    Parameters
    ----------
    rate : float
        The quoted swap rate.
    date_ref : date-like scalar
        The reference date of the quote (i.e. trade date).
    date_spot : date-like scalar
        The spot date of the quote.
    day_count_fixed : str or DayCountConvention
        The day-count convention to use for year-fraction calculations on the 
        fixed leg.
    dates_fixed : array-like of dates
        The settlement (i.e. payment) dates of the fixed leg, including the 
        maturity date but excluding the spot date.
    day_count_float : str or DayCountConvention, default=day_count_fixed
        The day-count convention to use for year-fraction calculations on the 
        floating leg. If None, defaults to `day_count_fixed`.
    dates_float : array-like of dates, optional
        The settlement (i.e. payment) dates of the floating leg, including the 
        maturity date but excluding the spot date. If None, defaults to 
        `dates_fixed` (i.e. the same schedule as the fixed leg).
    
    Attributes
    ----------
    date_mat : numpy.datetime64[D]
        The maturity date of the quote. Inferred during initialization as the 
        furthest settlement date across both legs.
    
    Notes
    -----
    This class can be used for "plain-vanilla" interest rate swaps, where all 
    coupons (across both legs) have the same notional, and all coupons on the 
    fixed leg have the same rate. No restrictions are imposed on the payment 
    schedule of either leg.
    """

    def __init__(
        self,
        rate: float,
        date_ref: ArrayLike,
        date_spot: ArrayLike,
        dates_fixed: ArrayLike,
        day_count_fixed: str | DayCountConvention,
        dates_float: ArrayLike | None = None,
        day_count_float: str | DayCountConvention | None = None,
    ) -> None:
        """Initialize a SwapQuote instance with the given parameters."""
        super().__init__(rate, date_ref, date_spot)
        self.day_count_fixed = DayCountConvention(day_count_fixed)
        self.day_count_float = self.day_count_fixed
        if day_count_float is not None:
            self.day_count_float = DayCountConvention(day_count_float)
        self.dates_fixed = _normalize_dt64(dates_fixed)
        self.dates_float = self.dates_fixed
        if dates_float is not None:
            self.dates_float = _normalize_dt64(dates_float)
        self.date_mat = max(self.dates_fixed[-1], self.dates_float[-1])

    @classmethod
    def from_offsets(
        cls,
        rate: float,
        date_ref: ArrayLike,
        spot_lag_bdays: int,
        offset_mat: DateOffset,
        freq_fixed: DateOffset,
        day_count_fixed: str | DayCountConvention,
        freq_float: DateOffset | None = None,
        day_count_float: str | DayCountConvention | None = None,
        roll: str | RollConvention = RollConvention.MOD_FOLLOWING,
        holidays: ArrayLike | None = None,
    ) -> SwapQuote:
        """Create a SwapQuote instance using the specified offsets and conventions.

        Parameters
        ----------
        rate : float
            The quoted swap rate.
        date_ref : date-like scalar
            The reference date of the quote (i.e. trade date).
        spot_lag_bdays : int
            The spot lag in business days.
        offset_mat : DateOffset
            The offset between the spot date and the maturity date.
        freq_fixed : DateOffset
            The payment frequency of the fixed leg. Must satisfy 
            `date_spot + freq_fixed <= date_mat`.
        day_count_fixed : str or DayCountConvention
            The day-count convention to use for year-fraction calculations on 
            the fixed leg.
        freq_float : DateOffset, optional
            The payment frequency of the floating leg. Must satisfy 
            `date_spot + freq_float <= date_mat`. If None, the floating leg
            has the same payment schedule as the fixed leg.
        day_count_float : str or DayCountConvention, default=day_count_fixed
            The day-count convention to use for year-fraction calculations on 
            the floating leg. If None, defaults to `day_count_fixed`.
        roll : str or RollConvention, default=RollConvention.MOD_FOLLOWING
            The date-rolling convention to use when computing dates, to ensure
            they fall on business days (default is "modified_following"). See
            `RollConvention` for details.
        holidays : array-like of dates, optional
            An array of holiday dates to consider when computing business days.
            If None, only weekends are considered non-business days.

        Raises
        ------
        ValueError
            If the specified frequencies are too large given the spot and 
            maturity dates.
        
        Returns
        -------
        SwapQuote
            A SwapQuote instance.
        """
        date_ref = _normalize_dt64_scalar(date_ref)
        offset_spot = DateOffset(spot_lag_bdays, DateUnit.BUS_DAYS)
        date_spot: np.datetime64 = offset_business_date(
            date_ref, offset_spot, roll=roll, holidays=holidays
        )  # pyright: ignore[reportAssignmentType]
        date_mat: np.datetime64 = offset_business_date(
            date_spot, offset_mat, roll=roll, holidays=holidays
        )  # pyright: ignore[reportAssignmentType]
        dates_fixed = _compute_settles_from_offset(
            date_spot, date_mat, freq_fixed, roll=roll, holidays=holidays
        )
        dates_float = None
        if freq_float is not None and freq_float != freq_fixed:
            dates_float = _compute_settles_from_offset(
                date_spot, date_mat, freq_float, roll=roll, holidays=holidays
            )
        return cls(
            rate=rate,
            date_ref=date_ref,
            date_spot=date_spot,
            day_count_fixed=day_count_fixed,
            dates_fixed=dates_fixed,
            day_count_float=day_count_float,
            dates_float=dates_float,
        )

    # @classmethod
    # def from_ticker(
    #     cls,
    #     rate: float,
    #     date_ref: np.datetime64,
    #     source: str,
    #     calendar: Optional[str] = None,
    # ):
    #     # return cls(rate, date_ref, date_spot, yf_conv_fixed, dates_fixed, yf_conv_float, dates_float)
    #     pass

    def year_fraction(self, float_leg: bool = False) -> NDArray[np.float64]:
        """Compute the year fractions between coupon payment dates.

        This method computes the year fractions (i.e. accrual factors) between
        the successive payment dates of the specified leg (default is fixed leg). 
        The first such period is from the spot date to the first payment date.
        The day-count convention is read from either the `day_count_fixed` or 
        `day_count_float` attribute, depending on the specified leg.

        Parameters
        ----------
        float_leg : bool, default=False
            If True, compute year fractions for the floating leg. If False, use
            the fixed leg (default is False).

        Returns
        -------
        numpy.ndarray of float of shape (len(dates_fixed) or len(dates_float),)
            The year fractions corresponding to the payment schedule of the 
            specified leg.
        """
        dates, day_count = self.dates_fixed, self.day_count_fixed
        if float_leg:
            dates, day_count = self.dates_float, self.day_count_float
        return year_fraction(
            np.insert(dates[:-1], 0, self.date_spot), dates, day_count=day_count
        ) # pyright: ignore[reportReturnType]
