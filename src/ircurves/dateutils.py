"""Utilities for date arithmetic and year-fraction calculations.

This module implements various functions for date arithmetic and year-fraction 
calculations, as well as classes for representing date offsets and various market 
conventions.

Notes
-----
Any representation of dates is allowed at the public boundary, while the module
enforces the use of one-dimensional numpy arrays of datetime64[D] internally.
"""
from __future__ import annotations
import re
import enum
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .helpers import _normalize_arraylike_1d, _normalize_dt64


@enum.unique  # No duplicate members allowed
class DateUnit(enum.Enum):
    """Supported date offset units.

    This enumeration lists the supported units for the `DateOffset` class. 
    Each unit corresponds to a specific way of offsetting dates.

    Attributes
    ----------
    BUS_DAYS : str
        Business days i.e. excluding weekends and holidays ("B").
    DAYS : str
        Calendar days ("D").
    WEEKS : str
        Calendar weeks ("W").
    MONTHS : str
        Calendar months, with end-of-month adjustment ("M").
    YEARS : str
        Calendar years, with end-of-month adjustment ("Y").

    Examples
    --------
    >>> DateUnit.DAYS
    <DateUnit.DAYS: 'D'>
    >>> DateOffset(3, DateUnit.WEEKS)
    DateOffset(periods=3, unit=<DateUnit.WEEKS: 'W'>
    """
    BUS_DAYS = "B"
    DAYS = "D"
    WEEKS = "W"
    MONTHS = "M"
    YEARS = "Y"


@dataclass(frozen=True)
class DateOffset:
    """Represents an offset to be applied to a date.
    
    This class represents a date offset as a number of periods and a unit of 
    time. It provides methods for creating offsets from strings and converting 
    offsets to NumPy timedelta64 objects.
    
    Parameters
    ----------
    periods : int
        The number of periods in the offset. Can be positive or negative.
    unit : DateUnit
        The unit of time for the offset.

    Raises
    ------
    TypeError
        If `unit` is not a `DateUnit` instance.

    Examples
    --------
    >>> DateOffset(3, DateUnit.WEEKS)
    DateOffset(periods=3, unit=<DateUnit.WEEKS: 'W'>
    >>> DateOffset.zero()
    DateOffset(periods=0, unit=<DateUnit.DAYS: 'D'>)
    >>> DateOffset.from_string("2M")
    DateOffset(periods=2, unit=<DateUnit.MONTHS: 'M'>)
    >>> DateOffset.from_string("5b")
    DateOffset(periods=5, unit=<DateUnit.BUS_DAYS: 'B'>)
    >>> offset_business_date(
    ...     np.datetime64("2026-01-02", "D"),
    ...     DateOffset(5, DateUnit.MONTHS),
    ... )
    numpy.datetime64('2026-06-02')
    """
    periods: int
    unit: DateUnit

    def __post_init__(self) -> None:
        # Validate that 'unit' is a DateUnit instance
        if not isinstance(self.unit, DateUnit):
            raise TypeError(
                f"'unit' must be a DateUnit instance, got {type(self.unit).__name__}"
            )
        
    @classmethod
    def zero(cls) -> DateOffset:
        """Return an offset of length zero."""
        return cls(0, DateUnit.DAYS)

    @classmethod
    def from_string(cls, s: str) -> DateOffset:
        """Create a DateOffset instance from a string representation.

        Parameters
        ----------
        s : str
            The string representation of the offset, where the first character(s) 
            represent the number of periods, followed by a unit character (one 
            of "B", "D", "W", "M", "Y", case-insensitive, see `DateUnit`).

        Returns
        -------
        DateOffset
            The corresponding DateOffset instance.

        Raises
        ------
        ValueError
            If the string is not a valid offset representation.
        
        Examples
        --------
        >>> DateOffset.from_string("3D")
        DateOffset(periods=3, unit=<DateUnit.DAYS: 'D'>)
        >>> DateOffset.from_string("5b")
        DateOffset(periods=5, unit=<DateUnit.BUS_DAYS: 'B'>)
        >>> DateOffset.from_string("12W")
        DateOffset(periods=12, unit=<DateUnit.WEEKS: 'W'>)
        >>> DateOffset.from_string("-1m")
        DateOffset(periods=-1, unit=<DateUnit.MONTHS: 'M'>)
        >>> DateOffset.from_string("invalid")
        Traceback (most recent call last):
            ...
        ValueError: Invalid offset string: 'invalid'
        >>> DateOffset.from_string("3X")
        Traceback (most recent call last):
            ...
        ValueError: Invalid offset unit: 'X'. Expected one of ['B', 'D', 'W', 
        'M', 'Y']
        """
        m = re.fullmatch(r"(-?\d+)\s*([BDWMY])", s.strip().upper())
        if not m:
            raise ValueError(f"Invalid offset string: {s!r}")
        periods, unit = int(m.group(1)), m.group(2)
        try:
            unit = DateUnit(unit)
        except ValueError:
            raise ValueError(
                f"Invalid offset unit: {unit!r}. "
                f"Expected one of {[x.value for x in DateUnit]}"
            )
        return cls(periods, unit)

    def to_numpy(self) -> np.timedelta64:
        """Convert the DateOffset to a numpy.timedelta64 object.

        Not applicable to business day offsets ("B").
        
        Returns
        -------
        numpy.timedelta64
            The corresponding numpy.timedelta64 object.
        """
        return np.timedelta64(self.periods, self.unit.value)


@enum.unique  # No duplicate members allowed
class RollConvention(enum.Enum):
    """Supported date-rolling conventions.
    
    This enumeration lists conventions specifying how a given date is to be
    rolled to the nearest business day.
    
    Attributes
    ----------
    FOLLOWING : str
        Always roll forward to the next business day.
    MOD_FOLLOWING : str
        Roll forward to the next business day; if the resulting date falls in 
        the next month, roll back to the previous business day instead.
    PRECEDING : str
        Always roll back to the previous business day.
    
    Examples
    --------
    >>> RollConvention.FOLLOWING
    <RollConvention.FOLLOWING: 'following'>
    >>> offset_business_date(
    ...     np.datetime64("2026-01-02", "D"),
    ...     DateOffset(1, DateUnit.DAYS),
    ...     roll=RollConvention.FOLLOWING,
    ... )
    numpy.datetime64('2026-01-05')
    """
    FOLLOWING = "following"
    MOD_FOLLOWING = "modified_following"
    PRECEDING = "preceding"


@enum.unique  # No duplicate members allowed
class DayCountConvention(enum.Enum):
    """Supported day-count conventions.
    
    This enumeration lists the supported day-count conventions for 
    year-fraction (i.e. accrual factor) calculations.
    
    Attributes
    ----------
    ACT_360 : str
        "ACT/360" convention, also called "actual 360", "money market basis", 
        or "french". Follows definition 4.16(e) in the 2006 ISDA Definitions.
    ACT_365 : str
        "ACT/365 Fixed" convention, also called "english money market basis".
        Follows definition 4.16(d) in the 2006 ISDA Definitions.
    ACT_ACT : str
        "ACT/ACT ISDA" convention. Follows definition 4.16(b) in the 2006 ISDA 
        Definitions.
    _30_360 : str
        "30/360" convention, also called "360/360" or "bond basis". Follows 
        definition 4.16(f) in the 2006 ISDA Definitions, without an end-of-month 
        adjustment.

    Examples
    --------
    >>> DayCountConvention.ACT_360
    <DayCountConvention.ACT_360: 'ACT/360'>
    >>> year_fraction(
    ...     np.datetime64("2026-01-01", "D"),
    ...     np.datetime64("2026-07-01", "D"),
    ...     day_count=DayCountConvention._30_360,
    ... )
    0.5
    """
    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365"  # Fixed
    ACT_ACT = "ACT/ACT"  # ISDA definition
    _30_360 = "30/360"   # No end-of-month adjustment


def _dt64_to_year(date: NDArray[np.datetime64]) -> NDArray[np.int64]:
    # Return the year as an integer.
    return date.astype("datetime64[Y]").astype(int) + 1970


def _dt64_to_month(date: NDArray[np.datetime64]) -> NDArray[np.int64]:
    # Return the month as an integer.
    return date.astype("datetime64[M]").astype(int) % 12 + 1


def _dt64_to_day(date: NDArray[np.datetime64]) -> NDArray[np.int64]:
    # Return the day of the month as an integer.
    return (date - date.astype("datetime64[M]")).astype(int) + 1


def _dt64_to_weekday(date: NDArray[np.datetime64]) -> NDArray[np.int64]:
    # Return the day of the week as an integer, where Monday is 0 and Sunday is 6.
    return (date.astype("datetime64[D]").view("int64") - 4) % 7


def _dt64_to_ymd(
    date: NDArray[np.datetime64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    # Convenience wrapper
    return _dt64_to_year(date), _dt64_to_month(date), _dt64_to_day(date)


def _ymd_to_dt64(
    year: NDArray[np.int64], month: NDArray[np.int64], day: NDArray[np.int64]
) -> NDArray[np.datetime64]:
    # Builds datetime64[D] from year, month, day
    date = (year - 1970).astype("datetime64[Y]")
    date = date.astype("datetime64[M]") + month - 1
    date = date.astype("datetime64[D]") + day - 1
    return date  # pyright: ignore[reportReturnType]


def _year_to_jan1(year: NDArray[np.int64]) -> NDArray[np.datetime64]:
    return year.astype(str).astype("datetime64[D]")


def _is_leap_year(year: NDArray[np.int64]) -> NDArray[np.bool_]:
    return (year % 4 == 0) & (
        ~(year % 100 == 0)  # if divisible by 100
        | (year % 400 == 0)  # then check if divisible by 400
    )


def _days_in_year(year: NDArray[np.int64]) -> NDArray[np.int64]:
    return 365 + _is_leap_year(year).astype(np.int64)


def _days_in_month(
    year: NDArray[np.int64], month: NDArray[np.int64]
) -> NDArray[np.int64]:
    start_of_next_month = _ymd_to_dt64(
        year, month + 1, day=np.tile(1, year.shape)
    )
    return _dt64_to_day(start_of_next_month - 1)


def _offset_years(
    date: NDArray[np.datetime64], periods: int
) -> NDArray[np.datetime64]:
    # Offset a date by a given number of years, with end-of-month adjustment.
    # Negative offsets are allowed.
    y0, m0, d0 = _dt64_to_ymd(date)
    y1, m1 = y0 + periods, m0
    d1 = np.minimum(d0, _days_in_month(year=y1, month=m1))  # eom adjustment
    return _ymd_to_dt64(y1, m1, d1)


def _offset_months(
    date: NDArray[np.datetime64], periods: int
) -> NDArray[np.datetime64]:
    # Offset a date by a given number of months, with end-of-month adjustment.
    # Negative offsets are allowed.
    y0, m0, d0 = _dt64_to_ymd(date)
    _dm = m0 + periods - 1
    y1, m1 = y0 + _dm // 12, _dm % 12 + 1
    d1 = np.minimum(d0, _days_in_month(year=y1, month=m1))  # eom adjustment
    return _ymd_to_dt64(y1, m1, d1)


def _offset_td64(
    date: NDArray[np.datetime64], offset: DateOffset
) -> NDArray[np.datetime64]:
    return date + offset.to_numpy()


def _wrap_offset_years(
    date: NDArray[np.datetime64], offset: DateOffset
) -> NDArray[np.datetime64]:
    return _offset_years(date, periods=offset.periods)


def _wrap_offset_months(
    date: NDArray[np.datetime64], offset: DateOffset
) -> NDArray[np.datetime64]:
    return _offset_months(date, periods=offset.periods)


_HANDLERS_OFFSET_DATE: dict[DateUnit, Callable] = {
    DateUnit.DAYS: _offset_td64,
    DateUnit.WEEKS: _offset_td64,
    DateUnit.MONTHS: _wrap_offset_months,
    DateUnit.YEARS: _wrap_offset_years,
}


def _offset_date(
    date: NDArray[np.datetime64], offset: DateOffset
) -> NDArray[np.datetime64]:
    """Offset a date by a given number of days, weeks, months or years."""
    # Negative offsets are allowed.
    # 
    # When offsetting by months or years, only the corresponding date component 
    # is incremented, while the other components are left unchanged.
    #     Example: 2026-01-01 + 3M = 2026-04-01
    # The only exception is when the end month has fewer days than the start
    # month, in which case the day component is adjusted downward.
    #     Example: 2026-01-31 + 1M = 2026-02-28
    handler = _HANDLERS_OFFSET_DATE[offset.unit]
    return handler(date, offset)


def _roll_date(
    date: NDArray[np.datetime64],
    convention: RollConvention,
    holidays: NDArray[np.datetime64],
) -> NDArray[np.datetime64]:
    """Roll a date until it falls on a business day, using the specified convention."""
    step = -1 if convention == RollConvention.PRECEDING else 1
    step = np.tile(step, date.shape).astype(np.int64)
    month = _dt64_to_month(date)  # for modified following
    new_date = date.copy()
    while not (step == 0).all():
        is_busday = np.is_busday(new_date, holidays=holidays)
        step[is_busday] = 0
        new_date += step  #.astype("timedelta64[D]")
        if convention == RollConvention.MOD_FOLLOWING:
            is_next_month = _dt64_to_month(new_date) > month
            new_date: NDArray[np.datetime64] = np.where(  # reset to original date
                is_next_month, date, new_date
            )
            step[is_next_month] = -1  # switch to preceding
    return new_date


def _add_busdays(
    date: NDArray[np.datetime64],
    days: int,
    holidays: NDArray[np.datetime64],
) -> NDArray[np.datetime64]:
    """Offset a date by a given number of business days."""
    # Negative offsets are allowed.
    #
    # Adding business days is NOT the same as days with roll=following.
    # Example: 2B vs. 2D offset on a Friday
    step = 1 if days > 0 else -1
    new_date = date.copy()
    days_remaining = step * np.tile(days, new_date.shape).astype(np.int64)
    while (add_more := days_remaining > 0).any():
        new_date += np.timedelta64(step, "D") * add_more.astype(np.int64)
        days_remaining -= np.is_busday(new_date, holidays=holidays).astype(np.int64)
    return new_date


def offset_business_date(
    date: ArrayLike,
    offset: DateOffset,
    roll: str | RollConvention = RollConvention.MOD_FOLLOWING,
    holidays: ArrayLike | None = None,
) -> np.datetime64 | NDArray[np.datetime64]:
    """Offset a date by a given time span, with business day adjustment.

    This function offsets a given date by a specified time span, and then adjusts 
    the result to the nearest business day according to the specified roll 
    convention. When the offset is in business days, the function directly adds 
    the specified number of business days to the date, skipping non-business days 
    (weekends and holidays) as needed.
    
    Parameters
    ----------
    date : array-like of dates
        The date(s) to be offset. Can be a single date or an array of dates.
    offset : DateOffset
        The offset to be applied to the date(s). Negative offsets are allowed.
    roll : str or RollConvention, default=RollConvention.MOD_FOLLOWING
        The date-rolling convention to be used when the offset results in a 
        non-business day (default is "modified_following"). See `RollConvention` 
        for details.
    holidays : array-like of dates, optional
        An array of holiday dates to consider when computing business days.
        If None, only weekends are considered non-business days.
        
    Returns
    -------
    numpy.datetime64[D] or numpy.ndarray of numpy.datetime64[D]
        The offset date(s) after applying the business day adjustment. Coerced
        to a scalar if the input `date` is scalar.

    Notes
    -----
    The input `date` can be in any format that can be converted to 
    numpy.datetime64[D], such as strings, datetime.date, datetime.datetime, or 
    numpy.datetime64. The function enforces the use of numpy.datetime64[D] 
    internally, and ignores any time components in the input dates.
    
    Examples
    --------
    >>> offset_business_date(
    ...     np.datetime64("2026-01-02", "D"),
    ...     DateOffset(5, DateUnit.MONTHS),
    ... )
    numpy.datetime64('2026-06-02')
    >>> holidays = get_calendar("london")
    >>> offset_business_date(
    ...     np.datetime64("2026-01-02", "D"),
    ...     DateOffset(1, DateUnit.DAYS),
    ...     roll=RollConvention.FOLLOWING,
    ...     holidays=holidays,
    ... )
    numpy.datetime64('2026-01-05')
    >>> dates = np.array(["2026-01-02", "2026-01-03"], dtype="datetime64[D]")
    >>> offset_business_date(
    ...     dates,
    ...     DateOffset(1, DateUnit.DAYS),
    ...     roll=RollConvention.FOLLOWING,
    ...     holidays=holidays,
    ... )
    array(['2026-01-05', '2026-01-05'], dtype='datetime64[D]')
    """
    (date,), is_scalar_input = _normalize_arraylike_1d(_normalize_dt64(date))
    if holidays is None:
        holidays = np.array([])
    (holidays,), _ = _normalize_arraylike_1d(_normalize_dt64(holidays))
    if offset.unit == DateUnit.BUS_DAYS:
        new_date = _add_busdays(date, offset.periods, holidays=holidays)
    else:
        new_date = _roll_date(
            _offset_date(date, offset),
            holidays=holidays,
            convention=RollConvention(roll),
        )
    return new_date[0] if is_scalar_input else new_date  # .item() returns dt.datime


def _month_to_third_wednesday(
    year: NDArray[np.int64], month: NDArray[np.int64]
) -> NDArray[np.datetime64]:
    # Return date corresponding to third Wednesday of a given month.
    date = _ymd_to_dt64(year, month, day=np.tile(21, year.shape))
    sub_days = (_dt64_to_weekday(date) - 2) % 7  # Wednesday = 0
    return date - sub_days * np.timedelta64(1, "D")


def compute_imm_date(
    date_ref: ArrayLike,
    imm_code: str,
    roll: str | RollConvention = RollConvention.MOD_FOLLOWING,
    holidays: ArrayLike | None = None,
) -> np.datetime64:
    """Compute the next IMM date corresponding to the specified IMM code.
    
    Parameters
    ----------
    date_ref : date-like scalar
        The reference date from which to calculate the next IMM date.
    imm_code : str
        The IMM code specifying the month and year of the target IMM date. The 
        code should consist of a letter representing the month, followed by a 
        single digit representing the year. See 'Notes' for details.
    roll : str or RollConvention, default=RollConvention.MOD_FOLLOWING
        The date-rolling convention to be used when the calculated IMM date falls 
        on a non-business day (default is "modified_following"). See `RollConvention`
        for details.
    holidays : array-like of dates, optional
        An array of holiday dates to consider when computing business days. If 
        None, only weekends are considered non-business days.
    
    Returns
    -------
    numpy.datetime64[D]
        The next IMM date corresponding to the given reference date and IMM code.

    Notes
    -----
    IMM (International Monetary Market) dates are standardized settlement dates 
    used in the futures and options markets. By convention, an IMM date is the 
    third Wednesday of a  given month, rolled to the nearest business day. An 
    IMM code is a two-character string that specifies the month and year of the 
    target IMM date. IMM dates are only defined over the next 10 years, which 
    allows for this simple representation.
    
    The month is represented by a single (case-insensitive) letter, one of:
    | "F" = January      | "K" = May          | "U" = September
    | "G" = February     | "M" = June         | "V" = October
    | "H" = March        | "N" = July         | "X" = November
    | "J" = April        | "Q" = August       | "Z" = December   

    The year is represented by a single digit, from 0 to 9.

    The IMM code should be interpreted with respect to the reference date. For 
    example, the reference date 2026-06-01 implies:
    | IMM Code | Month | Year | IMM Date   |
    |----------|-------|------|------------|
    | "M6"     | June  | 2026 | 2026-06-17 |
    | "Z6"     | Dec   | 2026 | 2026-12-16 |
    | "H9"     | March | 2029 | 2029-03-21 |
    | "J0"     | April | 2030 | 2030-04-17 |
    | "V3"     | Oct   | 2033 | 2033-10-19 |
    | "K6"     | May   | 2036 | 2036-05-21 |

    The input `date_ref` can be in any format that can be converted to 
    numpy.datetime64[D], such as a string, datetime.date, datetime.datetime, or 
    numpy.datetime64. The function enforces the use of numpy.datetime64[D] 
    internally, and ignores any time component in the input date.

    Examples
    --------
    >>> compute_imm_date(
    ...     np.datetime64("2026-01-26", "D"),
    ...     imm_code="H3",
    ... )
    numpy.datetime64('2033-03-16')
    """
    date_ref = _normalize_dt64(date_ref)
    if np.ndim(date_ref) != 0:
        raise ValueError("'date_ref' must be scalar")
    (date_ref,), _ = _normalize_arraylike_1d(date_ref)
    # TODO: Use regex to parse code, same spirit as DateOffset.from_string
    imm_code = imm_code.strip().upper()
    if holidays is None:
        holidays = np.array([])
    (holidays,), _ = _normalize_arraylike_1d(_normalize_dt64(holidays))
    try:
        code_m = list("FGHJKMNQUVXZ").index(imm_code[0])  # Case-insensitive
        code_y = int(imm_code[1])
    except ValueError:
        raise ValueError(f"Invalid IMM code: {imm_code!r}")
    y_s = _dt64_to_year(date_ref)
    y_e = y_s - y_s % 10 + code_y
    m_e = code_m + 1
    new_date = _month_to_third_wednesday(y_e, np.asarray(m_e))
    if new_date < date_ref:
        new_date = _month_to_third_wednesday(y_e + 10, np.asarray(m_e))
    new_date = _roll_date(new_date, holidays=holidays, convention=RollConvention(roll))
    return new_date[0]  # .item() returns datetime.datetime


def _yf_act_fixed(
    start: NDArray[np.datetime64], end: NDArray[np.datetime64], days_in_year: int
) -> NDArray[np.float64]:
    # Wraps ACT/360, ACT/365 Fixed
    diff_days = (end - start).astype(np.int64)
    return diff_days / days_in_year


def _yf_act_act(
    start: NDArray[np.datetime64], end: NDArray[np.datetime64]
) -> NDArray[np.float64]:
    # Follows definition 4.16(b) in 2006 ISDA Definitions
    y_s, y_e = _dt64_to_year(start), _dt64_to_year(end)
    start_eoy, end_soy = _year_to_jan1(y_s + 1), _year_to_jan1(y_e)
    return (
        (start_eoy - start).astype(np.int64) / _days_in_year(y_s)
        + (y_e - y_s - 1)
        + (end - end_soy).astype(np.int64) / _days_in_year(y_e)
    )


def _yf_30_360(
    start: NDArray[np.datetime64], end: NDArray[np.datetime64]
) -> NDArray[np.float64]:
    # Follows definition 4.16(f) in 2006 ISDA Definitions (no EOM)
    y_s, m_s, d_s = _dt64_to_ymd(start)
    y_e, m_e, d_e = _dt64_to_ymd(end)
    d_s[d_s == 31] = 30
    d_e[(d_e == 31) & (d_s == 30)] = 30
    return y_e - y_s + (m_e - m_s) / 12 + (d_e - d_s) / 360


def _wrap_yf_act_360(
    start: NDArray[np.datetime64], end: NDArray[np.datetime64]
) -> NDArray[np.float64]:
    return _yf_act_fixed(start, end, days_in_year=360)


def _wrap_yf_act_365(
    start: NDArray[np.datetime64], end: NDArray[np.datetime64]
) -> NDArray[np.float64]:
    return _yf_act_fixed(start, end, days_in_year=365)


_HANDLERS_YEAR_FRACTION = {
    DayCountConvention.ACT_360: _wrap_yf_act_360,
    DayCountConvention.ACT_365: _wrap_yf_act_365,
    DayCountConvention.ACT_ACT: _yf_act_act,
    DayCountConvention._30_360: _yf_30_360,
}


def year_fraction(
    start: ArrayLike,
    end: ArrayLike,
    day_count: str | DayCountConvention,
) -> float | NDArray[np.float64]:
    """Compute the year fraction (i.e. accrual factor) between two dates.
    
    Parameters
    ----------
    start : array-like of dates
        The start date(s). Can be a single date or an array of dates.
    end : array-like of dates
        The end date(s). Can be a single date or an array of dates; must be 
        broadcastable to the shape of `start`.
    day_count : str or DayCountConvention
        The day-count convention to use. See `DayCountConvention` for details.

    Returns
    -------
    float or numpy.ndarray of float
        The year fraction between the two dates. Coerced to a scalar if both 
        `start` and `end` dates are scalar.

    Notes
    -----
    The input `start` and `end` dates can be in any format that can be converted 
    to numpy.datetime64[D], such as strings, datetime.date, datetime.datetime, or
    numpy.datetime64. The function enforces the use of numpy.datetime64[D]
    internally, and ignores any time components in the input dates.

    Examples
    --------
    >>> year_fraction(
    ...     np.datetime64("2026-01-01", "D"),
    ...     np.datetime64("2026-07-01", "D"),
    ...     day_count=DayCountConvention._30_360,
    ... )
    0.5
    >>> year_fraction(
    ...     "2026-01-01", 
    ...     ["2026-04-01", "2026-07-01"], 
    ...     day_count=DayCountConvention._30_360,
    ... )
    array([0.25, 0.5 ])
    """
    # TODO: Enforce antisymmetry: if start > end, return -year_fraction(end, start)
    start, end = _normalize_dt64(start), _normalize_dt64(end)
    (start, end), is_scalar_input = _normalize_arraylike_1d(start, end)
    day_count = DayCountConvention(day_count)
    handler = _HANDLERS_YEAR_FRACTION[day_count]
    yf = handler(start, end)
    return yf.item() if is_scalar_input else yf
