"""Formulas for converting between discount factors and zero rates."""
import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..helpers import _normalize_arraylike_1d


def _df_to_zero_continuous(
    dfs: NDArray[np.float64], yfs: NDArray[np.float64]
) -> NDArray[np.float64]:
    return -np.log(dfs) / yfs


def _df_to_zero_discrete(
    dfs: NDArray[np.float64],
    yfs: NDArray[np.float64],
    use_simple: bool | NDArray[np.bool_],
) -> NDArray[np.float64]:
    return (dfs ** (-1 / np.where(use_simple, 1, yfs)) - 1) / np.where(
        use_simple, yfs, 1
    )


def _wrap_df_to_zero_simple(
    dfs: NDArray[np.float64], yfs: NDArray[np.float64]
) -> NDArray[np.float64]:
    return _df_to_zero_discrete(dfs, yfs, use_simple=True)


def _wrap_df_to_zero_compounded(
    dfs: NDArray[np.float64], yfs: NDArray[np.float64]
) -> NDArray[np.float64]:
    return _df_to_zero_discrete(dfs, yfs, use_simple=False)


def _wrap_df_to_zero_mixed(
    dfs: NDArray[np.float64], yfs: NDArray[np.float64]
) -> NDArray[np.float64]:
    return _df_to_zero_discrete(dfs, yfs, use_simple=(yfs <= 1))


_HANDLERS_DF = {
    "simple": _wrap_df_to_zero_simple,
    "compounded": _wrap_df_to_zero_compounded,
    "mixed": _wrap_df_to_zero_mixed,
    "continuous": _df_to_zero_continuous,
}


def df_to_zero(
    df: ArrayLike, yf: ArrayLike, method: str = "mixed"
) -> float | NDArray[np.float64]:
    """Convert discount factors into zero-coupon rates.
    
    Parameters
    ----------
    df : array-like of float
        The discount factor(s). Can be a single value or an array of values.
    yf : array-like of float
        The year fraction(s) (i.e. accrual factor(s)) corresponding to the 
        discount factor(s). Can be a single value or an array of values; must be 
        broadcastable to the shape of `df`.
    method : {"simple", "compounded", "mixed", "continuous"}, default="mixed"
        The compounding method to use for the conversion. See 'Notes' for details.

    Returns
    -------
    float or numpy.ndarray of float
        The resulting zero-coupon rate(s). Coerced to a scalar if both `df` and 
        `yf` are scalar.

    Notes
    -----
    The supported compounding methods are:
    - "simple": :math:`D(t) = 1/(1 + {yf}(t) r(t))`
    - "compounded": :math:`D(t) = 1/(1 + r(t))^{{yf}(t)}`
    - "mixed": "simple" if :math:`{yf}(t) < 1`, "compounded" otherwise
    - "continuous": :math:`D(t) = exp(-{yf}(t) r(t))`
    where :math:`{yf}(t)` is the prevailing year fraction.
    """
    (df, yf), is_scalar_input = _normalize_arraylike_1d(df, yf)
    try:
        handler = _HANDLERS_DF[method]
    except KeyError:
        raise ValueError(f"'method' must be one of {list(_HANDLERS_DF)}")
    rate = handler(df, yf)
    return rate.item() if is_scalar_input else rate


def _zero_to_df_continuous(
    rates: NDArray[np.float64], yfs: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.exp(-rates * yfs)


def _zero_to_df_discrete(
    rates: NDArray[np.float64],
    yfs: NDArray[np.float64],
    use_simple: bool | NDArray[np.bool_],
) -> NDArray[np.float64]:
    return (1 + np.where(use_simple, yfs, 1) * rates) ** -np.where(use_simple, 1, yfs)


def _wrap_zero_to_df_simple(
    rates: NDArray[np.float64], yfs: NDArray[np.float64]
) -> NDArray[np.float64]:
    return _zero_to_df_discrete(rates, yfs, use_simple=True)


def _wrap_zero_to_df_compounded(
    rates: NDArray[np.float64], yfs: NDArray[np.float64]
) -> NDArray[np.float64]:
    return _zero_to_df_discrete(rates, yfs, use_simple=False)


def _wrap_zero_to_df_mixed(
    rates: NDArray[np.float64], yfs: NDArray[np.float64]
) -> NDArray[np.float64]:
    return _zero_to_df_discrete(rates, yfs, use_simple=(yfs <= 1))


_HANDLERS_ZERO = {
    "simple": _wrap_zero_to_df_simple,
    "compounded": _wrap_zero_to_df_compounded,
    "mixed": _wrap_zero_to_df_mixed,
    "continuous": _zero_to_df_continuous,
}


def zero_to_df(
    rate: ArrayLike, yf: ArrayLike, method: str = "mixed"
) -> float | NDArray[np.float64]:
    """Convert zero-coupon rates into discount factors.
    
    Parameters
    ----------
    rate : array-like of float
        The zero-coupon rate(s). Can be a single value or an array of values.
    yf : array-like of float
        The year fraction(s) (i.e. accrual factor(s)) corresponding to the zero
        rate(s). Can be a single value or an array of values; must be broadcastable
        to the shape of `rate`.
    method : {"simple", "compounded", "mixed", "continuous"}, default="mixed"
        The compounding method to use for the conversion. See 'Notes' for details.
    
    Returns
    -------
    float or numpy.ndarray of float
        The resulting discount factor(s). Coerced to a scalar if both `rate` and 
        `yf` are scalar.

    Notes
    -----
    The supported compounding methods are:
    - "simple": :math:`D(t) = 1/(1 + {yf}(t) r(t))`
    - "compounded": :math:`D(t) = 1/(1 + r(t))^{{yf}(t)}`
    - "mixed": "simple" if :math:`{yf}(t) < 1`, "compounded" otherwise
    - "continuous": :math:`D(t) = exp(-{yf}(t) r(t))`
    where :math:`{yf}(t)` is the prevailing year fraction.
    """
    (rate, yf), is_scalar_input = _normalize_arraylike_1d(rate, yf)
    try:
        handler = _HANDLERS_ZERO[method]
    except KeyError:
        raise ValueError(f"'method' must be one of {list(_HANDLERS_ZERO)}")
    df = handler(rate, yf)
    return df.item() if is_scalar_input else df
