"""Interest rate curve models and bootstrapping algorithms.

This module defines the `InterestRateCurve` class, which is the main interface 
for fitting and using interest rate curves. It also (privately) defines the 
supported bootstrapping methods.

Notes
-----
The InterestRateCurve.fit method implements the bootstrapping algorithm at the
highest level. Internally, it relies on:
- `_solve_lambdas`, which solves for the shape parameters (lambdas) by calling 
    `scipy.root` on the `_objac` function.
- `_objac`, which computes the objective function and its Jacobian, based on the 
    specified `_predict_rt_*` and `_lambda_n_*` functions.
- `_lambda_n_*`, which computes the last lambda parameter based on the other 
    lambdas. This pins down the extrapolation scheme.
- `_predict_rt_*`, which computes log-discount factors and the corresponding
    Jacobian matrix, given the lambda parameters.
Interpolation methods are defined by a combination of `_lambda_n_*` and 
`_predict_rt_*` functions. See the `_METHODS_LAMBDA_N` and `_METHODS_RT` mapping 
tables for details.
"""
from __future__ import annotations
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import root

from . import dateutils
from .utils import conversions
from .marketdata import Quote, ZeroQuote, SwapQuote
from .helpers import _normalize_arraylike_1d, _normalize_dt64


def _lambda_n_linz(lambdas: NDArray[np.float64]) -> float:
    # Compute lambda_N for linear-zero (continuous) method
    return -lambdas[1:].sum()


def _lambda_n_smooth(lambdas: NDArray[np.float64], ts: NDArray[np.int64]) -> float:
    # Compute lambda_N for smooth-forward method
    return -(lambdas[1:] * ts[1:-1]).sum() / ts[-1]


def _wrap_lambda_n_linz(lambdas: NDArray[np.float64], ts: NDArray[np.int64]) -> float:
    return _lambda_n_linz(lambdas)


def _always_zero(lambdas: NDArray[np.float64], ts: NDArray[np.int64]) -> float:
    return 0


_METHODS_LAMBDA_N = {
    "linear_zero": _wrap_lambda_n_linz,
    "step_forward": _always_zero,  # Constant-forward extrapolation
    "smooth_forward": _lambda_n_smooth,
}


def _predict_rt_linz(
    at_t: NDArray[np.int64],
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    jacobian: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.int64]]:
    # 'at_t' are the points at which to interpolate, of shape (M,)
    # 'lambdas' and 'ts' should be indexed on {0, 1, ..., N} with ts[0] = 0
    # Returns:
    #   rt: Shape (M,)
    #   jac: Shape (M, N)
    _x: NDArray[np.int64] = (  # Shape (M, N)
        np.maximum(at_t.reshape(-1, 1) - ts[1:], 0) * at_t.reshape(-1, 1)
    )
    rt = lambdas[0] * at_t + (lambdas[1:] * _x).sum(axis=1)
    if not jacobian:
        return rt
    jac = _x[:, :-1] - _x[:, -1:]  # Shape (M, N-1)
    jac = np.concatenate([at_t.reshape(-1, 1), jac], axis=1)  # Shape (M, N)
    return rt, jac


def _predict_rt_step(
    at_t: NDArray[np.int64],
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    jacobian: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.int64]]:
    # 'at_t' are the points at which to interpolate, of shape (M,)
    # 'lambdas' and 'ts' should be indexed on {0, 1, ..., N} with ts[0] = 0
    # Returns:
    #   rt: Shape (M,)
    #   jac: Shape (M, N)
    _x: NDArray[np.int64] = np.maximum(at_t.reshape(-1, 1) - ts, 0)  # Shape (M, N+1)
    rt = (lambdas * _x).sum(axis=1)
    if not jacobian:
        return rt
    return rt, _x[:, :-1]


def _predict_rt_smooth(
    at_t: NDArray[np.int64],
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    jacobian: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    # 'at_t' are the points at which to interpolate, of shape (M,)
    # 'lambdas' and 'ts' should be indexed on {0, 1, ..., N} with ts[0] = 0
    # Returns:
    #   rt: Shape (M,)
    #   jac: Shape (M, N)
    _t3 = at_t**3
    _x3: NDArray[np.int64] = (  # Shape (M, N)
        np.maximum(at_t.reshape(-1, 1) - ts[1:], 0) ** 3
    )
    rt = lambdas[0] * at_t + 1 / 6 * (
        (lambdas[1:] * _x3).sum(axis=1) - lambdas[1:].sum() * _t3
    )
    if not jacobian:
        return rt
    jac: NDArray[np.float64] = (  # Shape (M, N-1)
        1/6 * (_x3[:, :-1] + (ts[1:-1] / ts[-1] - 1) * _t3.reshape(-1, 1))
    )
    jac = np.concatenate(  # Shape (M, N)
        [at_t.reshape(-1, 1).astype(np.float64), jac], axis=1
    )
    return rt, jac


_METHODS_RT = {
    "linear_zero": _predict_rt_linz,
    "step_forward": _predict_rt_step,
    "smooth_forward": _predict_rt_smooth,
}


def _objac_zero(
    quote: ZeroQuote,
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    func_rt: Callable,
) -> tuple[float, NDArray[np.number]]:
    """Computes solver objective and its Jacobian for a zero-coupon quote."""
    # `lambdas` includes lambda_0 to lambda_N (included)
    # `ts` includes T_0 = 0 to T_N
    # Should be used for both cash and forward rates (e.g. deposits, FRAs)
    # Valid for both single- and dual-curve methodologies
    # Accounts for spot lag by using spot-based DFs i.e. D(t0, Tk)
    # TODO: Use 'mixed' conversion to df here?
    df = 1 / (1 + quote.year_fraction() * quote.rate)  # Forward DF = D(t0, T)
    t_fm = (
        np.array([quote.date_fix, quote.date_mat]) - quote.date_ref
    ).astype(int)
    pred_rt, jac_rt = func_rt(  # jac has shape (2, M)
        t_fm, lambdas=lambdas, ts=ts, jacobian=True
    )
    obj = pred_rt[1] - pred_rt[0] + np.log(df)  # Accounts for spot lag through date_fix
    jac = jac_rt[1, :] - jac_rt[0, :]  # Squeezed to (N,)
    return obj, jac


def _objac_swap_single(
    quote: SwapQuote,
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    func_rt: Callable,
) -> tuple[float, NDArray[np.float64]]:
    """Computes solver objective and its Jacobian for a single-curve swap quote."""
    # `lambdas` includes lambda_0 to lambda_N (included)
    # `ts` includes T_0 = 0 to T_N
    # Uses fixed leg to extract implied discount factors
    # Accounts for spot lag by using spot-based DFs i.e. D(t0, Tk)
    yfs = quote.year_fraction()
    leg_ts = (  # Includes spot t
        np.insert(quote.dates_fixed, 0, quote.date_spot) 
        - quote.date_ref
    ).astype(int)
    pred_rt, jac_rt = func_rt(  # jac has shape (T+1, N)
        leg_ts, lambdas=lambdas, ts=ts, jacobian=True
    )
    pred_dfs = np.exp(pred_rt[0] - pred_rt[1:])  # Account for spot lag
    implied_df = (  # Last DF = D(t0, Ti)
        1 - quote.rate * (yfs * pred_dfs)[:-1].sum()
    ) / (1 + yfs[-1] * quote.rate)
    obj = pred_dfs[-1] - implied_df
    jac_rt = jac_rt[1:] - jac_rt[0]  # Account for spot lag
    jac_pred_dfs = -pred_dfs.reshape(-1, 1) * jac_rt  # Shape (T, N)
    jac = (  # Squeezed to (N,)
        jac_pred_dfs[-1, :]
        + quote.rate
        / (1 + yfs[-1] * quote.rate)
        * (yfs.reshape(-1, 1) * jac_pred_dfs)[:-1, :].sum(axis=0)
    )
    return obj, jac


def _objac_swap_dual(
    quote: SwapQuote,
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    func_rt: Callable,
    curve_ois: InterestRateCurve,
) -> tuple[float, NDArray[np.float64]]:
    """Computes solver objective and its Jacobian for a dual-curve swap quote."""
    # `lambdas` includes lambda_0 to lambda_N (included)
    # `ts` includes T_0 = 0 to T_N
    # Uses floating leg and fixed-leg PV to extract implied forward rates
    # Accounts for spot lag by using spot-based DFs i.e. D(t0, Tk)
    yfs = quote.year_fraction(float_leg=True)
    leg_ts = (  # Includes spot t
        np.insert(quote.dates_float, 0, quote.date_spot) 
        - quote.date_ref
    ).astype(int)
    ois_dfs = curve_ois._predict_df_from_t(leg_ts)
    ois_dfs = ois_dfs[1:] / ois_dfs[0]  # Account for spot lag
    ois_ydfs = ois_dfs * yfs
    pv_fixed_leg = quote.rate * ois_ydfs.sum()  # Notional excluded
    pred_rt, jac_rt = func_rt(  # jac has shape (T+1, N)
        leg_ts, lambdas=lambdas, ts=ts, jacobian=True
    )
    pred_fwds = (np.exp(pred_rt[1:] - pred_rt[:-1]) - 1) / yfs
    implied_fwd = (  # Last forward = F(t0, T-1, T)
        (pv_fixed_leg - (ois_ydfs * pred_fwds)[:-1].sum()) 
        / ois_ydfs[-1]
    )
    obj = pred_fwds[-1] - implied_fwd
    jac_pred_fwds = (  # Shape (T, N)
        (pred_fwds + 1 / yfs).reshape(-1, 1) 
        * (jac_rt[1:, :] - jac_rt[:-1, :])
    )
    jac = (  # Squeezed to (N,)
        jac_pred_fwds[-1, :]
        + (ois_ydfs.reshape(-1, 1) * jac_pred_fwds)[:-1, :].sum(axis=0)
        / ois_ydfs[-1]
    )
    return obj, jac


def _wrap_objac_zero(
    quote: ZeroQuote,
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    func_rt: Callable,
    curve_ois: InterestRateCurve,
) -> tuple[float, NDArray[np.number]]:
    return _objac_zero(quote, lambdas=lambdas, ts=ts, func_rt=func_rt)


def _wrap_objac_swap_single(
    quote: SwapQuote,
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    func_rt: Callable,
    curve_ois: InterestRateCurve,
) -> tuple[float, NDArray[np.float64]]:
    return _objac_swap_single(quote, lambdas=lambdas, ts=ts, func_rt=func_rt)


_HANDLERS_OBJAC = {  # Key is (type(quote), (ois_curve is not None))
    (ZeroQuote, False): _wrap_objac_zero,
    (ZeroQuote, True): _wrap_objac_zero,
    (SwapQuote, False): _wrap_objac_swap_single,
    (SwapQuote, True): _objac_swap_dual,
}


def _objac(
    lambdas: NDArray[np.float64],
    ts: NDArray[np.int64],
    data: Iterable[Quote],
    func_rt: Callable,
    func_lambda_n: Callable,
    curve_ois: InterestRateCurve | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute optimization objective (N,) and Jacobian (N, N) quote-by-quote."""
    # `lambdas` includes lambda_0 to lambda_{N-1} (exclude lambda_N)
    # `ts` includes T_0 = 0 to T_N
    # `func_rt` returns rt and its Jacobian, given `lambdas` and `ts`
    # `func_lambda_n` computes lambda_N using lambda_0 to lambda_{N-1}
    # Accounts for spot lag by using spot-based DFs i.e. D(t0, Tk)
    lambdas = np.append(lambdas, func_lambda_n(lambdas, ts))  # Add lambda_N
    has_ois = curve_ois is not None
    tmp = []
    for i, quote in enumerate(data):
        try:
            func_objac = _HANDLERS_OBJAC[(type(quote), has_ois)]
        except KeyError:
            raise TypeError(
                f"Invalid 'data' element type at position {i}: "
                f"expected {Quote.__name__}, got {type(quote).__name__}"
            )
        tmp.append(func_objac(quote, lambdas, ts, func_rt, curve_ois))
    obj, jac = list(zip(*tmp))
    obj = np.array(obj)  # Shape (N,)
    jac = np.array(jac)  # Shape (N, N)
    return obj, jac


def _solve_lambdas(
    data: Iterable[Quote],
    shape_t: NDArray[np.int64],
    func_rt: Callable,
    func_lambda_n: Callable,
    curve_ois: InterestRateCurve | None = None,
    guess: NDArray[np.float64] | None = None,  # Omit lambda_N
) -> NDArray[np.float64]:
    """Solve for the N+1 lambdas that replicate the provided N quotes exactly."""
    # `func_rt` and `func_lambda_n` embed the interpolation method
    # `guess` is not needed in most cases
    # Returns the fitted lambda_0 to lambda_N (included)
    partial_objac = partial(
        _objac,
        ts=shape_t,
        data=data,
        func_rt=func_rt,
        func_lambda_n=func_lambda_n,
        curve_ois=curve_ois,
    )
    if guess is None:
        guess = np.zeros(shape_t.size - 1)  # Omit lambda_N
    sol = root(partial_objac, jac=True, x0=guess, method="hybr")
    if not sol.success:
        warn(f"Solver did not converge ({sol.message})", stacklevel=2)
    return np.append(sol.x, func_lambda_n(sol.x, shape_t))  # Add lambda_N


class InterestRateCurve:
    """An interest rate curve model.

    An interest rate curve represents discount factors and zero-coupon rates as
    a function of time (or maturity). This class implements any such curve as an
    interpolation function applied over a set of time nodes (or pillars), so that
    any discount factor can be interpolated from the nearby pillars. Both the
    pillar locations and the corresponding shape parameters are set when fitting
    the curve to market data.

    Parameters
    ----------
    method : {"linear_zero", "step_forward", "smooth_forward"}
        The interpolation method to use. See 'Notes' for details.

    Attributes
    ----------
    date_ref : numpy.datetime64[D]
        The reference date of the curve. Set during fitting.
    shape_t : numpy.ndarray of int
        The pillar locations, expressed in calendar days past the reference
        date. Set during fitting; of same shape as `shape_coef`.
    shape_coef : numpy.ndarray of float
        The shape parameters (lambdas). Set during fitting.

    Methods
    -------
    fit(data, shape_dates=None, curve_ois=None)
        Fit the curve to market data.
    predict_df(at)
        Predict discount factor(s) at the specified date(s).
    predict_zero(at, conversion, day_count)
        Predict zero-coupon rate(s) at the specified date(s), using the given
        conversion method and day-count convention.

    Notes
    -----
    This class internally represents an interest rate curve as an interpolator
    over log-discount factors, parametrized by a set of pillar (time nodes) and
    corresponding shape parameters (lambdas). Mathematically:
    .. math:: \\varphi(t | T_0, ..., T_N, \\lambda_0, ..., \\lambda_N) = r(t)t
    where :math:`r(t)` is the continuous zero-coupon rate for time :math:`t`,
    :math:`T_0, ..., T_N` are the pillar locations (with :math:`T_0 = 0`), and
    :math:`\\lambda_0, ..., \\lambda_N` are the parameters that determine the
    curve shape. The specific functional form of :math:`\\varphi` depends on the
    chosen interpolation method:
    - 'linear_zero': Linear interpolation on :math:`r(t)`, with constant-forward
        extrapolation on the left, and constant-zero extrapolation on the right.
    - 'step_forward': Linear interpolation on :math:`r(t)t`, with constant-forward
        extrapolation on both sides.
    - 'smooth_forward': Cubic interpolation on :math:`r(t)t`, with constant-forward
        extrapolation on both sides.
    Such a curve has :math:`N` free parameters :math:`\\lambda_0, ..., \\lambda_{N-1}`, 
    which can be set to reproduce :math:`N` market quotes exactly. The value
    of the last parameter :math:`\\lambda_N` is pinned down by the extrapolation
    scheme, and is computed as a function of the other parameters.

    This class supports both single-curve and dual-curve methodologies. In the
    single-curve approach, the same curve is used for both discounting and forward
    rate interpolation. In the dual-curve approach, a separate OIS curve is used
    for discounting. The dual-curve approach can be implemented by passing a
    (fitted) OIS curve to the 'fit' method.
    """

    def __init__(self, method: str) -> None:
        """Initialize the curve instance with a given interpolation method.

        Parameters
        ----------
        method : {"linear_zero", "step_forward", "smooth_forward"}
            The interpolation method to use.
        
        Raises
        ------
        ValueError
            If the specified method is not valid.
        """
        self.method = method
        try:
            self._func_rt = _METHODS_RT[self.method]
            self._func_lambda_n = _METHODS_LAMBDA_N[self.method]
        except KeyError:
            raise ValueError(f"'method' must be one of {list(_METHODS_RT)}")

        # Attributes set during fit()
        self.date_ref: np.datetime64 | None = None
        self.shape_t: NDArray[np.int64] | None = None  # In calendar days from date_ref
        self.shape_coef: NDArray[np.float64] | None = None

    def fit(
        self,
        data: Sequence[Quote],
        shape_dates: ArrayLike | None = None,
        curve_ois: InterestRateCurve | None = None,
    ) -> None:
        """Fit the curve to market data.

        Parameters
        ----------
        data : sequence of Quote
            The market data to fit the curve to. Must be a sequence of `Quote` 
            objects (e.g. `ZeroQuote`, `SwapQuote`).
        shape_dates : array-like of dates, optional
            The pillar locations as dates. If None, the maturity dates of the 
            quotes in `data` will be used. Must have the same length as 
            `data` if provided.
        curve_ois : InterestRateCurve, optional
            An OIS curve to use for discounting in the dual-curve approach. If 
            None, the single-curve approach will be used.

        Raises
        ------
        ValueError
            If `shape_dates` contains duplicate elements, or if `data` and 
            `shape_dates` have different lengths, or if the elements of `data` 
            do not all have the same reference date.
        TypeError
            If any element in `data` is not a Quote object.
        """
        # Validate shape_dates
        if shape_dates is None:
            shape_dates = np.array([quote.date_mat for quote in data])
        shape_dates = np.sort(_normalize_dt64(shape_dates))
        if len(np.unique(shape_dates)) != len(shape_dates):
            # Duplicate pillars will make the curve unsolvable
            raise ValueError("'shape_dates' contains duplicate elements")
        if len(shape_dates) != len(data):
            raise ValueError(
                f"'data' and 'shape_dates' must have the same length: "
                f"len(data)={len(data)}, len(shape_dates)={len(shape_dates)}"
            )
        # Set reference date
        if len({quote.date_ref for quote in data}) != 1:
            raise ValueError("All elements of 'data' must have the same 'date_ref'")
        self.date_ref = data[0].date_ref
        # Convert shape_dates to shape_t 
        self.shape_t = np.insert(shape_dates - self.date_ref, 0, 0).astype(int)  # Diff in days
        # Fit curve
        self.shape_coef = _solve_lambdas(
            shape_t=self.shape_t,
            data=data,
            func_rt=self._func_rt,
            func_lambda_n=self._func_lambda_n,
            curve_ois=curve_ois,
            guess=None,
        )

    def _check_is_fitted(self) -> None:
        """Raise an error if the curve has not been fitted yet."""
        if any(attr is None for attr in (self.date_ref, self.shape_coef, self.shape_t)):
            raise RuntimeError("Model must be fitted first")

    def _predict_df_from_t(self, at_t: NDArray[np.int64]) -> np.ndarray:
        """Predict discount factor(s) at the specified internal time(s).
        
        Parameters
        ----------
        at_t : numpy.ndarray of int
            The time(s) at which to predict the discount factor(s), expressed in 
            calendar days past the reference date.
        
        Returns
        -------
        numpy.ndarray of float
            The predicted discount factor(s) at the specified time(s).
        """
        self._check_is_fitted()
        pred_rt = self._func_rt(
            at_t=at_t, lambdas=self.shape_coef, ts=self.shape_t
        )
        return np.exp(-pred_rt)

    def predict_df(self, at: ArrayLike) -> np.ndarray:
        """Predict discount factor(s) at the specified date(s).
        
        Parameters
        ----------
        at : array-like of dates
            The date(s) at which to predict the discount factor(s). Can be a 
            single date or an array of dates.
        
        Returns
        -------
        float or numpy.ndarray of float
            The predicted discount factor(s) at the specified date(s). Coerced
            to a scalar if `at` is scalar.
        """
        self._check_is_fitted()
        (at,), is_scalar_input = _normalize_arraylike_1d(_normalize_dt64(at))
        at_t = (at - self.date_ref).astype(int)
        df = self._predict_df_from_t(at_t)
        return df.item() if is_scalar_input else df

    def predict_zero(
        self,
        at: ArrayLike,
        conversion: str,
        day_count: str | dateutils.DayCountConvention,
    ) -> float | NDArray[np.float64]:
        """Predict zero-coupon rate(s) at the specified date(s).
        
        Parameters
        ----------
        at : array-like of dates
            The date(s) at which to predict the zero-coupon rate(s). Can be a 
            single date or an array of dates.
        conversion : {"simple", "compounded", "mixed", "continuous"}
            The compounding method to use for converting discount factors into 
            zero-coupon rates. See 'Notes' for details.
        day_count : str or dateutils.DayCountConvention
            The day-count convention to use for computing year fractions. See
            `DayCountConvention` for details.
        
        Returns
        -------
        float or numpy.ndarray of float
            The predicted zero-coupon rate(s) at the specified date(s). Coerced
            to a scalar if `at` is scalar.

        Notes
        -----
        The supported compounding methods are:
        - "simple": :math:`D(t) = 1/(1 + {yf}(t) r(t))`
        - "compounded": :math:`D(t) = 1/(1 + r(t))^{{yf}(t)}`
        - "mixed": "simple" if :math:`{yf}(t) < 1`, "compounded" otherwise
        - "continuous": :math:`D(t) = exp(-{yf}(t) r(t))`
        where :math:`{yf}(t)` is the prevailing year fraction.
        """
        self._check_is_fitted()
        df = self.predict_df(at)
        yf = dateutils.year_fraction(self.date_ref, at, day_count=day_count) # pyright: ignore[reportArgumentType]
        return conversions.df_to_zero(df, yf, method=conversion)
