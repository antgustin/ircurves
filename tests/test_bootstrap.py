"""Tests for the bootstrap module."""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ircurves import (
    ZeroQuote,
    InterestRateCurve,
    DayCountConvention,
    year_fraction,
)

_CURVE_METHODS = ["step_forward", "linear_zero", "smooth_forward"]
_DEFAULT_CURVE_METHOD = _CURVE_METHODS[0]
_DEFAULT_CONVERSION = "simple"
_DEFAULT_DAY_COUNT = DayCountConvention.ACT_360


@pytest.fixture
def zero_quotes() -> list[ZeroQuote]:
    """A list of positive zero-coupon quotes at different maturities."""
    date_spot = np.datetime64("2026-01-22", "D")  # Thursday
    quotes = []
    for days, rate in zip([90, 180, 360], [0.010, 0.011, 0.012]):
        quotes.append(
            ZeroQuote(
                rate=rate,
                date_ref=date_spot - 2,
                date_spot=date_spot,
                date_fix=date_spot,
                date_mat=date_spot + days,
                day_count=_DEFAULT_DAY_COUNT,
            )
        )
    return quotes


class TestInterestRateCurveInit:
    """Test InterestRateCurve initialization."""

    @pytest.mark.parametrize("method", _CURVE_METHODS)
    def test_method(self, method):
        """Test supported methods."""
        curve = InterestRateCurve(method=method)
        assert curve.method == method

    def test_invalid_method(self):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="'method' must be one of"):
            InterestRateCurve(method="invalid_method")

    def test_attribute_defaults(self):
        """Test default attributes."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        assert curve.date_ref is None
        assert curve.shape_t is None
        assert curve.shape_coef is None


class TestInterestRateCurveFit:
    """Test InterestRateCurve.fit() method."""

    @pytest.mark.parametrize("method", _CURVE_METHODS)
    def test_set_attributes(self, method, zero_quotes):
        """Test attributes set during fit."""
        curve = InterestRateCurve(method=method)
        curve.fit(zero_quotes)

        # Check attributes have been set
        assert curve.date_ref is not None
        assert curve.shape_t is not None
        assert curve.shape_coef is not None

        # Check types
        assert isinstance(curve.date_ref, np.datetime64)
        assert isinstance(curve.shape_t, np.ndarray)
        assert isinstance(curve.shape_coef, np.ndarray)
        assert curve.shape_t.dtype == np.int64
        assert curve.shape_coef.dtype == np.float64

        # Check lengths and properties
        assert len(curve.shape_t) == len(zero_quotes) + 1
        assert len(curve.shape_t) == len(curve.shape_coef)
        assert curve.shape_t[0] == 0

    def test_custom_shape_dates(self, zero_quotes):
        """Test explicitly provided shape dates."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        dates = np.array(
            [quote.date_mat for quote in zero_quotes],
            dtype="datetime64[D]",
        )
        shape_dates = dates.astype(str).tolist()[::-1]  # Unordered strings
        curve.fit(zero_quotes, shape_dates=shape_dates)
        assert isinstance(curve.shape_t, np.ndarray)
        assert curve.shape_t[0] == 0
        assert np.all(curve.shape_t[1:] == (dates - curve.date_ref).astype(int))

    def test_mismatched_shape_dates(self, zero_quotes):
        """Test that mismatched data and shape_dates lengths raise ValueError."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        shape_dates = np.array(["2026-06-01"], dtype="datetime64[D]")
        with pytest.raises(ValueError, match="must have the same length"):
            curve.fit(zero_quotes, shape_dates=shape_dates)

    def test_duplicate_shape_dates(self, zero_quotes):
        """Test that duplicate shape dates raise ValueError."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        shape_dates = [zero_quotes[0].date_mat] * len(zero_quotes)
        with pytest.raises(ValueError, match="duplicate elements"):
            curve.fit(zero_quotes, shape_dates=shape_dates)

    def test_multiple_reference_dates(self, zero_quotes):
        """Test that a non-unique reference date raises ValueError."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        zero_quotes[0].date_ref += np.timedelta64(1, "D")
        with pytest.raises(ValueError, match="same 'date_ref'"):
            curve.fit(zero_quotes)


class TestInterestRateCurvePredict:
    """Test InterestRateCurve prediction methods."""

    def test_predict_df_before_fit(self):
        """Test that predict_df raises RuntimeError if curve not fitted."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        with pytest.raises(RuntimeError, match="must be fitted first"):
            curve.predict_df(np.datetime64("2026-06-01", "D"))

    def test_predict_zero_before_fit(self):
        """Test that predict_zero raises RuntimeError if curve not fitted."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        with pytest.raises(RuntimeError, match="must be fitted first"):
            curve.predict_zero(
                np.datetime64("2026-06-01", "D"),
                conversion=_DEFAULT_CONVERSION,
                day_count=_DEFAULT_DAY_COUNT,
            )

    @pytest.mark.parametrize("method", _CURVE_METHODS)
    def test_predict_df_array(self, method, zero_quotes):
        """Test predict_df with array of date inputs."""
        curve = InterestRateCurve(method=method)
        curve.fit(zero_quotes)
        dates = np.array(
            [quote.date_mat for quote in zero_quotes],
            dtype="datetime64[D]",
        )
        result = curve.predict_df(dates)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64
        assert result.shape == dates.shape

    def test_predict_df_scalar(self, zero_quotes):
        """Test predict_df with scalar date input."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        curve.fit(zero_quotes)
        result = curve.predict_df(zero_quotes[0].date_mat)
        assert isinstance(result, float)

    def test_predict_df_across_formats(self, zero_quotes):
        """Test predict_df with different date input formats."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        curve.fit(zero_quotes)
        date: np.datetime64 = zero_quotes[0].date_mat
        df = curve.predict_df(date)
        for date_input in [
            date.astype(str),
            date.astype("datetime64[ns]"),
            date.item(),  # datetime.datetime
        ]:
            assert curve.predict_df(date_input) == df

    @pytest.mark.parametrize("method", _CURVE_METHODS)
    def test_predict_zero_array(self, method, zero_quotes):
        """Test predict_zero with array of date inputs."""
        curve = InterestRateCurve(method=method)
        curve.fit(zero_quotes)
        dates = np.array(
            [quote.date_mat for quote in zero_quotes],
            dtype="datetime64[D]",
        )
        result = curve.predict_zero(
            dates,
            conversion=_DEFAULT_CONVERSION,
            day_count=_DEFAULT_DAY_COUNT,
        )
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64
        assert result.shape == dates.shape

    def test_predict_zero_scalar(self, zero_quotes):
        """Test predict_zero with scalar date input."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        curve.fit(zero_quotes)
        result = curve.predict_zero(
            zero_quotes[0].date_mat,
            conversion=_DEFAULT_CONVERSION,
            day_count=_DEFAULT_DAY_COUNT,
        )
        assert isinstance(result, float)

    def test_predict_zero_across_formats(self, zero_quotes):
        """Test predict_zero with different date input formats."""
        curve = InterestRateCurve(method=_DEFAULT_CURVE_METHOD)
        curve.fit(zero_quotes)
        date: np.datetime64 = zero_quotes[0].date_mat
        kwargs: dict[str, Any] = dict(
            conversion=_DEFAULT_CONVERSION,
            day_count=_DEFAULT_DAY_COUNT,
        )
        rate = curve.predict_zero(date, **kwargs)
        for date_input in [
            date.astype(str),
            date.astype("datetime64[ns]"),
            date.item(),  # datetime.datetime
        ]:
            assert curve.predict_zero(date_input, **kwargs) == rate


class TestInterestRateCurveConsistency:
    """Test consistency of different curve methods."""

    # TODO: Test equivalence between zero quotes and single-payment swap quotes
    # TODO: Test that extrapolated zero rate tends to a constant
    # TODO: Test that fully-flat curve produces constant rates

    @pytest.mark.parametrize("method", _CURVE_METHODS)
    def test_unit_df_at_reference_date(self, method, zero_quotes):
        """Test that a fitted curve predicts a unit discount factor at date_ref."""
        curve = InterestRateCurve(method=method)
        curve.fit(zero_quotes)
        assert curve.predict_df(curve.date_ref) == 1  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize("method", _CURVE_METHODS)
    def test_reproduce_input_zero_quotes(self, method, zero_quotes):
        """Test that a fitted curve reproduces input zero quotes."""
        curve = InterestRateCurve(method=method)
        curve.fit(zero_quotes)
        for quote in zero_quotes:
            fix, mat = quote.date_fix, quote.date_mat  # For convenience
            df = curve.predict_df(mat) / curve.predict_df(fix)  # Accounts for spot lag
            yf = year_fraction(fix, mat, day_count=quote.day_count)
            result = (1/df - 1) / yf
            assert result == pytest.approx(quote.rate, abs=1e-8)

    def test_zero_rates_across_methods(self, zero_quotes):
        """Test that all methods produce similar predictions between pillars."""
        shape_dates = np.array(
            [quote.date_mat for quote in zero_quotes],
            dtype="datetime64[D]",
        )
        dates = np.arange(shape_dates[0], shape_dates[-1])  # Step is 1 day
        rates = {}
        for method in _CURVE_METHODS:
            curve = InterestRateCurve(method=method)
            curve.fit(zero_quotes, shape_dates=shape_dates)
            rates[method] = curve.predict_zero(
                dates,
                conversion=_DEFAULT_CONVERSION,
                day_count=_DEFAULT_DAY_COUNT,
            )
        for r in rates.values():
            assert_allclose(r, rates[_DEFAULT_CURVE_METHOD], atol=5e-4)  # 5 bps
