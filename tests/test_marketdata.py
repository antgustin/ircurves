"""Tests for the marketdata module."""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from ircurves import (
    Quote,
    ZeroQuote,
    SwapQuote,
    get_calendar,
    DayCountConvention,
    DateOffset,
    DateUnit,
    RollConvention,
    year_fraction,
)

_DEFAULT_DATE_REF = np.datetime64("2026-01-20", "D")
_DEFAULT_DAY_COUNT = DayCountConvention.ACT_360
_DEFAULT_RATE = 0.01  # 1%


def _default_kwargs_zero_quote() -> dict[str, Any]:
    """Helper function to generate default kwargs for ZeroQuote."""
    date_spot = _DEFAULT_DATE_REF + 2
    return dict(
        rate=_DEFAULT_RATE,
        date_ref=_DEFAULT_DATE_REF,
        date_spot=date_spot,
        date_fix=date_spot,
        date_mat=date_spot + 180,
        day_count=_DEFAULT_DAY_COUNT,
    )


@pytest.fixture
def simple_zero_quote() -> ZeroQuote:
    """A simple (spot) zero-coupon quote."""
    kwargs = _default_kwargs_zero_quote()
    return ZeroQuote(**kwargs)


@pytest.fixture
def forward_zero_quote() -> ZeroQuote:
    """A forward zero-coupon quote."""
    date_spot = _DEFAULT_DATE_REF + 2
    return ZeroQuote(
        rate=_DEFAULT_RATE,
        date_ref=_DEFAULT_DATE_REF,
        date_spot=date_spot,
        date_fix=date_spot + 180,
        date_mat=date_spot + 360,
        day_count=_DEFAULT_DAY_COUNT,
    )


def _default_kwargs_swap_quote() -> dict[str, Any]:
    """Helper function to generate default kwargs for SwapQuote."""
    date_spot = _DEFAULT_DATE_REF + 2
    return dict(
        rate=_DEFAULT_RATE,
        date_ref=_DEFAULT_DATE_REF,
        date_spot=date_spot,
        dates_fixed=date_spot + 365 * np.arange(1, 4),
        dates_float=date_spot + 365 * np.arange(1, 4),
        day_count_fixed=_DEFAULT_DAY_COUNT,
    )


@pytest.fixture
def simple_swap_quote() -> SwapQuote:
    """An interest rate swap quote with identical legs."""
    kwargs = _default_kwargs_swap_quote()
    for k in ("day_count_float", "dates_float"):
        if k in kwargs:
            kwargs.pop(k)  # Do not specify floating leg
    return SwapQuote(**kwargs)


@pytest.fixture
def complex_swap_quote() -> SwapQuote:
    """An interest rate swap quote with different leg conventions."""
    date_spot = _DEFAULT_DATE_REF + 2
    dates_float = date_spot + 180 * np.arange(1, 6)  # Semi-annual payments for 2.5 years
    dates_fixed = dates_float[[0, 2, 4]]  # Annual payments, first period broken
    return SwapQuote(
        rate=_DEFAULT_RATE,
        date_ref=_DEFAULT_DATE_REF,
        date_spot=date_spot,
        dates_fixed=dates_fixed,
        day_count_fixed=_DEFAULT_DAY_COUNT,
        dates_float=dates_float,
        day_count_float=DayCountConvention._30_360,
    )


class TestGetCalendar:
    """Test get_calendar function."""

    @pytest.mark.parametrize("name", ["london", "newyork", "target2"])
    def test_format(self, name):
        """Test loading different calendars."""
        result = get_calendar(name)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.dtype("datetime64[D]")
        assert len(result) > 0

    def test_invalid_name(self):
        """Test that invalid calendar name raises ValueError."""
        with pytest.raises(ValueError, match="Invalid calendar name"):
            get_calendar("invalid_calendar")


class TestQuote:
    """Test Quote abstract base class."""

    def test_is_abstract(self):
        """Test that Quote cannot be instantiated directly."""
        with pytest.raises(TypeError):
            Quote(
                rate=0.0,
                date_ref=_DEFAULT_DATE_REF,
                date_spot=_DEFAULT_DATE_REF,
            )  # pyright: ignore[reportAbstractUsage]


class TestZeroQuote:
    """Test ZeroQuote class."""

    def test_init_basic(self, simple_zero_quote):
        """Test attributes after initialization."""
        assert isinstance(simple_zero_quote.day_count, DayCountConvention)
        assert simple_zero_quote.date_mat is not None

    def test_init_dates(self):
        """Test that date-like inputs are converted to datetime64[D]."""
        default_kwargs = _default_kwargs_zero_quote()
        for attr in ["date_ref", "date_spot", "date_fix", "date_mat"]:
            dt64 = np.datetime64(default_kwargs[attr])
            for input in [  # Test various date-like formats
                dt64.astype("datetime64[D]"),
                dt64.astype("datetime64[ns]"),
                dt64.item(),  # datetime.datetime
                dt64.astype(str),
            ]:
                kwargs = _default_kwargs_zero_quote()
                kwargs[attr] = input
                result = getattr(ZeroQuote(**kwargs), attr)
                assert isinstance(result, np.datetime64)
                assert result.dtype == np.dtype("datetime64[D]")
                assert np.ndim(result) == 0

    def test_init_invalid_dates(self):
        """Test that invalid date inputs raise ValueError."""
        for attr in ["date_ref", "date_spot", "date_fix", "date_mat"]:
            kwargs = _default_kwargs_zero_quote()
            kwargs[attr] = "invalid_date"
            with pytest.raises(ValueError, match="Error parsing datetime string"):
                ZeroQuote(**kwargs)

    @pytest.mark.parametrize("roll", list(RollConvention))
    def test_from_offsets(self, roll):
        """Test ZeroQuote.from_offsets() class method."""
        # Only date-like attributes are generated by this method
        quote = ZeroQuote.from_offsets(
            rate=_DEFAULT_RATE,
            date_ref=_DEFAULT_DATE_REF,
            spot_lag_bdays=1,
            offset_fix=DateOffset(1, DateUnit.MONTHS),
            offset_mat=DateOffset(2, DateUnit.MONTHS),
            day_count=_DEFAULT_DAY_COUNT,
            roll=roll,
        )

        # Check ordering of dates
        assert quote.date_ref == _DEFAULT_DATE_REF
        assert quote.date_ref < quote.date_spot
        assert quote.date_fix > quote.date_spot
        assert quote.date_mat > quote.date_spot  # pyright: ignore[reportOptionalOperand]

        # Check that dates fall within expected ranges
        # Roll adjustment is -2 to +2 days (no holidays specified)
        assert quote.date_spot - _DEFAULT_DATE_REF <= 3  # 1 busday +/- roll
        # Month is 28 to 31 days
        assert 26 <= quote.date_fix - quote.date_spot <= 33
        assert 56 <= quote.date_mat - quote.date_spot <= 64  # pyright: ignore[reportOptionalOperand]

    def test_is_forward_false(self, simple_zero_quote):
        """Test is_forward returns False for simple (spot) quote."""
        assert not simple_zero_quote.is_forward()

    def test_is_forward_true(self, forward_zero_quote):
        """Test is_forward returns True for forward quote."""
        assert forward_zero_quote.is_forward()

    def test_year_fraction(self, simple_zero_quote):
        """Test year_fraction for zero quote."""
        result = simple_zero_quote.year_fraction()
        assert isinstance(result, float)


class TestSwapQuote:
    """Test SwapQuote class."""

    def test_init_basic(self, simple_swap_quote):
        """Test attributes after initialization."""
        assert isinstance(simple_swap_quote.day_count_fixed, DayCountConvention)
        assert isinstance(simple_swap_quote.day_count_float, DayCountConvention)
        assert simple_swap_quote.date_mat is not None
        assert simple_swap_quote.date_mat in (
            simple_swap_quote.dates_fixed[-1],
            simple_swap_quote.dates_float[-1],
        )

    def test_init_float_leg_defaults(self, simple_swap_quote):
        """Test that floating leg defaults to fixed leg if not specified."""
        assert simple_swap_quote.day_count_float is not None
        assert simple_swap_quote.dates_float is not None
        assert simple_swap_quote.day_count_float == simple_swap_quote.day_count_fixed
        assert_array_equal(
            simple_swap_quote.dates_float,
            simple_swap_quote.dates_fixed,
        )

    def test_init_dates(self):
        """Test that date-like inputs are converted to datetime64[D]."""
        default_kwargs = _default_kwargs_swap_quote()

        # Scalar date attributes
        for attr in ["date_ref", "date_spot"]:
            dt64 = np.datetime64(default_kwargs[attr])
            for input in [  # Test various date-like formats
                dt64.astype("datetime64[D]"),
                dt64.astype("datetime64[ns]"),
                dt64.item(),  # datetime.datetime
                dt64.astype(str),
            ]:
                kwargs = _default_kwargs_swap_quote()
                kwargs[attr] = input
                result = getattr(SwapQuote(**kwargs), attr)
                assert isinstance(result, np.datetime64)
                assert result.dtype == np.dtype("datetime64[D]")
                assert np.ndim(result) == 0

        # Array date attributes
        for attr in ["dates_fixed", "dates_float"]:
            dt64 = np.asarray(default_kwargs[attr], dtype="datetime64")
            for input in [  # Test various date-like formats
                dt64.astype("datetime64[D]"),
                dt64.astype("datetime64[ns]"),
                [d.item() for d in dt64],  # list of datetime.datetime
                dt64.astype(str),
            ]:
                kwargs = _default_kwargs_swap_quote()
                kwargs[attr] = input
                result = getattr(SwapQuote(**kwargs), attr)
                assert isinstance(result, np.ndarray)
                assert result.dtype == np.dtype("datetime64[D]")
                assert np.ndim(result) == 1

    def test_init_invalid_dates(self):
        """Test that invalid date inputs raise ValueError."""
        # Scalar date attributes
        for attr in ["date_ref", "date_spot"]:
            kwargs = _default_kwargs_swap_quote()
            kwargs[attr] = "invalid_date"
            with pytest.raises(ValueError, match="Error parsing datetime string"):
                SwapQuote(**kwargs)

        # Array date attributes
        for attr in ["dates_fixed", "dates_float"]:
            kwargs = _default_kwargs_swap_quote()
            kwargs[attr] = np.tile("invalid_date", kwargs[attr].shape)
            with pytest.raises(ValueError, match="Error parsing datetime string"):
                SwapQuote(**kwargs)

    @pytest.mark.parametrize("roll", list(RollConvention))
    def test_from_offsets(self, roll):
        """Test SwapQuote.from_offsets() class method."""
        # Only date-like attributes are targeted by this method
        quote = SwapQuote.from_offsets(
            rate=_DEFAULT_RATE,
            date_ref=_DEFAULT_DATE_REF,
            spot_lag_bdays=1,
            offset_mat=DateOffset(6, DateUnit.MONTHS),
            freq_fixed=DateOffset(3, DateUnit.MONTHS),
            freq_float=DateOffset(2, DateUnit.MONTHS),
            day_count_fixed=_DEFAULT_DAY_COUNT,
            roll=roll,
        )

        # Check ordering of dates
        assert quote.date_ref == _DEFAULT_DATE_REF
        assert quote.date_ref < quote.date_spot
        assert np.all(quote.dates_fixed > quote.date_spot)
        assert np.all(quote.dates_float > quote.date_spot)
        assert quote.date_mat > quote.date_spot  # pyright: ignore[reportOptionalOperand]

        # Check maturity
        assert quote.date_mat == quote.dates_fixed[-1]
        assert quote.date_mat == quote.dates_float[-1]

        # Check coupon payment frequencies
        assert len(quote.dates_fixed) == 2  # 6 / 3
        assert len(quote.dates_float) == 3  # 6 / 2

        # Check that dates fall within expected ranges
        # Roll adjustment is -2 to +2 days (no holidays specified)
        assert quote.date_spot - _DEFAULT_DATE_REF <= 3  # 1 busday +/- roll
        # Month is 28 to 31 days
        assert 56 <= quote.dates_float[0] - quote.date_spot <= 64  # 2 months +/- roll
        assert 87 <= quote.dates_fixed[0] - quote.date_spot <= 94  # 3 months +/- roll

    def test_year_fraction(self, complex_swap_quote):
        """Test year_fraction for both legs."""
        for is_float, dates in [
            (True, complex_swap_quote.dates_float),
            (False, complex_swap_quote.dates_fixed),
        ]:
            result = complex_swap_quote.year_fraction(float_leg=is_float)
            assert isinstance(result, np.ndarray)
            assert result.dtype == np.float64
            assert len(result) == len(dates)
            assert np.all(result > 0.0)

    def test_year_fraction_sum(self, complex_swap_quote):
        """Test that sum of year fractions equals year fraction to maturity."""
        for is_float, day_count in [
            (True, complex_swap_quote.day_count_float),
            (False, complex_swap_quote.day_count_fixed),
        ]:
            yfs = complex_swap_quote.year_fraction(float_leg=is_float)
            yf_mat = year_fraction(
                complex_swap_quote.date_spot,
                complex_swap_quote.date_mat,
                day_count,
            )
            assert np.sum(yfs) <= yf_mat + 1e-4  # Allow small error margin
