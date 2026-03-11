"""Tests for the dateutils module."""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from ircurves.dateutils import (
    DateUnit,
    DateOffset,
    RollConvention,
    DayCountConvention,
    offset_business_date,
    compute_imm_date,
    year_fraction,
)

_DEFAULT_DATE = np.datetime64("2026-01-20", "D")  # Tuesday
_DEFAULT_DATE_ARRAY = _DEFAULT_DATE + np.arange(3)  # Tue, Wed, Thu
_DEFAULT_DAY_COUNT = DayCountConvention.ACT_360
_DEFAULT_PERIODS = 1
_DEFAULT_UNIT = DateUnit.DAYS


class TestDateUnit:
    """Test DateUnit enumeration."""

    def test_units_exist(self):
        """Test that expected units are defined."""
        assert hasattr(DateUnit, 'BUS_DAYS')
        assert hasattr(DateUnit, 'DAYS')
        assert hasattr(DateUnit, 'WEEKS')
        assert hasattr(DateUnit, 'MONTHS')
        assert hasattr(DateUnit, 'YEARS')

    def test_values_match_numpy_units(self):
        """Test that unit values match those used by numpy."""
        # to_numpy() is not applicable to BUS_DAYS
        assert DateUnit.DAYS.value == "D"
        assert DateUnit.WEEKS.value == "W"
        assert DateUnit.MONTHS.value == "M"
        assert DateUnit.YEARS.value == "Y"


class TestDateOffset:
    """Test DateOffset class."""

    @pytest.mark.parametrize("unit", list(DateUnit))
    def test_init(self, unit):
        """Test DateOffset initialization."""
        offset = DateOffset(_DEFAULT_PERIODS, unit)
        assert offset.periods == _DEFAULT_PERIODS
        assert offset.unit == unit

    def test_negative_periods(self):
        """Test DateOffset with negative periods."""
        offset = DateOffset(-3, _DEFAULT_UNIT)
        assert offset.periods == -3
        assert offset.unit == _DEFAULT_UNIT

    def test_invalid_unit(self):
        """Test that invalid unit raises TypeError."""
        with pytest.raises(TypeError, match="'unit' must be a DateUnit instance"):
            DateOffset(_DEFAULT_PERIODS, _DEFAULT_UNIT.value)  # pyright: ignore[reportArgumentType]

    def test_zero(self):
        """Test DateOffset.zero() class method."""
        offset = DateOffset.zero()
        assert offset.periods == 0
        assert offset.unit == DateUnit.DAYS

    @pytest.mark.parametrize("s,periods,unit", [
        ("5D", 5, DateUnit.DAYS),
        ("12w", 12, DateUnit.WEEKS),
        ("3M ", 3, DateUnit.MONTHS),
        (" 0Y", 0, DateUnit.YEARS),
        ("5b", 5, DateUnit.BUS_DAYS),
        ("-1m", -1, DateUnit.MONTHS),
        ("5 d", 5, DateUnit.DAYS),
    ])
    def test_from_string(self, s, periods, unit):
        """Test DateOffset.from_string() with various inputs."""
        # TODO: Test case insensitivity and whitespace handling separately
        offset = DateOffset.from_string(s)
        assert offset.periods == periods
        assert offset.unit == unit

    def test_from_string_invalid_format(self):
        """Test DateOffset.from_string() with invalid format raises ValueError."""
        with pytest.raises(ValueError, match="Invalid offset string"):
            DateOffset.from_string("invalid")

    def test_from_string_invalid_unit(self):
        """Test DateOffset.from_string() with invalid unit raises ValueError."""
        with pytest.raises(ValueError):
            DateOffset.from_string("1X")

    @pytest.mark.parametrize(
        "unit", [DateUnit.DAYS, DateUnit.WEEKS, DateUnit.MONTHS, DateUnit.YEARS]
    )
    def test_to_numpy(self, unit):
        """Test DateOffset.to_numpy() for supported units."""
        td = DateOffset(_DEFAULT_PERIODS, unit).to_numpy()
        assert isinstance(td, np.timedelta64)
        assert td == np.timedelta64(_DEFAULT_PERIODS, unit.value)


class TestRollConvention:
    """Test RollConvention enumeration."""

    def test_conventions_exist(self):
        """Test that expected conventions are defined."""
        assert hasattr(RollConvention, 'FOLLOWING')
        assert hasattr(RollConvention, 'MOD_FOLLOWING')
        assert hasattr(RollConvention, 'PRECEDING')


class TestDayCountConvention:
    """Test DayCountConvention enumeration."""

    def test_conventions_exist(self):
        """Test that expected conventions are defined."""
        assert hasattr(DayCountConvention, 'ACT_360')
        assert hasattr(DayCountConvention, 'ACT_365')
        assert hasattr(DayCountConvention, 'ACT_ACT')
        assert hasattr(DayCountConvention, '_30_360')


class TestOffsetBusinessDate:
    """Test offset_business_date function."""

    def test_datelike_scalar_inputs(self):
        """Test offsetting date-like scalars."""
        dt64 = _DEFAULT_DATE
        for input in [
            dt64,
            dt64.astype("datetime64[ns]"),
            dt64.item(),
            dt64.astype(str),
        ]:
            result = offset_business_date(input, offset=DateOffset.zero())
            assert isinstance(result, np.datetime64)
            assert result.dtype == np.dtype("datetime64[D]")
            assert result == dt64

    def test_datelike_array_inputs(self):
        """Test offsetting date-like arrays."""
        dt64 = _DEFAULT_DATE_ARRAY
        for input in [
            dt64,
            dt64.astype("datetime64[ns]"),
            [d.item() for d in dt64],
            dt64.astype(str),
        ]:
            result = offset_business_date(input, offset=DateOffset.zero())
            assert isinstance(result, np.ndarray)
            assert result.dtype == np.dtype("datetime64[D]")
            assert_array_equal(result, dt64)

    @pytest.mark.parametrize("input", [
        "invalid",
        np.array([_DEFAULT_DATE.astype(str), "invalid"]),
        np.array(["invalid", _DEFAULT_DATE.astype(str)]),
    ])
    def test_invalid_date_inputs(self, input):
        """Test that invalid date inputs raise ValueError."""
        with pytest.raises(ValueError):
            offset_business_date(input, offset=DateOffset.zero())

    @pytest.mark.parametrize("offset,expected", [
        (DateOffset(1, DateUnit.BUS_DAYS), "2026-01-21"),
        (DateOffset(1, DateUnit.DAYS), "2026-01-21"),
        (DateOffset(1, DateUnit.WEEKS), "2026-01-27"),
        (DateOffset(1, DateUnit.MONTHS), "2026-02-20"),
        (DateOffset(1, DateUnit.YEARS), "2027-01-20"),
        (DateOffset(-1, DateUnit.BUS_DAYS), "2026-01-19"),
        (DateOffset(-1, DateUnit.DAYS), "2026-01-19"),
        (DateOffset(-1, DateUnit.WEEKS), "2026-01-13"),
        (DateOffset(-1, DateUnit.MONTHS), "2025-12-22"),  # Roll to Monday
        (DateOffset(-1, DateUnit.YEARS), "2025-01-20"),
    ])
    def test_all_units(self, offset, expected):
        """Test offsetting by all supported units."""
        result = offset_business_date(
            np.datetime64("2026-01-20", "D"),  # Tuesday
            offset,
            roll=RollConvention.FOLLOWING,
        )
        assert result == np.datetime64(expected, "D")

    @pytest.mark.parametrize("periods,expected", [
        (1, "2026-01-21"),  # Next day
        (3, "2026-01-23"),  # Friday
        (4, "2026-01-26"),  # Next Monday
        (5, "2026-01-27"),  # Next Tuesday
        (10, "2026-02-03"),  # Plus 2 weeks
        (-1, "2026-01-19"),  # Monday
        (-2, "2026-01-16"),  # Previous Friday
        (-3, "2026-01-15"),  # Previous Thursday
        (-5, "2026-01-13"),  # Previous Tuesday
        (-10, "2026-01-06"),  # Minus 2 weeks
    ])
    def test_business_day_unit(self, periods, expected):
        result = offset_business_date(
            np.datetime64("2026-01-20", "D"),  # Tuesday
            DateOffset(periods, DateUnit.BUS_DAYS),
        )
        assert result == np.datetime64(expected, "D")

    @pytest.mark.parametrize("input,offset,expected", [
        ("2025-01-31", DateOffset(1, DateUnit.MONTHS), "2025-02-28"),
        ("2025-01-29", DateOffset(1, DateUnit.MONTHS), "2025-02-28"),
        ("2025-01-28", DateOffset(1, DateUnit.MONTHS), "2025-02-28"),
        ("2025-01-27", DateOffset(1, DateUnit.MONTHS), "2025-02-27"),
        ("2025-01-31", DateOffset(3, DateUnit.MONTHS), "2025-04-30"),
        ("2025-01-31", DateOffset(2, DateUnit.MONTHS), "2025-03-31"),
        ("2024-02-29", DateOffset(1, DateUnit.YEARS), "2025-02-28"),
    ])
    def test_end_of_month_adjustment(self, input, offset, expected):
        result = offset_business_date(input, offset=offset)
        assert result == np.datetime64(expected, "D")

    @pytest.mark.parametrize("offset,expected", [
        (DateOffset(1, DateUnit.DAYS), "2026-01-27"),
        (DateOffset(5, DateUnit.DAYS), "2026-02-02"),
        (DateOffset(6, DateUnit.DAYS), "2026-02-02"),
        (DateOffset(7, DateUnit.DAYS), "2026-02-02"),
        (DateOffset(-1, DateUnit.DAYS), "2026-01-26"),
        (DateOffset(-2, DateUnit.DAYS), "2026-01-26"),
        (DateOffset(-3, DateUnit.DAYS), "2026-01-23"),
    ])
    def test_roll_following(self, offset, expected):
        """Test the 'FOLLOWING' roll convention."""
        result = offset_business_date(
            np.datetime64("2026-01-26", "D"),  # Last Monday of January
            offset,
            roll=RollConvention.FOLLOWING,
        )
        assert result == np.datetime64(expected, "D")

    @pytest.mark.parametrize("offset,expected", [
        (DateOffset(1, DateUnit.DAYS), "2026-01-27"),
        (DateOffset(5, DateUnit.DAYS), "2026-01-30"),  # Switch to preceding
        (DateOffset(6, DateUnit.DAYS), "2026-02-02"),
        (DateOffset(7, DateUnit.DAYS), "2026-02-02"),
        (DateOffset(-1, DateUnit.DAYS), "2026-01-26"),
        (DateOffset(-2, DateUnit.DAYS), "2026-01-26"),
        (DateOffset(-3, DateUnit.DAYS), "2026-01-23"),
    ])
    def test_roll_mod_following(self, offset, expected):
        """Test the 'MOD_FOLLOWING' roll convention."""
        result = offset_business_date(
            np.datetime64("2026-01-26", "D"),  # Last Monday of January
            offset,
            roll=RollConvention.MOD_FOLLOWING,
        )
        assert result == np.datetime64(expected, "D")

    @pytest.mark.parametrize("offset,expected", [
        (DateOffset(1, DateUnit.DAYS), "2026-01-27"),
        (DateOffset(5, DateUnit.DAYS), "2026-01-30"),
        (DateOffset(6, DateUnit.DAYS), "2026-01-30"),
        (DateOffset(7, DateUnit.DAYS), "2026-02-02"),
        (DateOffset(-1, DateUnit.DAYS), "2026-01-23"),
        (DateOffset(-2, DateUnit.DAYS), "2026-01-23"),
        (DateOffset(-3, DateUnit.DAYS), "2026-01-23"),
    ])
    def test_roll_preceding(self, offset, expected):
        """Test the 'PRECEDING' roll convention."""
        result = offset_business_date(
            np.datetime64("2026-01-26", "D"),  # Last Monday of January
            offset,
            roll=RollConvention.PRECEDING,
        )
        assert result == np.datetime64(expected, "D")


class TestComputeIMMDate:
    """Test compute_imm_date function."""
    # TODO: Test input formats
    # TODO: Test that inputting array of dates raises ValueError

    @pytest.mark.parametrize("imm_code,expected", [
        ("M6", "2026-06-17"),  # June 2026
        ("z6", "2026-12-16"),  # December 2026
        ("H9", "2029-03-21"),  # March 2029
        ("j0", "2030-04-17"),  # April 2030
        ("V3", "2033-10-19"),  # October 2033
        ("k6", "2036-05-21"),  # May 2036
    ])
    def test_codes(self, imm_code, expected):
        """Test IMM date with 'H' code (March)."""
        # TODO: Test case insensitivity and whitespace handling separately
        result = compute_imm_date(
            np.datetime64("2026-06-01", "D"),  # Monday
            imm_code,
            roll=RollConvention.FOLLOWING,
        )
        assert result == np.datetime64(expected, "D")

    def test_invalid_code(self):
        """Test that invalid IMM code raises ValueError."""
        with pytest.raises(ValueError):
            compute_imm_date(_DEFAULT_DATE, "A6")  # 'A' is not a valid month code


class TestYearFraction:
    """Test year_fraction function."""

    def test_datelike_scalar_inputs(self):
        """Test offsetting date-like scalars."""
        kwargs: dict[str, Any] = dict(
            start=_DEFAULT_DATE,
            end=_DEFAULT_DATE + 1,
            day_count=_DEFAULT_DAY_COUNT,
        )
        for arg in ("start", "end"):
            dt64: np.datetime64 = kwargs[arg]
            for input in [
                dt64.astype("datetime64[D]"),
                dt64.astype("datetime64[ns]"),
                dt64.item(),
                dt64.astype(str),
            ]:
                kwargs[arg] = input
                result = year_fraction(**kwargs)
                assert isinstance(result, float)

    def test_datelike_array_inputs(self):
        """Test offsetting date-like arrays."""
        kwargs: dict[str, Any] = dict(
            start=_DEFAULT_DATE_ARRAY,
            end=_DEFAULT_DATE_ARRAY + 1,
            day_count=_DEFAULT_DAY_COUNT,
        )
        for arg in ("start", "end"):
            dt64: np.ndarray = kwargs[arg]
            for input in [
                dt64.astype("datetime64[D]"),
                dt64.astype("datetime64[ns]"),
                [d.item() for d in dt64],
                dt64.astype(str),
            ]:
                kwargs[arg] = input
                result = year_fraction(**kwargs)
                assert isinstance(result, np.ndarray)
                assert result.dtype == np.float64
                assert result.shape == dt64.shape

    @pytest.mark.parametrize("input", [
        "invalid",
        np.array(["invalid", _DEFAULT_DATE.astype(str)]),
        np.array([_DEFAULT_DATE.astype(str), "invalid"]),
    ])
    def test_invalid_date_inputs(self, input):
        """Test that invalid date inputs raise ValueError."""
        with pytest.raises(ValueError):
            year_fraction(input, input, day_count=_DEFAULT_DAY_COUNT)

    @pytest.mark.parametrize("start,end", [
        (_DEFAULT_DATE, _DEFAULT_DATE_ARRAY),
        (_DEFAULT_DATE_ARRAY, _DEFAULT_DATE),
    ])
    def test_broadcasting_inputs(self, start, end):
        """Test that date inputs with broadcastable shapes are handled correctly."""
        result = year_fraction(start, end, day_count=_DEFAULT_DAY_COUNT)
        assert isinstance(result, np.ndarray)
        assert result.shape == np.broadcast(start, end).shape

    def test_mismatched_input_shapes(self):
        """Test that date inputs with non-broadcastable shapes raise ValueError."""
        input = _DEFAULT_DATE + np.arange(5)  # Shape (5,)
        with pytest.raises(ValueError):
            year_fraction(input, input[1:], day_count=_DEFAULT_DAY_COUNT)

    def test_invalid_day_count(self):
        """Test that invalid day_count convention raises ValueError."""
        with pytest.raises(ValueError):
            year_fraction(_DEFAULT_DATE, _DEFAULT_DATE + 1, day_count="invalid")

    @pytest.mark.parametrize("end,expected", [  # From Excel/LibreOffice
        ("2024-01-02", 0.002778),
        ("2024-01-31", 0.083333),
        ("2024-02-01", 0.083333),
        ("2024-07-01", 0.500000),
        ("2024-12-26", 0.986111),
        ("2024-12-31", 1.000000),
        ("2025-01-01", 1.000000),
        ("2025-12-21", 1.972222),
        ("2025-12-31", 2.000000),
        ("2026-01-01", 2.000000),
    ])
    def test_day_count_30_360(self, end, expected):
        """Test '30/360 US' day-count convention."""
        yf = year_fraction(
            np.datetime64("2024-01-01", "D"),  # Leap year
            np.datetime64(end, "D"),
            day_count=DayCountConvention._30_360,
        )
        assert np.round(yf, 6) == pytest.approx(expected)

    @pytest.mark.parametrize("end,expected", [  # From Excel/LibreOffice
        ("2024-01-02", 0.002778),
        ("2024-01-31", 0.083333),
        ("2024-02-01", 0.086111),
        ("2024-07-01", 0.505556),
        ("2024-12-26", 1.000000),
        ("2024-12-31", 1.013889),
        ("2025-01-01", 1.016667),
        ("2025-12-21", 2.000000),
        ("2025-12-31", 2.027778),
        ("2026-01-01", 2.030556),
    ])
    def test_day_count_act_360(self, end, expected):
        """Test 'ACT/360' day-count convention."""
        yf = year_fraction(
            np.datetime64("2024-01-01", "D"),  # Leap year
            np.datetime64(end, "D"),
            day_count=DayCountConvention.ACT_360,
        )
        assert np.round(yf, 6) == pytest.approx(expected)

    @pytest.mark.parametrize("end,expected", [  # From Excel/LibreOffice
        ("2024-01-02", 0.002740),
        ("2024-01-31", 0.082192),
        ("2024-02-01", 0.084932),
        ("2024-07-01", 0.498630),
        ("2024-12-26", 0.986301),
        ("2024-12-31", 1.000000),
        ("2025-01-01", 1.002740),
        ("2025-12-21", 1.972603),
        ("2025-12-31", 2.000000),
        ("2026-01-01", 2.002740),
    ])
    def test_day_count_act_365(self, end, expected):
        """Test 'ACT/365' day-count convention."""
        yf = year_fraction(
            np.datetime64("2024-01-01", "D"),  # Leap year
            np.datetime64(end, "D"),
            day_count=DayCountConvention.ACT_365,
        )
        assert np.round(yf, 6) == pytest.approx(expected)

    @pytest.mark.parametrize("end,expected", [  # From Excel/LibreOffice
        ("2024-01-02", 0.002732),
        ("2024-01-31", 0.081967),
        ("2024-02-01", 0.084699),
        ("2024-07-01", 0.497268),
        ("2024-12-26", 0.983607),
        ("2024-12-31", 0.997268),
        ("2025-01-01", 1.000000),
        ("2025-12-21", 1.969863),  # Adjusted value
        ("2025-12-31", 1.997260),  # Adjusted value
        ("2026-01-01", 2.000000),  # Adjusted value
    ])
    def test_day_count_act_act(self, end, expected):
        """Test 'ACT/ACT' day-count convention."""
        # Excel/LibreOffice implementation of ACT/ACT is incorrect for periods
        # spanning year-ends. The above test values are adjusted by taking the
        # corresponding sum of year fractions up to/from the year-end(s).
        yf = year_fraction(
            np.datetime64("2024-01-01", "D"),  # Leap year
            np.datetime64(end, "D"),
            day_count=DayCountConvention.ACT_ACT,
        )
        assert np.round(yf, 6) == pytest.approx(expected)

    @pytest.mark.parametrize("day_count", list(DayCountConvention))
    def test_start_equals_end(self, day_count):
        """Test year_fraction for same start and end date."""
        result = year_fraction(_DEFAULT_DATE, _DEFAULT_DATE, day_count=day_count)
        assert result == pytest.approx(0.0)

    @pytest.mark.parametrize("day_count", list(DayCountConvention))
    def test_end_before_start(self, day_count):
        """Test year_fraction with end date before start date."""
        start = _DEFAULT_DATE
        end = _DEFAULT_DATE + 50
        yf = year_fraction(start, end, day_count=day_count)
        assert (
            year_fraction(end, start, day_count=day_count) 
            == pytest.approx(-yf)
        )
