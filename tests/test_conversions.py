"""Tests for the utils.conversions module."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from ircurves.utils.conversions import df_to_zero, zero_to_df

_DEFAULT_DF = 0.95
_DEFAULT_YF = 0.5
_DEFAULT_RATE = 0.05
_DEFAULT_METHOD = "continuous"
_METHODS = ["simple", "compounded", "continuous", "mixed"]


class TestDfToZero:
    """Test df_to_zero conversion function."""

    def test_scalar_inputs(self):
        """Test conversion with scalar inputs."""
        result = df_to_zero(_DEFAULT_DF, _DEFAULT_YF, method=_DEFAULT_METHOD)
        assert isinstance(result, float)

    def test_array_inputs(self):
        """Test conversion with array inputs."""
        dfs = np.tile(_DEFAULT_DF, 3)
        yfs = np.tile(_DEFAULT_YF, 3)
        result = df_to_zero(dfs, yfs, method=_DEFAULT_METHOD)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64
        assert result.shape == dfs.shape

    @pytest.mark.parametrize("df,yf", [
        (_DEFAULT_DF, np.tile(_DEFAULT_YF, 3)),
        (np.tile(_DEFAULT_DF, 3), _DEFAULT_YF),
    ])
    def test_broadcastable_inputs(self, df, yf):
        """Test that date inputs with broadcastable shapes are handled correctly."""
        result = df_to_zero(df, yf, method=_DEFAULT_METHOD)
        assert isinstance(result, np.ndarray)
        assert result.shape == np.broadcast(df, yf).shape

    def test_mismatched_input_shapes(self):
        """Test that date inputs with non-broadcastable shapes raise ValueError."""
        dfs = np.tile(_DEFAULT_DF, 3)
        yfs = np.tile(_DEFAULT_YF, 2)
        with pytest.raises(ValueError):
            df_to_zero(dfs, yfs, method=_DEFAULT_METHOD)

    def test_invalid_method(self):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="'method' must be one of"):
            df_to_zero(_DEFAULT_DF, _DEFAULT_YF, method="invalid")

    def test_mixed_method_equivalence(self):
        """Test that 'mixed' method combines 'simple' and 'compounded' correctly."""
        yfs = np.array([0.5, 1.0, 2.0])
        result_m = df_to_zero(_DEFAULT_DF, yfs, method="mixed")
        result_s = df_to_zero(_DEFAULT_DF, yfs, method="simple")
        result_c = df_to_zero(_DEFAULT_DF, yfs, method="compounded")
        assert_allclose(result_m, np.where(yfs < 1, result_s, result_c))

    @pytest.mark.parametrize("method", _METHODS)
    def test_sign(self, method):
        """Test that the sign of the zero rate is correct."""
        assert df_to_zero(0.9, _DEFAULT_YF, method=method) > 0
        assert df_to_zero(1.0, _DEFAULT_YF, method=method) == 0
        assert df_to_zero(1.1, _DEFAULT_YF, method=method) < 0

    @pytest.mark.parametrize("method", _METHODS)
    def test_zero_year_fraction(self, method):
        """Test that a year fraction of zero raises a RuntimeWarning."""
        with pytest.warns(RuntimeWarning, match="divide by zero"):
            df_to_zero(_DEFAULT_DF, 0.0, method=method)


class TestZeroToDf:
    """Test zero_to_df conversion function."""
    
    def test_scalar_inputs(self):
        """Test conversion with scalar inputs."""
        result = zero_to_df(_DEFAULT_RATE, _DEFAULT_YF, method=_DEFAULT_METHOD)
        assert isinstance(result, float)

    def test_array_inputs(self):
        """Test conversion with array inputs."""
        rates = np.tile(_DEFAULT_RATE, 3)
        yfs = np.tile(_DEFAULT_YF, 3)
        result = zero_to_df(rates, yfs, method=_DEFAULT_METHOD)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64
        assert result.shape == rates.shape

    @pytest.mark.parametrize("rate,yf", [
        (_DEFAULT_RATE, np.tile(_DEFAULT_YF, 3)),
        (np.tile(_DEFAULT_RATE, 3), _DEFAULT_YF),
    ])
    def test_broadcastable_inputs(self, rate, yf):
        """Test that date inputs with broadcastable shapes are handled correctly."""
        result = zero_to_df(rate, yf, method=_DEFAULT_METHOD)
        assert isinstance(result, np.ndarray)
        assert result.shape == np.broadcast(rate, yf).shape

    def test_mismatched_input_shapes(self):
        """Test that date inputs with non-broadcastable shapes raise ValueError."""
        rates = np.tile(_DEFAULT_RATE, 3)
        yfs = np.tile(_DEFAULT_YF, 2)
        with pytest.raises(ValueError):
            zero_to_df(rates, yfs, method=_DEFAULT_METHOD)

    def test_invalid_method(self):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="'method' must be one of"):
            zero_to_df(_DEFAULT_RATE, _DEFAULT_YF, method="invalid")

    def test_mixed_method_equivalence(self):
        """Test that 'mixed' method combines 'simple' and 'compounded' correctly."""
        yfs = np.array([0.5, 1.0, 2.0])
        result_m = zero_to_df(_DEFAULT_RATE, yfs, method="mixed")
        result_s = zero_to_df(_DEFAULT_RATE, yfs, method="simple")
        result_c = zero_to_df(_DEFAULT_RATE, yfs, method="compounded")
        assert_allclose(result_m, np.where(yfs < 1, result_s, result_c))

    @pytest.mark.parametrize("method", _METHODS)
    def test_sign(self, method):
        """Test that the sign of the zero rate is correct."""
        assert zero_to_df(0.1, _DEFAULT_YF, method=method) < 1
        assert zero_to_df(0.0, _DEFAULT_YF, method=method) == 1
        assert zero_to_df(-0.1, _DEFAULT_YF, method=method) > 1


class TestRoundTripConversion:
    """Test round-trip conversions between discount factors and zero rates."""

    @pytest.mark.parametrize("method", _METHODS)
    def test_df_to_zero_to_df(self, method):
        """Test df -> zero -> df round trip conversions."""
        dfs = np.linspace(.999, .900, 10)
        yfs = np.linspace(.05, 30, 10)
        result = df_to_zero(dfs, yfs, method=method)
        result = zero_to_df(result, yfs, method=method)
        assert_allclose(result, dfs)

    @pytest.mark.parametrize("method", _METHODS)
    def test_zero_to_df_to_zero(self, method):
        """Test zero -> df -> zero round trip conversions."""
        rates = np.tile(_DEFAULT_RATE, 10)
        yfs = np.linspace(.05, 30, 10)
        result = zero_to_df(rates, yfs, method=method)
        result = df_to_zero(result, yfs, method=method)
        assert_allclose(result, rates)

