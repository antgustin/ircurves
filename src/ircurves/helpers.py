"""Helper functions for array and date normalization."""
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _normalize_arraylike_1d(*args: ArrayLike) -> tuple[tuple[NDArray, ...], bool]:
    """Normalize array-like input(s) to 1-dim numpy array(s)."""
    # Also determine if the original input(s) were scalar(s).
    # While normalizing, inputs are broadcast to a common shape.
    is_scalar = all(np.ndim(a) == 0 for a in args)
    arrays = [np.atleast_1d(np.asarray(a)) for a in args]
    arrays = np.broadcast_arrays(*arrays)
    return tuple(arrays), is_scalar


def _normalize_dt64(date: ArrayLike) -> NDArray[np.datetime64]:
    """Translate date(s) to numpy.datetime64[D] format."""
    return np.asarray(date, dtype="datetime64[D]")


def _normalize_dt64_scalar(date: ArrayLike) -> np.datetime64:
    """Translate a scalar date to numpy.datetime64[D] format."""
    # NB: '[()]' is used to extract the scalar value from the 0-dim array.
    return _normalize_dt64(date)[()] # pyright: ignore[reportReturnType]
