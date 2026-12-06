"""Tests the error check that the Alazar DLL wrapper installs on API functions"""

import re
from functools import partial

import pytest

from qcodes.instrument_drivers.AlazarTech.constants import (
    API_DMA_IN_PROGRESS,
    API_SUCCESS,
)
from qcodes.instrument_drivers.AlazarTech.dll_wrapper import _check_error_code


def alazar_function() -> None:
    """Stands in for a ctypes function of the Alazar API."""


@pytest.mark.parametrize("return_code", [API_SUCCESS, API_DMA_IN_PROGRESS])
def test_success_returns_the_arguments(return_code: int) -> None:
    arguments = (1, 2)
    assert _check_error_code(return_code, alazar_function, arguments) is arguments


def test_known_error_raises() -> None:
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "error 513: ApiFailed from function alazar_function with args: (1, 2)"
        ),
    ):
        _check_error_code(513, alazar_function, (1, 2))


def test_unknown_error_raises() -> None:
    with pytest.raises(
        RuntimeError, match="unknown error 1 from function alazar_function"
    ):
        _check_error_code(1, alazar_function, ())


def test_long_arguments_are_truncated() -> None:
    with pytest.raises(RuntimeError, match=re.escape("...]")) as error:
        _check_error_code(513, alazar_function, tuple(range(100)))
    assert "99" not in str(error.value)


def test_callable_without_a_name() -> None:
    # errcheck is typed as taking any callable, which need not have a __name__
    func = partial(alazar_function)
    assert not hasattr(func, "__name__")
    with pytest.raises(RuntimeError, match=re.escape(f"from function {func!r}")):
        _check_error_code(513, func, ())
