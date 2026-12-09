from typing import TYPE_CHECKING, Protocol
from unittest.mock import patch

import numpy as np
import pytest

from qcodes.instrument_drivers.Keysight import (
    Keysight34465A,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from pytest_mock import MockerFixture


class _AskCallable(Protocol):
    def __call__(self, cmd: str) -> str: ...


@pytest.fixture(scope="function")
def driver() -> "Generator[Keysight34465A, None, None]":
    keysight_sim = Keysight34465A(
        "keysight_34465A_sim",
        address="GPIB::1::INSTR",
        pyvisa_sim_file="Keysight_34465A.yaml",
    )

    try:
        yield keysight_sim
    finally:
        Keysight34465A.close_all()


@pytest.fixture(scope="function")
def driver_with_read_and_fetch_mocked(
    val_volt: str,
) -> "Generator[Keysight34465A, None, None]":
    keysight_sim = Keysight34465A(
        "keysight_34465A_sim",
        address="GPIB::1::INSTR",
        pyvisa_sim_file="Keysight_34465A.yaml",
    )

    def get_ask_with_read_mock(
        original_ask: _AskCallable, read_value: str
    ) -> _AskCallable:
        def ask_with_read_mock(cmd: str) -> str:
            if cmd in ("READ?", "FETCH?"):
                return read_value
            else:
                return original_ask(cmd)

        return ask_with_read_mock

    try:
        with patch.object(
            keysight_sim, "ask", new=get_ask_with_read_mock(keysight_sim.ask, val_volt)
        ):
            yield keysight_sim
    finally:
        Keysight34465A.close_all()


def test_init(driver: Keysight34465A) -> None:
    idn = driver.IDN()
    assert idn["vendor"] == "Keysight"
    assert idn["model"] == "34465A"


def test_has_dig_option(driver: Keysight34465A) -> None:
    assert True is driver.has_DIG


@pytest.mark.parametrize("options", [("DIG", "MEM"), ("MEM",)])
def test_has_dig_option_without_firmware(
    mocker: "MockerFixture", options: tuple[str, ...]
) -> None:
    # without a firmware version, the DIG option can only be detected from *OPT?
    mocker.patch.object(
        Keysight34465A,
        "get_idn",
        return_value={
            "vendor": "Keysight",
            "model": "34465A",
            "serial": None,
            "firmware": None,
        },
    )
    mocker.patch.object(Keysight34465A, "_options", return_value=options)
    keysight_sim = Keysight34465A(
        "keysight_34465A_sim",
        address="GPIB::1::INSTR",
        pyvisa_sim_file="Keysight_34465A.yaml",
    )
    try:
        assert keysight_sim.has_DIG is ("DIG" in options)
    finally:
        Keysight34465A.close_all()


def test_model_flag(driver: Keysight34465A) -> None:
    assert True is driver.is_34465A_34470A


def test_reset(driver: Keysight34465A) -> None:
    driver.reset()


def test_NPLC(driver: Keysight34465A) -> None:
    assert driver.NPLC.get() == 10.0
    driver.NPLC.set(0.2)
    assert driver.NPLC.get() == 0.2
    driver.NPLC.set(10.0)


@pytest.mark.parametrize("val_volt", ["100.0"])
def test_get_voltage(
    driver_with_read_and_fetch_mocked: Keysight34465A, val_volt: str
) -> None:
    voltage = driver_with_read_and_fetch_mocked.volt.get()
    assert voltage == 100.0


@pytest.mark.parametrize("val_volt", ["9.9e37"])
def test_get_voltage_plus_inf(
    driver_with_read_and_fetch_mocked: Keysight34465A, val_volt: str
) -> None:
    voltage = driver_with_read_and_fetch_mocked.volt.get()
    assert voltage == np.inf


@pytest.mark.parametrize("val_volt", ["-9.9e37"])
def test_get_voltage_minus_inf(
    driver_with_read_and_fetch_mocked: Keysight34465A, val_volt: str
) -> None:
    voltage = driver_with_read_and_fetch_mocked.volt.get()
    assert voltage == -np.inf


@pytest.mark.parametrize("val_volt", ["10, 9.9e37, -9.9e37"])
def test_get_timetrace(
    driver_with_read_and_fetch_mocked: Keysight34465A, val_volt: str
) -> None:
    driver_with_read_and_fetch_mocked.timetrace_npts(3)
    assert driver_with_read_and_fetch_mocked.timetrace_npts() == 3
    voltage = driver_with_read_and_fetch_mocked.timetrace()
    assert (voltage == np.array([10.0, np.inf, -np.inf])).all()


def test_set_get_autorange(driver: Keysight34465A) -> None:
    ar = driver.autorange.get()
    assert ar == "OFF"
    driver.autorange.set("ON")
    ar = driver.autorange.get()
    assert ar == "ON"
    driver.autorange.set("OFF")
    ar = driver.autorange.get()
    assert ar == "OFF"


def test_increase_decrease_range(driver: Keysight34465A) -> None:
    driver_range_user = driver.ranges[2]
    driver.increase_range(driver_range_user)
    assert driver.range() == driver.ranges[3]
    driver.increase_range(driver_range_user, 2)
    assert driver.range() == driver.ranges[4]
    driver.decrease_range(driver_range_user)
    assert driver.range() == driver.ranges[1]
    driver.decrease_range(driver_range_user, -2)
    assert driver.range() == driver.ranges[0]
    driver_range_user = driver.ranges[3]
    driver.decrease_range(driver_range_user, -2)
    assert driver.range() == driver.ranges[1]


def test_display_text(driver: Keysight34465A) -> None:
    original_text = driver.display.text()
    assert original_text == ""

    new_text = "qwe"
    driver.display.text(new_text)
    assert driver.display.text() == new_text

    driver.display.clear()
    # pyvisa-sim always has a response so read here even if the instrument
    # normally doesn't return anything from the visa clear command.
    res = driver.visa_handle.read()
    # since the clear function also calls `text.get` behind the scenes
    # after calling clear on the instrument this read will be out of sync
    # and return the result from the read command. However, this is the
    # unprocessed string from the device so it will contain an extra set of
    # quotation marks.
    assert res == f'"{new_text}"'

    # since pyvisa sim does not actually implement the clear
    # command we have to manually reset the text to avoid leaking state from
    # this test
    driver.display.text(original_text)
    restored_text = driver.display.text()
    assert restored_text == original_text


@pytest.mark.parametrize("value", ["MIN", "MAX", "DEF"])
def test_set_resolution_to_mnemonic(
    driver: Keysight34465A, mocker: "MockerFixture", value: str
) -> None:
    write_raw = mocker.spy(driver, "write_raw")

    driver.resolution(value)

    write_raw.assert_any_call(f"VOLT:DC:RES {value}")
    # the keyword stays in the cache until the resolution is read again,
    # which returns the number chosen by the instrument
    assert driver.resolution.cache() == value
    assert isinstance(driver.resolution(), float)
    assert isinstance(driver.resolution.cache(), float)


def test_set_resolution_to_number(
    driver: Keysight34465A, mocker: "MockerFixture"
) -> None:
    write_raw = mocker.spy(driver, "write_raw")
    driver.range(1)

    driver.resolution(3e-5)

    write_raw.assert_any_call("VOLT:DC:RES 3.0e-05")
