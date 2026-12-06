"""
Drivers that read the model or firmware from the IDN raise a clear error when
the instrument does not report it, rather than failing later.
"""

from typing import TYPE_CHECKING

import pytest

from qcodes.instrument import Instrument, VisaInstrument
from qcodes.instrument_drivers.agilent import Agilent34401A
from qcodes.instrument_drivers.Keysight import (
    Keysight33522B,
    Keysight34465A,
    KeysightE4980A,
)
from qcodes.instrument_drivers.oxford import OxfordMercuryiPS
from qcodes.instrument_drivers.tektronix import TektronixAWG70002A

if TYPE_CHECKING:
    from collections.abc import Generator

    from pytest_mock import MockerFixture


@pytest.fixture(autouse=True)
def _close_instruments() -> "Generator[None, None, None]":
    yield
    Instrument.close_all()


@pytest.mark.parametrize(
    ("driver_class", "address", "sim_file", "field"),
    [
        (Keysight33522B, "GPIB::1::INSTR", "Keysight_33xxx.yaml", "model"),
        (KeysightE4980A, "GPIB::1::INSTR", "Keysight_E4980A.yaml", "firmware"),
        (Keysight34465A, "GPIB::1::INSTR", "Keysight_34465A.yaml", "model"),
        # there is no simulation of the Agilent 344xxA; the 34465A one only
        # provides a connection, since the driver reads the IDN first
        (Agilent34401A, "GPIB::1::INSTR", "Keysight_34465A.yaml", "model"),
        (OxfordMercuryiPS, "GPIB::1::INSTR", "MercuryiPS.yaml", "firmware"),
        (TektronixAWG70002A, "GPIB0::2::INSTR", "Tektronix_AWG70000A.yaml", "model"),
    ],
)
def test_missing_idn_field_raises(
    mocker: "MockerFixture",
    driver_class: type[VisaInstrument],
    address: str,
    sim_file: str,
    field: str,
) -> None:
    mocker.patch.object(
        driver_class,
        "get_idn",
        return_value=dict.fromkeys(("vendor", "model", "serial", "firmware")),
    )
    with pytest.raises(RuntimeError, match=f"did not report its {field}"):
        driver_class("sim", address=address, pyvisa_sim_file=sim_file)
