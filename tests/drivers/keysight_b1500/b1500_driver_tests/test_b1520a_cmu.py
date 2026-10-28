import re
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, call

import numpy as np
import pytest

from qcodes.instrument_drivers.Keysight.keysightb1500 import constants
from qcodes.instrument_drivers.Keysight.keysightb1500.KeysightB1520A import (
    KeysightB1520A,
)

if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.fixture(name="cmu")
def _make_cmu(mainframe: MagicMock) -> "Generator[KeysightB1520A, None, None]":
    slot_nr = 3
    cmu = KeysightB1520A(parent=mainframe, name="B1520A", slot_nr=slot_nr)
    # GroupParameter with initial values write at the init so reset the mock
    # to not count those write
    mainframe.reset_mock()

    yield cmu


def test_force_dc_voltage(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)

    cmu.voltage_dc(10)

    mainframe.write.assert_called_once_with("DCV 3,10")


def test_force_ac_voltage(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.voltage_ac(0.1)

    mainframe.write.assert_called_once_with("ACV 3,0.1")


def test_set_ac_frequency(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.frequency(100e3)

    mainframe.write.assert_called_once_with("FC 3,100000.0")


def test_get_dc_voltage(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "DCV3,0.000;ACV3,0.0;FC3,1000.000"
    response = cmu.voltage_dc()
    assert response == 0.0

    mainframe.reset_mock()
    mainframe.ask.return_value = "DCV3,0.001;ACV3,0.0;FC3,1000.000"
    response = cmu.voltage_dc()
    assert response == 0.001

    mainframe.reset_mock()
    mainframe.ask.return_value = "DCV3,13.051;ACV3,0.0;FC3,1000.000"
    response = cmu.voltage_dc()
    assert response == 13.051


def test_get_ac_voltage(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "DCV3,0.000;ACV3,0.000;FC3,1000.000"
    response = cmu.voltage_ac()
    assert response == 0.0

    mainframe.reset_mock()
    mainframe.ask.return_value = "DCV3,0.001;ACV3,0.01;FC3,1000.000"
    response = cmu.voltage_ac()
    assert response == 0.01

    mainframe.reset_mock()
    mainframe.ask.return_value = "DCV3,13.051;ACV3,3.045;FC3,1000.000"
    response = cmu.voltage_ac()
    assert response == 3.045


def test_get_frequency(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "DCV3,0.000;ACV3,0.000;FC3,100000.000"
    response = cmu.frequency()
    assert response == 100000.0

    mainframe.reset_mock()
    mainframe.ask.return_value = "DCV3,0.001;ACV3,0.01;FC3,1000.033"
    response = cmu.frequency()
    assert response == 1000.033

    mainframe.reset_mock()
    mainframe.ask.return_value = "DCV3,13.051;ACV3,3.045;FC3,1540.40"
    response = cmu.frequency()
    assert response == 1540.40


def test_get_capacitance(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "NCC-1.45713E-06,NCD-3.05845E-03"

    assert pytest.approx((-1.45713e-06, -3.05845e-03)) == cmu.capacitance()

    mainframe.ask.return_value = (
        "NCC-1.55713E-06,NCD-3.15845E-03,NCV-1.52342E-03,NCV+0.14235E-03"
    )

    assert pytest.approx((-1.55713e-06, -3.15845e-03)) == cmu.capacitance()


def test_raise_error_on_unsupported_result_format(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "NCR-1.1234E-03,NCX-4.5677E-03,NCV+0.14235E-03"

    with pytest.raises(ValueError):
        cmu.capacitance()


def test_ranging_mode(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.ranging_mode(constants.RangingMode.AUTO)

    mainframe.write.assert_called_once_with("RC 3,0")


def test_ac_dc_volt_monitor(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)

    assert cmu.ac_dc_volt_monitor() is False

    cmu.ac_dc_volt_monitor(True)
    assert cmu.ac_dc_volt_monitor() is True
    cmu.ac_dc_volt_monitor(False)
    assert cmu.ac_dc_volt_monitor() is False

    mainframe.write.assert_has_calls([call("LMN 1"), call("LMN 0")])


@pytest.mark.parametrize(
    ("value", "expected"), [(1, True), (0, False), ("on", True), ("off", False)]
)
def test_ac_dc_volt_monitor_accepts_on_off_ints_and_strings(
    cmu: KeysightB1520A, value: int | str, expected: bool
) -> None:
    # while it does not type check, on/off ints and strings are accepted
    cmu.ac_dc_volt_monitor(value)  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    assert cmu.ac_dc_volt_monitor() is expected


def test_set_sweep_auto_abort(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.cv_sweep.sweep_auto_abort(constants.Abort.ENABLED)

    mainframe.write.assert_called_once_with("WMDCV 2")


def test_get_sweep_auto_abort(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "WMDCV2,2;WTDCV1.0,0.0,0.0,0.0,0.0"
    condition = cmu.cv_sweep.sweep_auto_abort()
    assert condition == constants.Abort.ENABLED


def test_set_post_sweep_voltage_cond(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "WMDCV2,2;WTDCV1.0,0.0,0.0,0.0,0.0"
    cmu.cv_sweep.post_sweep_voltage_condition.set(constants.WMDCV.Post.STOP)

    mainframe.write.assert_called_once_with("WMDCV 2,2")


def test_get_post_sweep_voltage_cond(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "WMDCV2,2;WTDCV1.0,0.0,0.0,0.0,0.0"
    condition = cmu.cv_sweep.post_sweep_voltage_condition()
    assert condition == constants.WMDCV.Post.STOP

    mainframe.reset_mock()

    mainframe.ask.return_value = "WMDCV2;WTDCV1.0,0.0,0.0,0.0,0.0"
    msg = re.escape(
        "Received None. Set the parameter``post_sweep_voltage_condition`` first."
    )
    with pytest.raises(ValueError, match=msg):
        cmu.cv_sweep.post_sweep_voltage_condition()


def test_cv_sweep_delay(cmu: KeysightB1520A) -> None:
    mainframe = cmu.root_instrument

    mainframe.ask.return_value = "WTDCV0.0,0.0,0.0,0.0,0.0"

    cmu.cv_sweep.hold_time(1.0)
    cmu.cv_sweep.delay(1.0)

    mainframe.write.assert_has_calls(
        [call("WTDCV 1.0,0.0,0.0,0.0,0.0"), call("WTDCV 1.0,1.0,0.0,0.0,0.0")]
    )


def test_cmu_sweep_steps(cmu: KeysightB1520A) -> None:
    mainframe = cmu.root_instrument
    mainframe.ask.return_value = "WDCV3,1,0.0,0.0,1"
    cmu.cv_sweep.sweep_start(2.0)
    cmu.cv_sweep.sweep_end(4.0)

    mainframe.write.assert_has_calls(
        [call("WDCV 3,1,2.0,0.0,1"), call("WDCV 3,1,2.0,4.0,1")]
    )


def test_cv_sweep_voltages(cmu: KeysightB1520A) -> None:
    mainframe = cmu.root_instrument

    start = -1.0
    end = 1.0
    steps = 5
    return_string = f"WDCV3,1,{start},{end},{steps}"
    mainframe.ask.return_value = return_string

    cmu.cv_sweep.sweep_start(start)
    cmu.cv_sweep.sweep_end(end)
    cmu.cv_sweep.sweep_steps(steps)
    voltages = cmu.cv_sweep_voltages()

    assert all(a == b for a, b in zip(np.linspace(start, end, steps), voltages))


def test_sweep_modes(cmu: KeysightB1520A) -> None:
    mainframe = cmu.root_instrument

    start = -1.0
    end = 1.0
    steps = 5
    mode = constants.SweepMode.LINEAR_TWO_WAY
    return_string = f"WDCV3,{mode},{start},{end},{steps}"
    mainframe.ask.return_value = return_string

    cmu.cv_sweep.sweep_start(start)
    cmu.cv_sweep.sweep_end(end)
    cmu.cv_sweep.sweep_steps(steps)
    cmu.cv_sweep.sweep_mode(mode)
    voltages = cmu.cv_sweep_voltages()

    assert all(a == b for a, b in zip((-1.0, 0.0, 1.0, 0.0, -1.0), voltages))


def test_run_sweep(cmu: KeysightB1520A) -> None:
    mainframe = cmu.root_instrument

    start = -1.0
    end = 1.0
    steps = 5

    return_string = (
        f"WMDCV2,2;WTDCV0.00,0.0000,0.2250,0.0000,"
        f"0.0000;WDCV3,"
        f"1,{start},{end},{steps};ACT0,1"
    )
    mainframe.ask.return_value = return_string
    cmu.setup_fnc_already_run = True
    cmu.impedance_model(constants.IMP.MeasurementMode.G_X)
    cmu.cv_sweep.sweep_start(start)
    cmu.cv_sweep.sweep_end(end)
    cmu.cv_sweep.sweep_steps(steps)
    cmu.adc_mode(constants.ACT.Mode.PLC)
    cmu.adc_coef(5)
    cmu.run_sweep()
    mainframe.write.assert_has_calls(
        [
            call("WDCV 3,1,-1.0,0.0,1"),
            call("WDCV 3,1,-1.0,1.0,1"),
            call("WDCV 3,1,-1.0,1.0,5"),
            call("ACT 2,1"),
            call("ACT 2,5"),
        ]
    )
    assert cmu.run_sweep.names == ("conductance", "reactance")
    assert cmu.run_sweep.labels == ("Conductance", "Reactance")
    assert cmu.run_sweep.units == ("S", "ohms")


def test_phase_compensation_mode(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.phase_compensation_mode(constants.ADJ.Mode.MANUAL)

    mainframe.write.assert_called_once_with("ADJ 3,1")

    assert constants.ADJ.Mode.MANUAL == cmu.phase_compensation_mode()


def test_phase_compensation(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = 0

    response = cmu.phase_compensation()

    mainframe.ask.assert_called_once_with("ADJ? 3")
    assert isinstance(response, constants.ADJQuery.Response)
    assert response == constants.ADJQuery.Response.PASSED


def test_phase_compensation_with_mode(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = 0

    response = cmu.phase_compensation(constants.ADJQuery.Mode.USE_LAST)

    mainframe.ask.assert_called_once_with("ADJ? 3,0")
    assert isinstance(response, constants.ADJQuery.Response)
    assert response == constants.ADJQuery.Response.PASSED


def test_enable_correction(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.correction.enable(constants.CalibrationType.OPEN)
    mainframe.write.assert_called_once_with("CORRST 3,1,1")

    mainframe.reset_mock()

    cmu.correction.enable(constants.CalibrationType.SHORT)
    mainframe.write.assert_called_once_with("CORRST 3,2,1")

    mainframe.reset_mock()

    cmu.correction.enable(constants.CalibrationType.LOAD)
    mainframe.write.assert_called_once_with("CORRST 3,3,1")


def test_disable_correction(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.correction.disable(constants.CalibrationType.OPEN)
    mainframe.write.assert_called_once_with("CORRST 3,1,0")

    mainframe.reset_mock()

    cmu.correction.disable(constants.CalibrationType.SHORT)
    mainframe.write.assert_called_once_with("CORRST 3,2,0")

    mainframe.reset_mock()

    cmu.correction.disable(constants.CalibrationType.LOAD)
    mainframe.write.assert_called_once_with("CORRST 3,3,0")


def test_correction_is_enabled(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "1"

    response = cmu.correction.is_enabled(constants.CalibrationType.SHORT)
    assert response == constants.CORRST.Response.ON


def test_correction_set_reference_values(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.correction.set_reference_values(
        constants.CalibrationType.OPEN, constants.DCORR.Mode.Cp_G, 1, 2
    )
    mainframe.write.assert_called_once_with("DCORR 3,1,100,1,2")


def test_correction_get_reference_values(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "100,0.001,2"
    response = "Mode: Cp_G, Primary Cp: 0.001 F, Secondary G: 2.0 S"
    assert response == cmu.correction.get_reference_values(
        constants.CalibrationType.OPEN
    )


def test_clear_and_set_default_frequency_list_for_correction(
    cmu: KeysightB1520A,
) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.correction.frequency_list.clear_and_set_default()

    mainframe.write.assert_called_once_with("CLCORR 3,2")


def test_clear_frequency_list_for_correction(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.correction.frequency_list.clear()

    mainframe.write.assert_called_once_with("CLCORR 3,1")


def test_add_frequency_for_correction(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    cmu.correction.frequency_list.add(1000)

    mainframe.write.assert_called_once_with("CORRL 3,1000")


def test_query_from_frequency_list_for_correction(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "25"

    assert pytest.approx(25) == cmu.correction.frequency_list.query()
    mainframe.ask.assert_called_once_with("CORRL? 3")


def test_query_at_index_from_frequency_list_for_correction(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = "1234.567"

    assert pytest.approx(1234.567) == cmu.correction.frequency_list.query(index=0)
    mainframe.ask.assert_called_once_with("CORRL? 3,0")


def test_perform_correction(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.return_value = 0

    response = cmu.correction.perform(constants.CalibrationType.OPEN)
    assert constants.CORR.Response.SUCCESSFUL == response


def test_perform_and_enable_correction(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    mainframe.ask.side_effect = [
        "0",  # for correction status
        "1",  # for correction state (enabled/disabled)
    ]

    response = cmu.correction.perform_and_enable(constants.CalibrationType.OPEN)

    expected_response = (
        f"Correction status "
        f"{constants.CORR.Response.SUCCESSFUL.name} and "
        f"Enable "
        f"{constants.CORRST.Response.ON.name}"
    )
    assert response == expected_response


def test_abort(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)

    cmu.abort()
    mainframe.write.assert_called_once_with("AB")


def test_setup_staircase_cv(cmu: KeysightB1520A) -> None:
    mainframe = cmu.parent
    assert isinstance(mainframe, MagicMock)
    # *LRN? 100 reply after the auto abort has been set
    mainframe.ask.return_value = "WMDCV1,1;WTDCV0.0,0.0,0.0,0.0,0.0"

    # ints are accepted in place of the enums
    cmu.setup_staircase_cv(
        v_start=0,
        v_end=1,
        n_steps=11,
        freq=1e5,
        ac_rms=0.25,
        post_sweep_voltage_condition=1,
        adc_mode=0,
        imp_model=100,
        ranging_mode=0,
        abort_enabled=1,
        sweep_mode=3,
    )

    mainframe.write.assert_any_call("FC 3,100000.0")
    mainframe.write.assert_any_call("ACV 3,0.25")
    mainframe.write.assert_any_call("WMDCV 1,1")
    mainframe.write.assert_any_call("IMP 100")
    mainframe.write.assert_any_call("LMN 1")
    mainframe.write.assert_any_call("RC 3,0")
    mainframe.set_measurement_mode.assert_called_once_with(
        mode=constants.MM.Mode.CV_DC_SWEEP, channels=(constants.ChNr.SLOT_03_CH1,)
    )
    root_writes = mainframe.root_instrument.write.call_args_list
    assert call("ACT 0,5") in root_writes
    assert root_writes[-1] == call("WDCV 3,3,0,1,11")

    assert cmu.adc_mode.cache() is constants.ACT.Mode.AUTO
    assert cmu.cv_sweep.sweep_auto_abort.cache() is constants.Abort.DISABLED
    assert (
        cmu.cv_sweep.post_sweep_voltage_condition.cache() is constants.WMDCV.Post.START
    )
    assert cmu.cv_sweep.sweep_mode.cache() is constants.SweepMode.LINEAR_TWO_WAY
    assert cmu.impedance_model.cache() is constants.IMP.MeasurementMode.Cp_G
    assert cmu.ranging_mode.cache() is constants.RangingMode.AUTO
    assert cmu.measurement_mode.cache() is constants.MM.Mode.CV_DC_SWEEP
    assert cmu.setup_fnc_already_run
