from __future__ import annotations

import logging
import os
import random
import re
import traceback
from functools import reduce
from typing import TYPE_CHECKING, Any, Literal

import hypothesis.strategies as hst
import numpy as np
import numpy.typing as npt
import pytest
import xarray as xr
from hypothesis import HealthCheck, given, settings
from numpy.testing import assert_allclose, assert_array_equal
from opentelemetry import trace
from pytest import LogCaptureFixture

import qcodes as qc
import qcodes.validators as vals
from qcodes.dataset.data_set import DataSet, load_by_id
from qcodes.dataset.data_set_protocol import DataSetType
from qcodes.dataset.descriptions.dependencies import FrozenInterDependencies_
from qcodes.dataset.experiment_container import Experiment, new_experiment
from qcodes.dataset.export_config import DataExportType
from qcodes.dataset.measurements import DataSaver, Measurement
from qcodes.dataset.sqlite.connection import atomic_transaction
from qcodes.parameters import (
    DelegateParameter,
    ManualParameter,
    Parameter,
    ParamSpecBase,
    expand_setpoints_helper,
)
from qcodes.station import Station
from qcodes.validators import Arrays, ComplexNumbers
from tests.common import retry_until_does_not_throw

if TYPE_CHECKING:
    from unittest.mock import Mock

    from pytest import TempPathFactory
    from pytest_mock import MockerFixture

    from qcodes.dataset.descriptions.versioning.rundescribertypes import Shapes
    from qcodes.instrument_drivers.mock_instruments import (
        DummyChannelInstrument,
        DummyInstrument,
    )


@pytest.fixture
def measurement_span(mocker: MockerFixture) -> Mock:
    span = mocker.create_autospec(trace.Span, instance=True)
    mocker.patch("qcodes.dataset.measurements.TRACER.start_span", return_value=span)
    return span


@pytest.mark.parametrize("stage", ["enter_action", "snapshot", "prepare"])
@pytest.mark.parametrize("exception_class", [RuntimeError, KeyboardInterrupt])
def test_measurement_span_failed_entry(
    experiment: Experiment,
    mocker: MockerFixture,
    measurement_span: Mock,
    stage: str,
    exception_class: type[BaseException],
) -> None:
    error = exception_class("entry failed")
    station = Station()
    meas = Measurement(exp=experiment, station=station)
    meas.register_custom_parameter("value")
    enter = mocker.create_autospec(
        lambda: None, side_effect=error if stage == "enter_action" else None
    )
    exit_action = mocker.create_autospec(lambda: None)
    meas.add_before_run(enter, ())
    meas.add_after_run(exit_action, ())
    snapshot = mocker.patch.object(
        station,
        "snapshot",
        return_value={},
        side_effect=error if stage == "snapshot" else None,
    )
    prepare = mocker.patch.object(
        DataSet, "prepare", side_effect=error if stage == "prepare" else None
    )
    flush = mocker.patch.object(DataSaver, "flush_data_to_database")
    complete = mocker.patch.object(DataSet, "mark_completed")
    unsubscribe = mocker.patch.object(DataSet, "unsubscribe_all")
    parent = trace.NonRecordingSpan(trace.INVALID_SPAN_CONTEXT)

    with trace.use_span(parent):
        with pytest.raises(exception_class) as caught, meas.run():
            pytest.fail("Failed entry must not execute the measurement body")
        assert caught.value is error
        assert trace.get_current_span() is parent
        measurement_span.end.assert_called_once_with()

    enter.assert_called_once_with()
    assert snapshot.call_count == (stage != "enter_action")
    assert prepare.call_count == (stage == "prepare")
    for cleanup in (flush, exit_action, complete, unsubscribe):
        cleanup.assert_not_called()
    measurement_span.set_attributes.assert_not_called()
    assert (
        measurement_span.set_status.call_args.args[0].status_code
        is trace.StatusCode.ERROR
    )
    assert measurement_span.record_exception.call_count == isinstance(error, Exception)


@pytest.mark.parametrize(
    "stage", ["flush", "exit_action", "complete", "export", "unsubscribe", None]
)
@pytest.mark.parametrize("exception_class", [RuntimeError, KeyboardInterrupt])
def test_measurement_span_exit_lifecycle(
    experiment: Experiment,
    mocker: MockerFixture,
    measurement_span: Mock,
    stage: str | None,
    exception_class: type[BaseException],
) -> None:
    error = exception_class("exit failed")
    body_error = ValueError("body failed")
    meas = Measurement(exp=experiment)
    meas.register_custom_parameter("value")
    exit_action = mocker.create_autospec(lambda: None)
    meas.add_after_run(exit_action, ())
    later_exit_action = mocker.create_autospec(lambda: None)
    meas.add_after_run(later_exit_action, ())
    runner = meas.run()
    parent = trace.NonRecordingSpan(trace.INVALID_SPAN_CONTEXT)
    calls = mocker.Mock()

    with trace.use_span(parent):
        runner.__enter__()
        assert trace.get_current_span() is measurement_span
        measurement_span.end.assert_not_called()
        flush = mocker.patch.object(runner.datasaver, "flush_data_to_database")
        complete = mocker.patch.object(runner.ds, "mark_completed")
        export = mocker.patch.object(runner.datasaver, "export_data")
        unsubscribe = mocker.patch.object(runner.ds, "unsubscribe_all")
        metadata = mocker.patch.object(runner.ds, "add_metadata")
        mocker.patch(
            "qcodes.dataset.measurements.get_data_export_automatic", return_value=True
        )
        steps = {
            "flush": flush,
            "exit_action": exit_action,
            "later_exit_action": later_exit_action,
            "metadata": metadata,
            "complete": complete,
            "export": export,
            "unsubscribe": unsubscribe,
        }
        for name, step in steps.items():
            calls.attach_mock(step, name)
        calls.attach_mock(measurement_span.end, "end")
        if stage is not None:
            steps[stage].side_effect = error
            with pytest.raises(exception_class) as caught:
                runner.__exit__(ValueError, body_error, None)
            assert caught.value is error
        else:
            runner.__exit__(None, None, None)
        assert trace.get_current_span() is parent
        measurement_span.end.assert_called_once_with()

    expected = list(steps)
    if stage is not None:
        expected = expected[: expected.index(stage) + 1]
        assert (
            measurement_span.set_status.call_args.args[0].status_code
            is trace.StatusCode.ERROR
        )
    else:
        expected.remove("metadata")
        measurement_span.set_status.assert_not_called()
    assert [call[0] for call in calls.mock_calls] == [*expected, "end"]
    flush.assert_called_once_with(block=True)
    expected_exceptions: list[BaseException] = []
    if "metadata" in expected:
        expected_exceptions.append(body_error)
    if stage is not None and isinstance(error, Exception):
        expected_exceptions.append(error)
    assert [
        call.args[0] for call in measurement_span.record_exception.call_args_list
    ] == expected_exceptions


@pytest.mark.parametrize("exception_class", [RuntimeError, KeyboardInterrupt, None])
def test_measurement_span_body_and_delayed_interrupt(
    experiment: Experiment,
    mocker: MockerFixture,
    measurement_span: Mock,
    exception_class: type[BaseException] | None,
) -> None:
    meas = Measurement(exp=experiment)
    meas.register_custom_parameter("value")
    parent = trace.NonRecordingSpan(trace.INVALID_SPAN_CONTEXT)
    if exception_class is None:
        error = KeyboardInterrupt("deferred interruption")
        delayed_interrupt = mocker.patch(
            "qcodes.dataset.measurements.DelayedKeyboardInterrupt", autospec=True
        ).return_value
        delayed_interrupt.__exit__.side_effect = error
    else:
        error = exception_class("body failed")

    with trace.use_span(parent):
        with (  # noqa: PT012
            pytest.raises(type(error)) as caught,
            meas.run() as datasaver,
        ):
            if exception_class is not None:
                raise error
        assert caught.value is error
        assert trace.get_current_span() is parent
        measurement_span.end.assert_called_once_with()
        assert (
            measurement_span.set_status.call_args.args[0].status_code
            is trace.StatusCode.ERROR
        )
    assert datasaver.dataset.completed
    if isinstance(error, Exception):
        measurement_span.record_exception.assert_called_once_with(error)
    else:
        measurement_span.record_exception.assert_not_called()


def test_log_messages(
    caplog: LogCaptureFixture, meas_with_registered_param: Measurement
) -> None:
    caplog.set_level(logging.INFO)

    with meas_with_registered_param.run():
        pass

    assert "Set the run_timestamp of run_id" in caplog.text
    assert "Starting measurement with guid" in caplog.text
    assert "Finished measurement with guid" in caplog.text


def test_log_includes_extra_info(
    caplog: LogCaptureFixture, meas_with_registered_param: Measurement
) -> None:
    caplog.set_level(logging.INFO)
    meas_with_registered_param._extra_log_info = "some extra info"
    with meas_with_registered_param.run():
        pass

    assert "some extra info" in caplog.text


@pytest.mark.usefixtures("experiment")
def test_register_parameter_arg_types(
    DAC: DummyInstrument, DMM: DummyInstrument
) -> None:
    """Test basis and setpoints argument types."""
    meas = Measurement()
    meas.register_parameter(DAC.ch1)

    with pytest.raises(TypeError):
        meas.register_parameter(DMM.v1, basis=DAC.ch1)

    with pytest.raises(TypeError):
        meas.register_parameter(DMM.v1, setpoints=DAC.ch1)

    with pytest.raises(TypeError):
        meas.register_parameter(DMM.v1, basis="foo")

    with pytest.raises(TypeError):
        meas.register_parameter(DMM.v1, setpoints="foo")

    with pytest.raises(TypeError):
        meas.register_parameter(DMM.v1, basis=(DAC.ch1, 3))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        meas.register_parameter(DMM.v1, setpoints=(DAC.ch1, 3))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def test_register_parameter_numbers(DAC: DummyInstrument, DMM: DummyInstrument) -> None:
    """
    Test the registration of scalar QCoDeS parameters
    """

    not_parameters = ("", "Parameter", 0, 1.1, Measurement)

    meas = Measurement()

    for not_a_parameter in not_parameters:
        with pytest.raises(ValueError):
            meas.register_parameter(not_a_parameter)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

    my_param = DAC.ch1
    meas.register_parameter(my_param)

    assert len(meas.parameters) == 1
    paramspec = meas.parameters[str(my_param)]
    assert paramspec.name == str(my_param)
    assert paramspec.label == my_param.label
    assert paramspec.unit == my_param.unit
    assert paramspec.type == "numeric"

    # we allow the registration of the EXACT same parameter twice...
    meas.register_parameter(my_param)
    # ... but not a different parameter with the same name
    attrs = ["label", "unit"]
    vals = ["new label", "new unit"]
    for attr, val in zip(attrs, vals):
        different_param = ManualParameter(name=my_param.full_name)
        assert different_param.full_name == my_param.full_name
        setattr(different_param, attr, val)
        match = re.escape("already exists in the graph ")
        with pytest.raises(ValueError, match=match):
            meas.register_parameter(different_param)

    assert len(meas.parameters) == 1
    paramspec = meas.parameters[str(my_param)]
    assert paramspec.name == str(my_param)
    assert paramspec.label == my_param.label
    assert paramspec.unit == my_param.unit
    assert paramspec.type == "numeric"

    meas.register_parameter(DAC.ch2)
    meas.register_parameter(DMM.v1)
    meas.register_parameter(DMM.v2)
    meas.unregister_parameter(my_param)
    meas.register_parameter(my_param, basis=(DAC.ch2,), setpoints=(DMM.v1, DMM.v2))

    assert set(meas.parameters.keys()) == {
        str(DAC.ch2),
        str(DMM.v1),
        str(DMM.v2),
        str(my_param),
    }
    paramspec = meas.parameters[str(my_param)]
    assert paramspec.name == str(my_param)

    meas = Measurement()

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DAC.ch2, setpoints=(DAC.ch1,))
    with pytest.raises(ValueError):
        meas.register_parameter(DMM.v1, setpoints=(DAC.ch2,))


def test_register_custom_parameter(DAC: DummyInstrument) -> None:
    """
    Test the registration of custom parameters
    """
    meas = Measurement()

    name = "V_modified"
    unit = "V^2"
    label = "square of the voltage"

    meas.register_custom_parameter(name, label, unit)

    assert len(meas.parameters) == 1
    assert isinstance(meas.parameters[name], ParamSpecBase)
    assert meas.parameters[name].unit == unit
    assert meas.parameters[name].label == label
    assert meas.parameters[name].type == "numeric"

    newunit = "V^3"
    newlabel = "cube of the voltage"

    meas.unregister_parameter(name)
    meas.register_custom_parameter(name, newlabel, newunit)

    assert len(meas.parameters) == 1
    assert isinstance(meas.parameters[name], ParamSpecBase)
    assert meas.parameters[name].unit == newunit
    assert meas.parameters[name].label == newlabel

    with pytest.raises(ValueError):
        meas.register_custom_parameter(name, label, unit, setpoints=(DAC.ch1,))
    with pytest.raises(ValueError):
        meas.register_custom_parameter(name, label, unit, basis=(DAC.ch2,))

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DAC.ch2)
    meas.register_custom_parameter("strange_dac")

    meas.unregister_parameter(name)
    meas.register_custom_parameter(
        name, label, unit, setpoints=(DAC.ch1, str(DAC.ch2)), basis=("strange_dac",)
    )

    assert len(meas.parameters) == 4
    meas.parameters[name]

    with pytest.raises(ValueError):
        meas.register_custom_parameter(
            "double dependence", "label", "unit", setpoints=(name,)
        )


def test_register_delegate_parameters() -> None:
    x_param = Parameter("x", set_cmd=None, get_cmd=None)

    complex_param = Parameter(
        "complex_param", get_cmd=None, set_cmd=None, vals=ComplexNumbers()
    )
    delegate_param = DelegateParameter("delegate", source=complex_param)

    meas = Measurement()

    meas.register_parameter(x_param)
    meas.register_parameter(delegate_param, setpoints=(x_param,))
    assert len(meas.parameters) == 2
    assert meas.parameters["delegate"].type == "complex"
    assert meas.parameters["x"].type == "numeric"


def test_register_delegate_parameters_with_late_source() -> None:
    x_param = Parameter("x", set_cmd=None, get_cmd=None)

    complex_param = Parameter(
        "complex_param", get_cmd=None, set_cmd=None, vals=ComplexNumbers()
    )
    delegate_param = DelegateParameter("delegate", source=None)

    meas = Measurement()

    meas.register_parameter(x_param)

    delegate_param.source = complex_param

    meas.register_parameter(delegate_param, setpoints=(x_param,))
    assert len(meas.parameters) == 2
    assert meas.parameters["delegate"].type == "complex"
    assert meas.parameters["x"].type == "numeric"


def test_register_delegate_parameters_with_late_source_chain() -> None:
    x_param = Parameter("x", set_cmd=None, get_cmd=None)

    complex_param = Parameter(
        "complex_param", get_cmd=None, set_cmd=None, vals=ComplexNumbers()
    )
    delegate_inner = DelegateParameter("delegate_inner", source=None)
    delegate_outer = DelegateParameter("delegate_outer", source=None)

    meas = Measurement()

    meas.register_parameter(x_param)

    delegate_outer.source = delegate_inner
    delegate_inner.source = complex_param

    meas.register_parameter(delegate_outer, setpoints=(x_param,))
    assert len(meas.parameters) == 2
    assert meas.parameters["delegate_outer"].type == "complex"
    assert meas.parameters["x"].type == "numeric"


def test_unregister_parameter(DAC: DummyInstrument, DMM: DummyInstrument) -> None:
    """
    Test the unregistering of parameters.
    """

    DAC.add_parameter("impedance", get_cmd=lambda: 5)

    meas = Measurement()

    meas.register_parameter(DAC.ch2)
    meas.register_parameter(DMM.v1)
    meas.register_parameter(DMM.v2)
    meas.register_parameter(DAC.ch1, basis=(DMM.v1, DMM.v2), setpoints=(DAC.ch2,))

    with pytest.raises(ValueError):
        meas.unregister_parameter(DAC.ch2)
    with pytest.raises(ValueError):
        meas.unregister_parameter(str(DAC.ch2))
    with pytest.raises(ValueError):
        meas.unregister_parameter(DMM.v1)
    with pytest.raises(ValueError):
        meas.unregister_parameter(DMM.v2)

    meas.unregister_parameter(DAC.ch1)
    assert set(meas.parameters.keys()) == {str(DAC.ch2), str(DMM.v1), str(DMM.v2)}

    meas.unregister_parameter(DAC.ch2)
    assert set(meas.parameters.keys()) == {str(DMM.v1), str(DMM.v2)}

    not_parameters = [DAC, DMM, 0.0, 1]
    for notparam in not_parameters:
        with pytest.raises(ValueError):
            meas.unregister_parameter(notparam)  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    # unregistering something not registered should silently "succeed"
    meas.unregister_parameter("totes_not_registered")
    meas.unregister_parameter(DAC.ch2)
    meas.unregister_parameter(DAC.ch2)


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize("bg_writing", [True, False])
def test_mixing_array_and_numeric(DAC: DummyInstrument, bg_writing: bool) -> None:
    """
    Test that mixing array and numeric types is okay
    """
    meas = Measurement()
    DAC.ch2.vals = Arrays()
    meas.register_parameter(DAC.ch1, paramtype="numeric")
    meas.register_parameter(DAC.ch2, paramtype="array")

    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result(
            (DAC.ch1, np.array([DAC.ch1(), DAC.ch1()])),
            (DAC.ch2, np.array([DAC.ch2(), DAC.ch1()])),
        )


def test_measurement_name_default(
    experiment: Experiment, DAC: DummyInstrument, DMM: DummyInstrument
) -> None:
    fmt = experiment.format_string
    exp_id = experiment.exp_id

    default_name = "results"

    meas = Measurement()
    assert meas.name == ""

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DMM.v1, setpoints=[DAC.ch1])

    with meas.run() as datasaver:
        run_id = datasaver.run_id
        expected_name = fmt.format(default_name, exp_id, run_id)
        ds = datasaver.dataset
        assert isinstance(ds, DataSet)
        assert ds.table_name == expected_name
        assert ds.name == default_name


def test_measurement_name_changed_via_attribute(
    experiment: Experiment, DAC: DummyInstrument, DMM: DummyInstrument
) -> None:
    fmt = experiment.format_string
    exp_id = experiment.exp_id

    name = "yolo"

    meas = Measurement()
    meas.name = name

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DMM.v1, setpoints=[DAC.ch1])

    with meas.run() as datasaver:
        run_id = datasaver.run_id
        expected_name = fmt.format("results", exp_id, run_id)
        ds = datasaver.dataset
        assert isinstance(ds, DataSet)
        assert ds.table_name == expected_name
        assert ds.name == name


def test_measurement_name_set_as_argument(
    experiment: Experiment, DAC: DummyInstrument, DMM: DummyInstrument
) -> None:
    fmt = experiment.format_string
    exp_id = experiment.exp_id

    name = "yolo"

    meas = Measurement(name=name, exp=experiment)

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DMM.v1, setpoints=[DAC.ch1])

    with meas.run() as datasaver:
        run_id = datasaver.run_id
        expected_name = fmt.format("results", exp_id, run_id)
        ds = datasaver.dataset
        assert isinstance(ds, DataSet)
        assert ds.table_name == expected_name
        assert ds.name == name


@settings(deadline=None)
@given(wp=hst.one_of(hst.integers(), hst.floats(allow_nan=False), hst.text()))
@pytest.mark.usefixtures("empty_temp_db")
def test_setting_write_period(wp: float | str) -> None:
    new_experiment("firstexp", sample_name="no sample")
    meas = Measurement()
    meas.register_custom_parameter(name="dummy")

    if isinstance(wp, str):
        with pytest.raises(ValueError):
            meas.write_period = wp  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    elif wp < 1e-3:
        with pytest.raises(ValueError):
            meas.write_period = wp
    else:
        meas.write_period = wp
        assert meas._write_period == float(wp)

        with meas.run() as datasaver:
            assert datasaver.write_period == float(wp)


@settings(deadline=None)
@given(wp=hst.one_of(hst.integers(), hst.floats(allow_nan=False), hst.text()))
@pytest.mark.usefixtures("experiment")
def test_setting_write_period_from_config(wp: float | str) -> None:
    qc.config.dataset.write_period = wp

    if isinstance(wp, str) or wp < 1e-3:
        with pytest.raises(ValueError):
            Measurement()
    else:
        meas = Measurement()
        assert meas.write_period == float(wp)
        meas.register_custom_parameter(name="dummy")
        with meas.run() as datasaver:
            assert datasaver.write_period == float(wp)


@pytest.mark.parametrize("write_in_background", [True, False])
@pytest.mark.usefixtures("experiment")
def test_setting_write_in_background_from_config(write_in_background: bool) -> None:
    qc.config.dataset.write_in_background = write_in_background

    meas = Measurement()
    meas.register_custom_parameter(name="dummy")
    with meas.run() as datasaver:
        ds = datasaver.dataset
        assert isinstance(ds, DataSet)
        assert ds._writer_status.write_in_background is write_in_background


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize(
    "dataset_class", [DataSetType.DataSet, DataSetType.DataSetInMem]
)
def test_run_without_registered_parameters_raises(
    dataset_class: DataSetType,
) -> None:
    meas = Measurement()
    with (
        pytest.raises(RuntimeError, match="No parameters supplied"),
        meas.run(dataset_class=dataset_class),
    ):
        pass


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize(
    "dataset_class", [DataSetType.DataSet, DataSetType.DataSetInMem]
)
def test_changing_shapes_after_run_does_not_change_dataset(
    dataset_class: DataSetType,
) -> None:
    x = ManualParameter("x")
    y = ManualParameter("y")
    meas = Measurement()
    meas.register_parameter(x)
    meas.register_parameter(y, setpoints=(x,))
    shapes: Shapes = {"y": (2, 2)}
    meas.set_shapes(shapes)

    with meas.run(dataset_class=dataset_class) as datasaver:
        for i in range(4):
            datasaver.add_result((x, i), (y, i))

    # Reusing the shapes mapping, e.g. for a subsequent measurement, must not
    # change the description or the data of the dataset that has been recorded.
    shapes["y"] = (4,)

    ds = datasaver.dataset
    assert ds.description.shapes == {"y": (2, 2)}
    assert ds.get_parameter_data()["y"]["y"].shape == (2, 2)
    assert ds.cache.data()["y"]["y"].shape == (2, 2)


@pytest.mark.usefixtures("experiment")
def test_method_chaining(DAC: DummyInstrument) -> None:
    (
        Measurement()
        .register_parameter(DAC.ch1)
        .register_custom_parameter(name="freqax", label="Frequency axis", unit="Hz")
        .add_before_run((lambda: None), ())
        .add_after_run((lambda: None), ())
        .add_subscriber((lambda values, idx, state: None), state=[])
    )


@pytest.mark.usefixtures("experiment")
@settings(deadline=None, suppress_health_check=(HealthCheck.function_scoped_fixture,))
@given(words=hst.lists(elements=hst.text(), min_size=4, max_size=10))
def test_enter_and_exit_actions(DAC: DummyInstrument, words: list[str]) -> None:
    # we use a list to check that the functions executed
    # in the correct order

    def action(lst: list[str], word: str) -> None:
        lst.append(word)

    meas = Measurement()
    meas.register_parameter(DAC.ch1)

    testlist: list[str] = []

    splitpoint = round(len(words) / 2)
    for n in range(splitpoint):
        meas.add_before_run(action, (testlist, words[n]))
    for m in range(splitpoint, len(words)):
        meas.add_after_run(action, (testlist, words[m]))

    assert len(meas.enteractions) == splitpoint
    assert len(meas.exitactions) == len(words) - splitpoint

    with meas.run() as _:
        assert testlist == words[:splitpoint]

    assert testlist == words

    meas = Measurement()

    with pytest.raises(ValueError):
        meas.add_before_run(action, "no list!")
    with pytest.raises(ValueError):
        meas.add_after_run(action, testlist)


def test_subscriptions(
    experiment: Experiment, DAC: DummyInstrument, DMM: DummyInstrument
) -> None:
    """
    Test that subscribers are called at the moment the data is flushed to
    database

    Note that for the purpose of this test, flush_data_to_database method is
    called explicitly instead of waiting for the data to be flushed
    automatically after the write_period passes after a add_result call.
    """

    def collect_all_results(
        results: list[tuple[float, ...]],
        length: int,
        state: dict[int, list[tuple[float, ...]]],
    ) -> None:
        """
        Updates the *state* to contain all the *results* acquired
        during the experiment run
        """
        # Due to the fact that by default subscribers only hold 1 data value
        # in their internal queue, this assignment should work (i.e. not
        # overwrite values in the "state" object) assuming that at the start
        # of the experiment both the dataset and the *state* objects have
        # the same length.
        state[length] = results

    def collect_values_larger_than_7(
        results: list[tuple[float, ...]], length: int, state: list[float]
    ) -> None:
        """
        Appends to the *state* only the values from *results*
        that are larger than 7
        """
        for result_tuple in results:
            state += [value for value in result_tuple if value > 7]

    meas = Measurement(exp=experiment)
    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DMM.v1, setpoints=(DAC.ch1,))

    # key is the number of the result tuple,
    # value is the result tuple itself
    all_results_dict: dict[str, Any] = {}
    values_larger_than_7: list[float] = []

    meas.add_subscriber(collect_all_results, state=all_results_dict)
    assert len(meas.subscribers) == 1
    meas.add_subscriber(collect_values_larger_than_7, state=values_larger_than_7)
    assert len(meas.subscribers) == 2

    meas.write_period = 0.2

    with meas.run() as datasaver:
        # Assert that the measurement, runner, and datasaver
        # have added subscribers to the dataset
        ds = datasaver.dataset
        assert isinstance(ds, DataSet)
        assert len(ds.subscribers) == 2

        assert all_results_dict == {}
        assert values_larger_than_7 == []

        dac_vals_and_dmm_vals = list(zip(range(5), range(3, 8)))
        values_larger_than_7__expected = []

        for num in range(5):
            (dac_val, dmm_val) = dac_vals_and_dmm_vals[num]
            values_larger_than_7__expected += [
                val for val in (dac_val, dmm_val) if val > 7
            ]

            datasaver.add_result((DAC.ch1, dac_val), (DMM.v1, dmm_val))

            # Ensure that data is flushed to the database despite the write
            # period, so that the database triggers are executed, which in turn
            # add data to the queues within the subscribers
            datasaver.flush_data_to_database()

            # In order to make this test deterministic, we need to ensure that
            # just enough time has passed between the moment the data is
            # flushed to database and the "state" object (that is passed to
            # subscriber constructor) has been updated by the corresponding
            # subscriber's callback function. At the moment, there is no robust
            # way to ensure this. The reason is that the subscribers have
            # internal queue which is populated via a trigger call from the SQL
            # database, hence from this "main" thread it is difficult to say
            # whether the queue is empty because the subscriber callbacks have
            # already been executed or because the triggers of the SQL database
            # has not been executed yet.
            #
            # In order to overcome this problem, a special decorator is used to
            # wrap the assertions. This is going to ensure that some time is
            # given to the Subscriber threads to finish exhausting the queue.
            @retry_until_does_not_throw(
                exception_class_to_expect=AssertionError, delay=0.05, tries=200
            )
            def assert_states_updated_from_callbacks(
                num: int, expected_values: list[int]
            ) -> None:
                assert values_larger_than_7 == expected_values
                assert list(all_results_dict.keys()) == [
                    result_index for result_index in range(1, num + 1 + 1)
                ]

            assert_states_updated_from_callbacks(
                num=num,
                expected_values=values_larger_than_7__expected,
            )

    # Ensure that after exiting the "run()" context,
    # all subscribers get unsubscribed from the dataset
    assert len(ds.subscribers) == 0

    # Ensure that the triggers for each subscriber
    # have been removed from the database
    get_triggers_sql = "SELECT * FROM sqlite_master WHERE TYPE = 'trigger';"
    triggers = atomic_transaction(ds.conn, get_triggers_sql).fetchall()
    assert len(triggers) == 0


def test_subscribers_called_at_exiting_context_if_queue_is_not_empty(
    experiment: Experiment, DAC: DummyInstrument
) -> None:
    """
    Upon quitting the "run()" context, verify that in case the queue is
    not empty, the subscriber's callback is still called on that data.
    This situation is created by setting the minimum length of the queue
    to a number that is larger than the number of value written to the dataset.
    """

    def collect_x_vals(
        results: list[tuple[float]], length: int, state: list[float]
    ) -> None:
        """
        Collects first elements of results tuples in *state*
        """
        index_of_x = 0
        state += [res[index_of_x] for res in results]

    meas = Measurement(exp=experiment)
    meas.register_parameter(DAC.ch1)

    collected_x_vals: list[float] = []

    meas.add_subscriber(collect_x_vals, state=collected_x_vals)

    given_x_vals = [0, 1, 2, 3]

    with meas.run() as datasaver:
        # Set the minimum queue size of the subscriber to more that
        # the total number of values being added to the dataset;
        # this way the subscriber callback is not called before
        # we exit the "run()" context.
        ds = datasaver.dataset
        assert isinstance(ds, DataSet)
        subscriber = next(iter(ds.subscribers.values()))
        subscriber.min_queue_length = int(len(given_x_vals) + 1)

        for x in given_x_vals:
            datasaver.add_result((DAC.ch1, x))
            # Verify that the subscriber callback is not called yet
            assert collected_x_vals == []

    # Verify that the subscriber callback is finally called
    assert collected_x_vals == given_x_vals


def test_subscribers_called_for_all_data_points(
    experiment: Experiment, DAC: DummyInstrument, DMM: DummyInstrument
) -> None:
    N = random.randint(2000, 3000)

    def sub_get_x_vals(
        results: list[tuple[float, float]], length: int, state: list[float]
    ) -> None:
        """
        A list of all x values
        """
        state += [res[0] for res in results]

    def sub_get_y_vals(
        results: list[tuple[float, float]], length: int, state: list[float]
    ) -> None:
        """
        A list of all y values
        """
        state += [res[1] for res in results]

    meas = Measurement(exp=experiment)
    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DMM.v1, setpoints=(DAC.ch1,))
    xvals: list[float] = []
    yvals: list[float] = []

    meas.add_subscriber(sub_get_x_vals, state=xvals)
    meas.add_subscriber(sub_get_y_vals, state=yvals)

    given_xvals = range(N)
    given_yvals = range(1, N + 1)

    with meas.run() as datasaver:
        for x, y in zip(given_xvals, given_yvals):
            datasaver.add_result((DAC.ch1, x), (DMM.v1, y))

    assert xvals == list(given_xvals)
    assert yvals == list(given_yvals)


def test_subscribers_with_background_writing_not_supported(
    experiment: Experiment, DAC: DummyInstrument
) -> None:
    meas = Measurement(exp=experiment)
    meas.register_parameter(DAC.ch1)
    meas.add_subscriber(lambda results, length, state: None, state=[])
    no_of_runs = len(experiment)

    with (
        pytest.raises(NotImplementedError, match="written in the background"),
        meas.run(write_in_background=True),
    ):
        pass

    # the error is raised before the run is created
    assert len(experiment) == no_of_runs


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(
    breakpoint=hst.integers(min_value=1, max_value=19),
    write_period=hst.floats(min_value=0.1, max_value=1.5),
    set_values=hst.lists(elements=hst.floats(), min_size=20, max_size=20),
    get_values=hst.lists(elements=hst.floats(), min_size=20, max_size=20),
)
def test_datasaver_scalars(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    mocker: MockerFixture,
    set_values: list[float],
    get_values: list[float],
    breakpoint: int,
    write_period: float,
) -> None:
    no_of_runs = len(experiment)

    station = Station(DAC, DMM)

    meas = Measurement(station=station)
    meas.write_period = write_period

    assert meas.write_period == write_period

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DMM.v1, setpoints=(DAC.ch1,))

    # Drive the clock that the DataSaver uses for write_period by hand, so
    # that the outcome does not depend on how fast the machine runs the test.
    now = 0.0

    def fake_perf_counter() -> float:
        return now

    mocker.patch("qcodes.dataset.measurements.perf_counter", fake_perf_counter)

    with meas.run() as datasaver:
        for set_v, get_v in zip(set_values[:breakpoint], get_values[:breakpoint]):
            datasaver.add_result((DAC.ch1, set_v), (DMM.v1, get_v))

        assert datasaver._dataset.number_of_results == 0
        now += write_period * 1.1
        datasaver.add_result(
            (DAC.ch1, set_values[breakpoint]), (DMM.v1, get_values[breakpoint])
        )
        assert datasaver.points_written == breakpoint + 1

    assert datasaver.run_id == no_of_runs + 1

    with meas.run() as datasaver:
        with pytest.raises(ValueError):
            datasaver.add_result((DAC.ch2, 1), (DAC.ch2, 2))
        with pytest.raises(ValueError):
            datasaver.add_result((DMM.v1, 0))

    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    assert isinstance(ds.description.interdeps, FrozenInterDependencies_)

    loaded_ds = load_by_id(ds.run_id)

    assert isinstance(loaded_ds.description.interdeps, FrozenInterDependencies_)
    assert loaded_ds.description == ds.description

    # More assertions of setpoints, labels and units in the DB!


def test_datasaver_inst_metadata(
    experiment: Experiment, DAC_with_metadata: DummyInstrument, DMM: DummyInstrument
) -> None:
    """
    Check that additional instrument metadata is captured into the dataset snapshot
    """

    station = Station(DAC_with_metadata, DMM)

    meas = Measurement(station=station)
    meas.register_parameter(DAC_with_metadata.ch1)
    meas.register_parameter(DMM.v1, setpoints=(DAC_with_metadata.ch1,))

    with meas.run() as datasaver:
        for set_v in range(10):
            DAC_with_metadata.ch1.set(set_v)
            datasaver.add_result((DAC_with_metadata.ch1, set_v), (DMM.v1, DMM.v1.get()))
    assert datasaver.dataset.snapshot is not None
    station_snapshot = datasaver.dataset.snapshot["station"]
    assert station_snapshot["instruments"]["dummy_dac"]["metadata"] == {
        "dac": "metadata"
    }


def test_exception_happened_during_measurement_is_stored_in_dataset_metadata(
    experiment: Experiment,
) -> None:
    meas = Measurement()
    meas.register_custom_parameter(name="nodata")

    class SomeMeasurementException(Exception):
        pass

    dataset = None
    # `pytest.raises`` is used here instead of custom try-except for convenience
    with (  # noqa: PT012
        pytest.raises(SomeMeasurementException, match="foo") as e,
        meas.run() as datasaver,
    ):
        dataset = datasaver.dataset

        raise SomeMeasurementException("foo")
    assert dataset is not None
    metadata = dataset.metadata
    assert "measurement_exception" in metadata

    expected_exception_string = "".join(
        traceback.format_exception(e.type, e.value, e.tb)
    )
    exception_string = metadata["measurement_exception"]
    assert exception_string == expected_exception_string


@pytest.mark.parametrize("bg_writing", [True, False])
@settings(max_examples=10, deadline=None)
@given(N=hst.integers(min_value=2, max_value=500))
@pytest.mark.usefixtures("empty_temp_db")
def test_datasaver_arrays_lists_tuples(bg_writing: bool, N: int) -> None:
    new_experiment("firstexp", sample_name="no sample")

    meas = Measurement()

    meas.register_custom_parameter(name="freqax", label="Frequency axis", unit="Hz")
    meas.register_custom_parameter(
        name="signal",
        label="qubit signal",
        unit="Majorana number",
        setpoints=("freqax",),
    )

    with meas.run(write_in_background=bg_writing) as datasaver:
        freqax = np.linspace(1e6, 2e6, N)
        signal = np.random.default_rng().standard_normal(N)

        datasaver.add_result(("freqax", freqax), ("signal", signal))

    assert datasaver.points_written == N
    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    assert not ds.conn.atomic_in_progress

    with meas.run(write_in_background=bg_writing) as datasaver:
        freqax = np.linspace(1e6, 2e6, N)
        signal = np.random.default_rng().standard_normal(N - 1)

        with pytest.raises(ValueError):
            datasaver.add_result(("freqax", freqax), ("signal", signal))

    meas.register_custom_parameter(
        name="gate_voltage", label="Gate tuning potential", unit="V"
    )
    meas.unregister_parameter("signal")
    meas.register_custom_parameter(
        name="signal",
        label="qubit signal",
        unit="Majorana flux",
        setpoints=("freqax", "gate_voltage"),
    )

    # save arrays
    with meas.run(write_in_background=bg_writing) as datasaver:
        freqax = np.linspace(1e6, 2e6, N)
        signal1 = np.random.default_rng().standard_normal(N)

        datasaver.add_result(
            ("freqax", freqax), ("signal", signal1), ("gate_voltage", 0)
        )

    assert datasaver.points_written == N
    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    assert not ds.conn.atomic_in_progress

    # save lists
    with meas.run(write_in_background=bg_writing) as datasaver:
        freqax2 = np.linspace(1e6, 2e6, N).flatten().tolist()
        signal2 = np.random.default_rng().standard_normal(N).flatten().tolist()

        datasaver.add_result(
            ("freqax", freqax2), ("signal", signal2), ("gate_voltage", 0)
        )

    assert datasaver.points_written == N

    # save tuples
    with meas.run(write_in_background=bg_writing) as datasaver:
        freqax3 = tuple(np.linspace(1e6, 2e6, N).flatten().tolist())
        signal3 = tuple(np.random.default_rng().standard_normal(N).flatten().tolist())

        datasaver.add_result(
            ("freqax", freqax3), ("signal", signal3), ("gate_voltage", 0)
        )

    assert datasaver.points_written == N


@pytest.mark.parametrize("bg_writing", [True, False])
@settings(max_examples=10, deadline=None)
@given(N=hst.integers(min_value=2, max_value=500))
@pytest.mark.usefixtures("empty_temp_db")
def test_datasaver_numeric_and_array_paramtype(bg_writing: bool, N: int) -> None:
    """
    Test saving one parameter with 'numeric' paramtype and one parameter with
    'array' paramtype
    """
    new_experiment("firstexp", sample_name="no sample")

    meas = Measurement()

    meas.register_custom_parameter(
        name="numeric_1", label="Magnetic field", unit="T", paramtype="numeric"
    )
    meas.register_custom_parameter(
        name="array_1",
        label="Alazar signal",
        unit="V",
        paramtype="array",
        setpoints=("numeric_1",),
    )

    signal = np.random.default_rng().standard_normal(113)

    with meas.run(bg_writing) as datasaver:
        datasaver.add_result(("numeric_1", 3.75), ("array_1", signal))

    assert datasaver.points_written == 1
    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    assert ds.parameters is not None
    data = ds.get_parameter_data(*ds.parameters.split(","))
    assert (data["numeric_1"]["numeric_1"] == np.array([3.75])).all()
    assert np.allclose(data["array_1"]["array_1"], signal)


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("empty_temp_db")
def test_datasaver_numeric_after_array_paramtype(bg_writing: bool) -> None:
    """
    Test that passing values for 'array' parameter in `add_result` before
    passing values for 'numeric' parameter works.
    """
    new_experiment("firstexp", sample_name="no sample")

    meas = Measurement()

    meas.register_custom_parameter(
        name="numeric_1", label="Magnetic field", unit="T", paramtype="numeric"
    )
    meas.register_custom_parameter(
        name="array_1",
        label="Alazar signal",
        unit="V",
        paramtype="array",
        setpoints=("numeric_1",),
    )

    signal = np.random.default_rng().standard_normal(113)

    with meas.run(write_in_background=bg_writing) as datasaver:
        # it is important that first comes the 'array' data and then 'numeric'
        datasaver.add_result(("array_1", signal), ("numeric_1", 3.75))

    assert datasaver.points_written == 1
    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    assert ds.parameters is not None
    data = ds.get_parameter_data(*ds.parameters.split(","))
    assert (data["numeric_1"]["numeric_1"] == np.array([3.75])).all()
    assert np.allclose(data["array_1"]["array_1"], signal)


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_datasaver_foul_input(bg_writing: bool) -> None:
    meas = Measurement()

    meas.register_custom_parameter(
        "foul", label="something unnatural", unit="Fahrenheit"
    )

    foul_stuff = [Parameter("foul"), {1, 2, 3}]

    with meas.run(bg_writing) as datasaver:
        for ft in foul_stuff:
            with pytest.raises(ValueError):
                datasaver.add_result(("foul", ft))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


@settings(max_examples=10, deadline=None)
@given(N=hst.integers(min_value=2, max_value=50))
@pytest.mark.usefixtures("empty_temp_db")
@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
def test_datasaver_unsized_arrays(
    N: int, storage_type: Literal["numeric", "array"], bg_writing: bool
) -> None:
    new_experiment("firstexp", sample_name="no sample")

    meas = Measurement()

    meas.register_custom_parameter(
        name="freqax", label="Frequency axis", unit="Hz", paramtype=storage_type
    )
    meas.register_custom_parameter(
        name="signal",
        label="qubit signal",
        unit="Majorana number",
        setpoints=("freqax",),
        paramtype=storage_type,
    )
    # note that np.array(some_number) is not the same as the number
    # its also not an array with a shape. Check here that we handle it
    # correctly
    with meas.run(write_in_background=bg_writing) as datasaver:
        freqax = np.linspace(1e6, 2e6, N)
        rng = np.random.default_rng(0)
        signal = rng.standard_normal(N)
        for i in range(N):
            myfreq = np.array(freqax[i])
            assert myfreq.shape == ()
            mysignal = np.array(signal[i])
            assert mysignal.shape == ()
            datasaver.add_result(("freqax", myfreq), ("signal", mysignal))

    assert datasaver.points_written == N
    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    loaded_data = ds.get_parameter_data()["signal"]

    rng = np.random.default_rng(0)
    expected_signal = rng.standard_normal(N)
    expected_freqax = np.linspace(1e6, 2e6, N)

    if storage_type == "array":
        expected_freqax = expected_freqax.reshape((N, 1))
        expected_signal = expected_signal.reshape((N, 1))

    assert_allclose(loaded_data["freqax"], expected_freqax)
    assert_allclose(loaded_data["signal"], expected_signal)


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(
    N=hst.integers(min_value=5, max_value=6),
    M=hst.integers(min_value=4, max_value=5),
    seed=hst.integers(min_value=0, max_value=np.iinfo(np.uint32).max),
)
@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("param_type", ["np_array", "tuple", "list"])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
def test_datasaver_arrayparams(
    SpectrumAnalyzer: DummyInstrument,
    DAC: DummyInstrument,
    N: int,
    M: int,
    param_type: Literal["np_array", "tuple", "list"],
    storage_type: Literal["numeric", "array"],
    seed: int,
    bg_writing: bool,
) -> None:
    """
    Test that data is stored correctly for array parameters that
    return numpy arrays, lists and tuples. Stored both as arrays and
    numeric
    """

    if param_type == "list":
        spectrum = SpectrumAnalyzer.listspectrum
        spectrum_name = "dummy_SA_listspectrum"
    elif param_type == "tuple":
        spectrum = SpectrumAnalyzer.tuplespectrum
        spectrum_name = "dummy_SA_tuplespectrum"
    elif param_type == "np_array":
        spectrum = SpectrumAnalyzer.spectrum
        spectrum_name = "dummy_SA_spectrum"
    else:
        raise RuntimeError("Invalid storage_type")

    meas = Measurement()

    meas.register_parameter(spectrum, paramtype=storage_type)

    assert len(meas.parameters) == 2
    setpoint_paramspec = meas.parameters["dummy_SA_Frequency"]
    spectrum_paramspec = meas.parameters[str(spectrum)]
    assert setpoint_paramspec in meas._interdeps.dependencies[spectrum_paramspec]
    assert meas.parameters[str(spectrum)].type == storage_type
    assert meas.parameters["dummy_SA_Frequency"].type == storage_type

    # Now for a real measurement

    meas = Measurement()

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(spectrum, setpoints=[DAC.ch1], paramtype=storage_type)

    assert len(meas.parameters) == 3

    spectrum.npts = M

    collected_outputs = []
    with meas.run(write_in_background=bg_writing) as datasaver:
        for set_v in np.linspace(0, 0.01, N):
            output = spectrum.get()
            collected_outputs.append(output)
            datasaver.add_result((DAC.ch1, set_v), (spectrum, output))

    if storage_type == "numeric":
        assert datasaver.points_written == N * M
    elif storage_type == "array":
        assert datasaver.points_written == N

    expected_dac_data = np.repeat(np.linspace(0, 0.01, N), M)
    expected_freq_axis = np.tile(spectrum.setpoints[0], N)
    expected_output = np.array(collected_outputs).reshape(N * M)

    if storage_type == "array":
        expected_dac_data = expected_dac_data.reshape(N, M)
        expected_freq_axis = expected_freq_axis.reshape(N, M)
        expected_output = expected_output.reshape(N, M)

    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    data = ds.get_parameter_data()[spectrum_name]

    assert_allclose(data["dummy_dac_ch1"], expected_dac_data)
    assert_allclose(data["dummy_SA_Frequency"], expected_freq_axis)
    assert_allclose(data[spectrum_name], expected_output)


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(N=hst.integers(min_value=5, max_value=100))
@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
@pytest.mark.usefixtures("experiment")
def test_datasaver_array_parameters_channel(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    N: int,
    storage_type: Literal["numeric", "array"],
    bg_writing: bool,
) -> None:
    meas = Measurement()

    array_param = channel_array_instrument.A.dummy_array_parameter

    meas.register_parameter(array_param, paramtype=storage_type)

    assert len(meas.parameters) == 2
    dependency_name = "dummy_channel_inst_ChanA_array_setpoint_param_this_setpoint"
    dep_paramspec = meas.parameters[dependency_name]
    array_paramspec = meas.parameters[str(array_param)]
    assert dep_paramspec in meas._interdeps.dependencies[array_paramspec]
    assert meas.parameters[str(array_param)].type == storage_type
    assert meas.parameters[dependency_name].type == storage_type

    # Now for a real measurement

    meas = Measurement()

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(array_param, setpoints=[DAC.ch1], paramtype=storage_type)

    assert len(meas.parameters) == 3

    M = array_param.shape[0]

    with meas.run(write_in_background=bg_writing) as datasaver:
        for set_v in np.linspace(0, 0.01, N):
            datasaver.add_result((DAC.ch1, set_v), (array_param, array_param.get()))
    if storage_type == "numeric":
        n_points_written_expected = N * M
    elif storage_type == "array":
        n_points_written_expected = N
    else:
        raise RuntimeError("Unknown storage_type")

    assert datasaver.points_written == n_points_written_expected

    expected_params = (
        "dummy_dac_ch1",
        dependency_name,
        "dummy_channel_inst_ChanA_dummy_array_parameter",
    )
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    loaded_data = ds.get_parameter_data()[
        "dummy_channel_inst_ChanA_dummy_array_parameter"
    ]
    for param in expected_params:
        if storage_type == "array":
            expected_shape: tuple[int, ...] = (N, M)
        else:
            expected_shape = (N * M,)
        assert loaded_data[param].shape == expected_shape


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n=hst.integers(min_value=5, max_value=500))
@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
@pytest.mark.usefixtures("experiment")
def test_datasaver_parameter_with_setpoints(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    n: int,
    storage_type: Literal["numeric", "array"],
    bg_writing: bool,
) -> None:
    chan = channel_array_instrument.A
    param = chan.dummy_parameter_with_setpoints
    chan.dummy_n_points(n)
    chan.dummy_start(0)
    chan.dummy_stop(100)
    meas = Measurement()
    meas.register_parameter(param, paramtype=storage_type)

    assert len(meas.parameters) == 2
    dependency_name = "dummy_channel_inst_ChanA_dummy_sp_axis"

    dep_ps = meas.parameters[dependency_name]
    param_ps = meas.parameters[str(param)]

    assert dep_ps in meas._interdeps.dependencies[param_ps]
    assert meas.parameters[str(param)].type == storage_type
    assert meas.parameters[dependency_name].type == storage_type

    # Now for a real measurement
    with meas.run(write_in_background=bg_writing) as datasaver:
        param_data = param.get()
        datasaver.add_result((param, param_data))
    if storage_type == "numeric":
        expected_points_written = n
    elif storage_type == "array":
        expected_points_written = 1
    else:
        raise RuntimeError("Unknown storage_type")

    assert datasaver.points_written == expected_points_written

    expected_params = (
        dependency_name,
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints",
    )
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    loaded_data = ds.get_parameter_data()
    for param in expected_params:
        data = loaded_data["dummy_channel_inst_ChanA_dummy_parameter_with_setpoints"][
            param
        ]
        if storage_type == "array":
            assert data.shape == (expected_points_written, n)
        else:
            assert data.shape == (expected_points_written,)
    assert len(loaded_data) == 1

    subdata = loaded_data["dummy_channel_inst_ChanA_dummy_parameter_with_setpoints"]

    expected_dep_data = np.linspace(
        chan.dummy_start(), chan.dummy_stop(), chan.dummy_n_points()
    )
    expected_data = param_data
    if storage_type == "array":
        expected_dep_data = expected_dep_data.reshape((1, chan.dummy_n_points()))
        expected_data = expected_data.reshape((1, chan.dummy_n_points()))

    assert_allclose(subdata[dependency_name], expected_dep_data)
    assert_allclose(
        subdata["dummy_channel_inst_ChanA_dummy_parameter_with_setpoints"],
        expected_data,
    )


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n=hst.integers(min_value=5, max_value=500))
@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
@pytest.mark.usefixtures("experiment")
def test_datasaver_parameter_with_setpoints_explicitly_expanded(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    n: int,
    storage_type: Literal["numeric", "array"],
    bg_writing: bool,
) -> None:
    chan = channel_array_instrument.A
    param = chan.dummy_parameter_with_setpoints
    chan.dummy_n_points(n)
    chan.dummy_start(0)
    chan.dummy_stop(100)
    meas = Measurement()
    meas.register_parameter(param, paramtype=storage_type)

    assert len(meas.parameters) == 2
    dependency_name = "dummy_channel_inst_ChanA_dummy_sp_axis"

    dep_ps = meas.parameters[dependency_name]
    param_ps = meas.parameters[str(param)]

    assert dep_ps in meas._interdeps.dependencies[param_ps]
    assert meas.parameters[str(param)].type == storage_type
    assert meas.parameters[dependency_name].type == storage_type

    # Now for a real measurement
    with meas.run(write_in_background=bg_writing) as datasaver:
        param_data = param.get()
        datasaver.add_result(*expand_setpoints_helper(param, results=param_data))
    if storage_type == "numeric":
        expected_points_written = n
    elif storage_type == "array":
        expected_points_written = 1
    else:
        raise RuntimeError("Unknown storage_type")

    assert datasaver.points_written == expected_points_written

    expected_params = (
        dependency_name,
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints",
    )
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    loaded_data = ds.get_parameter_data()
    for param in expected_params:
        data = loaded_data["dummy_channel_inst_ChanA_dummy_parameter_with_setpoints"][
            param
        ]
        if storage_type == "array":
            assert data.shape == (expected_points_written, n)
        else:
            assert data.shape == (expected_points_written,)
    assert len(loaded_data) == 1

    subdata = loaded_data["dummy_channel_inst_ChanA_dummy_parameter_with_setpoints"]

    expected_dep_data = np.linspace(
        chan.dummy_start(), chan.dummy_stop(), chan.dummy_n_points()
    )
    expected_data = param_data
    if storage_type == "array":
        expected_dep_data = expected_dep_data.reshape((1, chan.dummy_n_points()))
        expected_data = expected_data.reshape((1, chan.dummy_n_points()))

    assert_allclose(subdata[dependency_name], expected_dep_data)
    assert_allclose(
        subdata["dummy_channel_inst_ChanA_dummy_parameter_with_setpoints"],
        expected_data,
    )


@pytest.mark.usefixtures("experiment")
def test_datasaver_parameter_with_setpoints_that_are_different_raises(
    channel_array_instrument: DummyChannelInstrument, DAC: DummyInstrument
) -> None:
    chan = channel_array_instrument.A
    param = chan.dummy_parameter_with_setpoints_2d
    chan.dummy_n_points(10)
    chan.dummy_n_points_2(20)
    chan.dummy_start(0)
    chan.dummy_stop(100)
    chan.dummy_start_2(5)
    chan.dummy_stop_2(7)
    meas = Measurement()
    meas.register_parameter(param)

    sp_param_1 = chan.dummy_sp_axis

    assert len(meas.parameters) == 3
    dependency_name = "dummy_channel_inst_ChanA_dummy_sp_axis"

    dep_ps = meas.parameters[dependency_name]
    param_ps = meas.parameters[str(param)]

    assert dep_ps in meas._interdeps.dependencies[param_ps]

    with (
        meas.run() as datasaver,
        pytest.raises(ValueError, match="Multiple distinct values found for"),
    ):
        # This fails because a 2D PWS expects 2D setpoints parameter values (ie a grid)
        datasaver.add_result((param, param.get()), (sp_param_1, sp_param_1.get()))


@pytest.mark.parametrize("bg_writing", [True, False])
@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n=hst.integers(min_value=5, max_value=500))
@pytest.mark.usefixtures("experiment")
def test_datasaver_parameter_with_setpoints_complex(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    n: int,
    bg_writing: bool,
) -> None:
    chan = channel_array_instrument.A
    param = chan.dummy_parameter_with_setpoints_complex
    chan.dummy_n_points(n)
    chan.dummy_start(0)
    chan.dummy_stop(100)
    meas = Measurement()
    meas.register_parameter(param, paramtype="array")

    assert len(meas.parameters) == 2

    dependency_name = "dummy_channel_inst_ChanA_dummy_sp_axis"

    dependent_parameter = meas.parameters[str(param)]
    indepdendent_parameter = meas.parameters[dependency_name]

    assert meas._interdeps.dependencies[dependent_parameter] == (
        indepdendent_parameter,
    )

    assert dependent_parameter.type == "array"
    assert indepdendent_parameter.type == "array"

    # Now for a real measurement
    with meas.run(write_in_background=bg_writing) as datasaver:
        param_data = param.get()
        datasaver.add_result((param, param_data))
    assert datasaver.points_written == 1

    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    datadict = ds.get_parameter_data()
    assert len(datadict) == 1
    subdata = datadict[
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints_complex"
    ]
    assert_allclose(
        subdata[dependency_name],
        np.linspace(
            chan.dummy_start(), chan.dummy_stop(), chan.dummy_n_points()
        ).reshape(1, chan.dummy_n_points()),
    )
    assert_allclose(
        subdata["dummy_channel_inst_ChanA_dummy_parameter_with_setpoints_complex"],
        param_data.reshape(1, chan.dummy_n_points()),
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n=hst.integers(min_value=5, max_value=500))
@pytest.mark.usefixtures("experiment")
def test_datasaver_parameter_with_setpoints_complex_explicitly_expanded(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    n: int,
    bg_writing: bool,
) -> None:
    chan = channel_array_instrument.A
    param = chan.dummy_parameter_with_setpoints_complex
    chan.dummy_n_points(n)
    chan.dummy_start(0)
    chan.dummy_stop(100)
    meas = Measurement()
    meas.register_parameter(param, paramtype="array")

    assert len(meas.parameters) == 2

    dependency_name = "dummy_channel_inst_ChanA_dummy_sp_axis"

    dependent_parameter = meas.parameters[str(param)]
    indepdendent_parameter = meas.parameters[dependency_name]

    assert meas._interdeps.dependencies[dependent_parameter] == (
        indepdendent_parameter,
    )

    assert dependent_parameter.type == "array"
    assert indepdendent_parameter.type == "array"

    # Now for a real measurement
    with meas.run(write_in_background=bg_writing) as datasaver:
        param_data = param.get()
        datasaver.add_result(*expand_setpoints_helper(param, results=param_data))
    assert datasaver.points_written == 1

    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    datadict = ds.get_parameter_data()
    assert len(datadict) == 1
    subdata = datadict[
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints_complex"
    ]
    assert_allclose(
        subdata[dependency_name],
        np.linspace(
            chan.dummy_start(), chan.dummy_stop(), chan.dummy_n_points()
        ).reshape(1, chan.dummy_n_points()),
    )
    assert_allclose(
        subdata["dummy_channel_inst_ChanA_dummy_parameter_with_setpoints_complex"],
        param_data.reshape(1, chan.dummy_n_points()),
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
@pytest.mark.usefixtures("experiment")
def test_datasaver_parameter_with_setpoints_missing_reg_raises(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    storage_type: Literal["numeric", "array"],
    bg_writing: bool,
) -> None:
    """
    Test that if for whatever reason new setpoints are added after
    registering but before adding this raises correctly
    """
    chan = channel_array_instrument.A
    param = chan.dummy_parameter_with_setpoints
    chan.dummy_n_points(11)
    chan.dummy_start(0)
    chan.dummy_stop(10)

    old_setpoints = param.setpoints
    param.setpoints = ()
    meas = Measurement()
    meas.register_parameter(param, paramtype=storage_type)

    param.setpoints = old_setpoints
    with meas.run(write_in_background=bg_writing) as datasaver:
        sp_param_name = "dummy_channel_inst_ChanA_dummy_sp_axis"
        match = re.escape(
            "Can not add result for parameter "
            f"{sp_param_name}, no such parameter registered "
            "with this measurement."
        )
        with pytest.raises(ValueError, match=match):
            datasaver.add_result(*expand_setpoints_helper(param))

    with meas.run(write_in_background=bg_writing) as datasaver:
        sp_param_name = "dummy_channel_inst_ChanA_dummy_sp_axis"
        match = re.escape(
            "Can not add result for parameter "
            f"{sp_param_name}, no such parameter registered "
            "with this measurement."
        )
        with pytest.raises(ValueError, match=match):
            datasaver.add_result((param, param.get()))


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
@pytest.mark.usefixtures("experiment")
def test_datasaver_parameter_with_setpoints_reg_but_missing_validator(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    storage_type: Literal["numeric", "array"],
    bg_writing: bool,
) -> None:
    """
    Test that if for whatever reason the setpoints are removed between
    registering and adding this raises correctly. This tests tests that
    the parameter validator correctly asserts this.
    """
    chan = channel_array_instrument.A
    param = chan.dummy_parameter_with_setpoints
    chan.dummy_n_points(11)
    chan.dummy_start(0)
    chan.dummy_stop(10)

    meas = Measurement()
    meas.register_parameter(param, paramtype=storage_type)

    param.setpoints = ()

    with (
        meas.run(write_in_background=bg_writing) as datasaver,
        pytest.raises(
            ValueError,
            match=r"Shape of output is not"
            r" consistent with setpoints."
            r" Output is shape "
            r"\(<qcodes.parameters.parameter."
            r"Parameter: dummy_n_points at "
            r"[0-9]+>,\) and setpoints are "
            r"shape \(\)', 'getting dummy_"
            r"channel_inst_ChanA_dummy_"
            r"parameter_with_setpoints",
        ),
    ):
        datasaver.add_result(*expand_setpoints_helper(param))

    with (
        meas.run(write_in_background=bg_writing) as datasaver,
        pytest.raises(
            ValueError,
            match=r"Shape of output is not"
            r" consistent with setpoints."
            r" Output is shape "
            r"\(<qcodes.parameters.parameter."
            r"Parameter: dummy_n_points at "
            r"[0-9]+>,\) and setpoints are "
            r"shape \(\)', 'getting dummy_"
            r"channel_inst_ChanA_dummy_"
            r"parameter_with_setpoints",
        ),
    ):
        datasaver.add_result((param, param.get()))


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
@pytest.mark.usefixtures("experiment")
def test_datasaver_parameter_with_setpoints_reg_but_missing(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    storage_type: Literal["numeric", "array"],
    bg_writing: bool,
) -> None:
    """
    Test that if for whatever reason the setpoints of a QCoDeS parameter are
    removed between registering that parameter with the Measurement and adding
    results for those setpoints, then then datasaver correctly raises.
    """
    chan = channel_array_instrument.A
    param = chan.dummy_parameter_with_setpoints
    chan.dummy_n_points(11)
    chan.dummy_start(0)
    chan.dummy_stop(10)

    someparam = Parameter("someparam", vals=vals.Arrays(shape=(10,)))
    old_setpoints = param.setpoints
    param.setpoints = (old_setpoints[0], someparam)

    meas = Measurement()
    meas.register_parameter(param, paramtype=storage_type)

    param.setpoints = old_setpoints
    with meas.run(write_in_background=bg_writing) as datasaver:
        match = re.escape("Can not add result, some required parameters are missing.")
        with pytest.raises(ValueError, match=match):
            datasaver.add_result(*expand_setpoints_helper(param))

    with meas.run(write_in_background=bg_writing) as datasaver:
        match = re.escape("Can not add result, some required parameters are missing.")
        with pytest.raises(ValueError, match=match):
            datasaver.add_result((param, param.get()))


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(N=hst.integers(min_value=5, max_value=100))
@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
@pytest.mark.parametrize("bg_writing", [True, False])
def test_datasaver_array_parameters_array(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    N: int,
    storage_type: Literal["numeric", "array"],
    bg_writing: bool,
) -> None:
    """
    Test that storing array parameters inside a loop works as expected
    """
    meas = Measurement()

    array_param = channel_array_instrument.A.dummy_array_parameter

    meas.register_parameter(array_param, paramtype=storage_type)

    assert len(meas.parameters) == 2
    dependency_name = "dummy_channel_inst_ChanA_array_setpoint_param_this_setpoint"
    dependency_ps = meas.parameters[dependency_name]
    array_param_ps = meas.parameters[str(array_param)]
    assert dependency_ps in meas._interdeps.dependencies[array_param_ps]
    assert meas.parameters[str(array_param)].type == storage_type
    assert meas.parameters[dependency_name].type == storage_type

    # Now for a real measurement

    meas = Measurement()

    meas.register_parameter(DAC.ch1, paramtype="numeric")
    meas.register_parameter(array_param, setpoints=[DAC.ch1], paramtype=storage_type)

    assert len(meas.parameters) == 3

    M = array_param.shape[0]
    dac_datapoints = np.linspace(0, 0.01, N)
    with meas.run(write_in_background=bg_writing) as datasaver:
        for set_v in dac_datapoints:
            datasaver.add_result((DAC.ch1, set_v), (array_param, array_param.get()))

    if storage_type == "numeric":
        expected_npoints = N * M
    elif storage_type == "array":
        expected_npoints = N
    else:
        raise RuntimeError("Unknown storage_type")

    assert datasaver.points_written == expected_npoints
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    loaded_data = ds.get_parameter_data()[
        "dummy_channel_inst_ChanA_dummy_array_parameter"
    ]

    data_num = loaded_data["dummy_dac_ch1"]
    assert len(data_num) == expected_npoints

    setpoint_arrays = loaded_data[dependency_name]
    data_arrays = loaded_data["dummy_channel_inst_ChanA_dummy_array_parameter"]
    assert len(setpoint_arrays) == expected_npoints
    assert len(data_arrays) == expected_npoints

    expected_dac_data = np.repeat(np.linspace(0, 0.01, N), M)
    expected_sp_data = np.tile(array_param.setpoints[0], N)
    expected_output = np.array([array_param.get() for _ in range(N)]).reshape(N * M)

    if storage_type == "array":
        expected_dac_data = expected_dac_data.reshape(N, M)
        expected_sp_data = expected_sp_data.reshape(N, M)
        expected_output = expected_output.reshape(N, M)

    assert_allclose(loaded_data["dummy_dac_ch1"], expected_dac_data)
    assert_allclose(loaded_data[dependency_name], expected_sp_data)
    assert_allclose(
        loaded_data["dummy_channel_inst_ChanA_dummy_array_parameter"], expected_output
    )

    if storage_type == "array":
        for data_array, setpoint_array in zip(data_arrays, setpoint_arrays):
            assert_array_equal(setpoint_array, np.linspace(5, 9, 5))
            assert_array_equal(data_array, np.array([2.0, 2.0, 2.0, 2.0, 2.0]))


@pytest.mark.parametrize("bg_writing", [True, False])
@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(N=hst.integers(min_value=5, max_value=500))
@pytest.mark.usefixtures("experiment")
def test_datasaver_complex_array_parameters_array(
    channel_array_instrument: DummyChannelInstrument,
    DAC: DummyInstrument,
    N: int,
    bg_writing: bool,
) -> None:
    """
    Test that storing a complex array parameters inside a loop with the sqlite
    Array type works as expected
    """
    meas = Measurement()

    array_param = channel_array_instrument.A.dummy_complex_array_parameter

    meas.register_parameter(array_param, paramtype="array")

    assert len(meas.parameters) == 2
    dependency_name = "dummy_channel_inst_ChanA_this_setpoint"

    dependent_parameter = meas.parameters[str(array_param)]
    indepdendent_parameter = meas.parameters[dependency_name]

    assert meas._interdeps.dependencies[dependent_parameter] == (
        indepdendent_parameter,
    )

    assert dependent_parameter.type == "array"
    assert indepdendent_parameter.type == "array"

    # Now for a real measurement

    meas = Measurement()

    meas.register_parameter(DAC.ch1, paramtype="numeric")
    meas.register_parameter(array_param, setpoints=[DAC.ch1], paramtype="array")

    assert len(meas.parameters) == 3

    M = array_param.shape[0]
    dac_datapoints = np.linspace(0, 0.01, N)
    with meas.run(write_in_background=bg_writing) as datasaver:
        for set_v in dac_datapoints:
            datasaver.add_result((DAC.ch1, set_v), (array_param, array_param.get()))
    assert datasaver.points_written == N
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    loaded_data = ds.get_parameter_data()[
        "dummy_channel_inst_ChanA_dummy_complex_array_parameter"
    ]
    data_num = loaded_data["dummy_dac_ch1"]
    assert data_num.shape == (N, M)

    param_name = "dummy_channel_inst_ChanA_dummy_complex_array_parameter"

    setpoint_arrays = loaded_data["dummy_channel_inst_ChanA_this_setpoint"]
    data_arrays = loaded_data[param_name]
    assert setpoint_arrays.shape == (N, M)
    assert data_arrays.shape == (N, M)

    for data_array, setpoint_array in zip(data_arrays, setpoint_arrays):
        assert_array_equal(setpoint_array, np.linspace(5, 9, 5))
        assert_array_equal(data_array, np.arange(5) - 1j * np.arange(5))


@pytest.mark.parametrize("bg_writing", [True, False])
def test_datasaver_multidim_array(experiment: Experiment, bg_writing: bool) -> None:
    """
    Test that inserting multidim parameters as arrays works as expected
    """
    meas = Measurement(experiment)
    size1 = 10
    size2 = 15

    {name: i for i, name in zip(range(4), ["x1", "x2", "y1", "y2"])}

    x1 = ManualParameter("x1")
    x2 = ManualParameter("x2")
    y1 = ManualParameter("y1")
    y2 = ManualParameter("y2")

    meas.register_parameter(x1, paramtype="array")
    meas.register_parameter(x2, paramtype="array")
    meas.register_parameter(y1, setpoints=[x1, x2], paramtype="array")
    meas.register_parameter(y2, setpoints=[x1, x2], paramtype="array")
    data = np.random.default_rng().random((4, size1, size2))
    expected = {
        "x1": data[0, :, :],
        "x2": data[1, :, :],
        "y1": data[2, :, :],
        "y2": data[3, :, :],
    }
    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result(
            (str(x1), expected["x1"]),
            (str(x2), expected["x2"]),
            (str(y1), expected["y1"]),
            (str(y2), expected["y2"]),
        )

    # We expect one "point" i.e. row in the DB to be written per top-level
    # parameter.
    assert datasaver.points_written == 2
    dataset = load_by_id(datasaver.run_id)
    assert isinstance(dataset, DataSet)
    loaded_data = dataset.get_parameter_data()
    for outerid in ("y1", "y2"):
        for innerid in ("x1", "x2", outerid):
            mydata = loaded_data[outerid][innerid]
            assert mydata.shape == (1, size1, size2)
            assert_array_equal(mydata[0], expected[innerid])


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("export", [True, False])
@pytest.mark.parametrize("export_type", [DataExportType.CSV, DataExportType.NETCDF])
def test_datasaver_export(
    experiment: Experiment,
    bg_writing: bool,
    tmp_path_factory: TempPathFactory,
    export: bool,
    export_type: DataExportType,
    mocker: MockerFixture,
) -> None:
    """
    Test export data to csv after measurement ends
    """
    meas = Measurement(experiment)
    size1 = 10
    size2 = 15

    x1 = ManualParameter("x1")
    x2 = ManualParameter("x2")
    y1 = ManualParameter("y1")
    y2 = ManualParameter("y2")

    meas.register_parameter(x1, paramtype="array")
    meas.register_parameter(x2, paramtype="array")
    meas.register_parameter(y1, setpoints=[x1, x2], paramtype="array")
    meas.register_parameter(y2, setpoints=[x1, x2], paramtype="array")
    data = np.random.default_rng().random((4, size1, size2))
    expected = {
        "x1": data[0, :, :],
        "x2": data[1, :, :],
        "y1": data[2, :, :],
        "y2": data[3, :, :],
    }

    tmp_path = tmp_path_factory.mktemp("export_from_config")
    path = str(tmp_path)

    mock_type = mocker.patch("qcodes.dataset.data_set_protocol.get_data_export_type")
    mock_path = mocker.patch("qcodes.dataset.data_set_protocol.get_data_export_path")
    mock_automatic = mocker.patch(
        "qcodes.dataset.measurements.get_data_export_automatic"
    )

    mock_type.return_value = export_type
    mock_path.return_value = tmp_path
    mock_automatic.return_value = export
    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result(
            (str(x1), expected["x1"]),
            (str(x2), expected["x2"]),
            (str(y1), expected["y1"]),
            (str(y2), expected["y2"]),
        )

    datasaver.dataset.add_metadata("metadata_added_after_export", 69)

    if export:
        expected_filename = f"qcodes_{datasaver.dataset.captured_run_id}_{datasaver.dataset.guid}.{export_type.value}"
        assert os.listdir(path) == [expected_filename]

        if export_type == DataExportType.NETCDF:
            xr_ds = xr.open_dataset(os.path.join(path, expected_filename))
            assert xr_ds.attrs["metadata_added_after_export"] == 69
    else:
        assert os.listdir(path) == []


@pytest.mark.parametrize("bg_writing", [True, False])
def test_datasaver_multidim_numeric(experiment: Experiment, bg_writing: bool) -> None:
    """
    Test that inserting multidim parameters as numeric works as expected
    """
    meas = Measurement(experiment)
    size1 = 10
    size2 = 15
    x1 = ManualParameter("x1")
    x2 = ManualParameter("x2")
    y1 = ManualParameter("y1")
    y2 = ManualParameter("y2")

    {name: i for i, name in zip(range(4), ["x1", "x2", "y1", "y2"])}

    meas.register_parameter(x1, paramtype="numeric")
    meas.register_parameter(x2, paramtype="numeric")
    meas.register_parameter(y1, setpoints=[x1, x2], paramtype="numeric")
    meas.register_parameter(y2, setpoints=[x1, x2], paramtype="numeric")
    data = np.random.default_rng().random((4, size1, size2))
    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result(
            (str(x1), data[0, :, :]),
            (str(x2), data[1, :, :]),
            (str(y1), data[2, :, :]),
            (str(y2), data[3, :, :]),
        )
    # The factor of 2 is due to there being 2 top-level params
    assert datasaver.points_written == 2 * (size1 * size2)
    dataset = load_by_id(datasaver.run_id)
    assert isinstance(dataset, DataSet)
    all_data = dataset.get_parameter_data()
    for outer in ("y1", "y2"):
        for inner in ("x1", "x2", outer):
            mydata = all_data[outer][inner]
            assert mydata.shape == (size1 * size2,)
            assert mydata.dtype == np.float64


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_datasaver_multidimarrayparameter_as_array(
    SpectrumAnalyzer: DummyInstrument, bg_writing: bool
) -> None:
    """
    Test that inserting multidim Arrrayparameters as array works as expected
    """
    array_param = SpectrumAnalyzer.multidimspectrum
    meas = Measurement()
    meas.register_parameter(array_param, paramtype="array")
    assert len(meas.parameters) == 4
    inserted_data = array_param.get()
    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result((array_param, inserted_data))

    assert datasaver.points_written == 1
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    expected_shape = (1, 100, 50, 20)
    loaded_data = ds.get_parameter_data()
    for i in range(3):
        data = loaded_data["dummy_SA_multidimspectrum"][f"dummy_SA_Frequency{i}"]
        aux_shape = list(expected_shape)
        aux_shape.pop(i + 1)

        assert data.shape == expected_shape
        for j in range(aux_shape[1]):
            for k in range(aux_shape[2]):
                # todo There should be a simpler way of doing this
                if i == 0:
                    mydata = data[0, :, j, k]
                elif i == 1:
                    mydata = data[0, j, :, k]
                elif i == 2:
                    mydata = data[0, j, k, :]
                else:
                    raise RuntimeError("Unknown dim")

                assert_array_equal(
                    mydata,
                    np.linspace(
                        array_param.start, array_param.stop, array_param.npts[i]
                    ),
                )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_datasaver_multidimarrayparameter_as_numeric(
    SpectrumAnalyzer: DummyInstrument, bg_writing: bool
) -> None:
    """
    Test that storing a multidim Array parameter as numeric unravels the
    parameter as expected.
    """

    array_param = SpectrumAnalyzer.multidimspectrum
    meas = Measurement()
    meas.register_parameter(array_param, paramtype="numeric")
    dims = len(array_param.shape)
    assert len(meas.parameters) == dims + 1

    points_expected = np.prod(array_param.npts)
    inserted_data = array_param.get()
    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result((array_param, inserted_data))

    assert datasaver.points_written == points_expected
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    # check setpoints

    expected_setpoints_vectors = (
        np.linspace(array_param.start, array_param.stop, array_param.npts[i])
        for i in range(dims)
    )
    expected_setpoints_matrix = np.meshgrid(*expected_setpoints_vectors, indexing="ij")
    expected_setpoints = tuple(
        setpoint_array.ravel() for setpoint_array in expected_setpoints_matrix
    )

    loaded_data = ds.get_parameter_data()

    for i in range(dims):
        data = loaded_data["dummy_SA_multidimspectrum"][f"dummy_SA_Frequency{i}"]
        assert len(data) == points_expected
        assert_allclose(data.squeeze(), expected_setpoints[i])
    data = loaded_data["dummy_SA_multidimspectrum"][
        "dummy_SA_multidimspectrum"
    ].squeeze()
    assert_allclose(data, inserted_data.ravel())


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_datasaver_multi_parameters_scalar(
    channel_array_instrument: DummyChannelInstrument, bg_writing: bool
) -> None:
    """
    Test that we can register multiparameters that are scalar.
    """
    meas = Measurement()
    param = channel_array_instrument.A.dummy_scalar_multi_parameter
    meas.register_parameter(param)
    assert len(meas.parameters) == len(param.shapes)
    assert set(meas.parameters.keys()) == set(param.full_names)

    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result((param, param()))

    assert datasaver.points_written == 2
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    assert ds.get_parameter_data()["dummy_channel_inst_ChanA_thisparam"][
        "dummy_channel_inst_ChanA_thisparam"
    ] == np.array([[0]])
    assert ds.get_parameter_data()["dummy_channel_inst_ChanA_thatparam"][
        "dummy_channel_inst_ChanA_thatparam"
    ] == np.array([[1]])


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_datasaver_multi_parameters_array(
    channel_array_instrument: DummyChannelInstrument, bg_writing: bool
) -> None:
    """
    Test that we can register multiparameters that are array like.
    """
    meas = Measurement()
    param = channel_array_instrument.A.dummy_multi_parameter
    meas.register_parameter(param)
    assert len(meas.parameters) == 3  # two params + 1D identical setpoints
    param_names = (
        "dummy_channel_inst_ChanA_multi_setpoint_param_this_setpoint",
        "dummy_channel_inst_ChanA_multi_setpoint_param_this",
        "dummy_channel_inst_ChanA_multi_setpoint_param_that",
    )
    assert set(meas.parameters.keys()) == set(param_names)
    this_ps = meas.parameters[param_names[1]]
    that_ps = meas.parameters[param_names[2]]
    sp_ps = meas.parameters[param_names[0]]
    assert sp_ps in meas._interdeps.dependencies[this_ps]
    assert sp_ps in meas._interdeps.dependencies[that_ps]

    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result((param, param()))
    assert datasaver.points_written == 2 * 5
    ds = load_by_id(datasaver.run_id)
    assert isinstance(ds, DataSet)
    setpts = np.arange(5, 10)

    np.testing.assert_array_equal(
        ds.get_parameter_data()[param_names[1]][param_names[0]], setpts
    )
    np.testing.assert_array_equal(
        ds.get_parameter_data()[param_names[2]][param_names[0]], setpts
    )

    this_read_data = ds.get_parameter_data()[param_names[1]][param_names[1]]
    that_read_data = ds.get_parameter_data()[param_names[2]][param_names[2]]
    np.testing.assert_array_equal(this_read_data, np.zeros(5))
    np.testing.assert_array_equal(that_read_data, np.ones(5))


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_datasaver_2d_multi_parameters_array(
    channel_array_instrument: DummyChannelInstrument, bg_writing: bool
) -> None:
    """
    Test that we can register multiparameters that are array like and 2D.
    """
    sp_name_1 = "dummy_channel_inst_ChanA_multi_2d_setpoint_param_this_setpoint"
    sp_name_2 = "dummy_channel_inst_ChanA_multi_2d_setpoint_param_that_setpoint"
    p_name_1 = "dummy_channel_inst_ChanA_this"
    p_name_2 = "dummy_channel_inst_ChanA_that"

    meas = Measurement()
    param = channel_array_instrument.A.dummy_2d_multi_parameter
    meas.register_parameter(param)
    assert len(meas.parameters) == 4  # two params + 2D identical setpoints
    param_names = (sp_name_1, sp_name_2, p_name_1, p_name_2)
    assert set(meas.parameters.keys()) == set(param_names)
    this_ps = meas.parameters[p_name_1]
    that_ps = meas.parameters[p_name_2]
    this_sp_ps = meas.parameters[sp_name_1]
    that_sp_ps = meas.parameters[sp_name_2]
    assert that_sp_ps in meas._interdeps.dependencies[this_ps]
    assert that_sp_ps in meas._interdeps.dependencies[that_ps]
    assert this_sp_ps in meas._interdeps.dependencies[this_ps]
    assert this_sp_ps in meas._interdeps.dependencies[that_ps]

    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result((param, param()))

    assert datasaver.points_written == 2 * 15
    ds = load_by_id(datasaver.run_id)

    # 30 points in each setpoint value list
    this_sp_val: npt.NDArray = np.array(
        reduce(list.__add__, [[n] * 3 for n in range(5, 10)], [])  # type: ignore[arg-type]
    )
    that_sp_val: npt.NDArray = np.array(
        reduce(list.__add__, [[n] for n in range(9, 12)], []) * 5  # type: ignore[arg-type]
    )

    assert isinstance(ds, DataSet)
    np.testing.assert_array_equal(
        ds.get_parameter_data()[p_name_1][sp_name_1], this_sp_val
    )
    np.testing.assert_array_equal(
        ds.get_parameter_data()[p_name_1][sp_name_2], that_sp_val
    )
    np.testing.assert_array_equal(
        ds.get_parameter_data()[p_name_2][sp_name_1], this_sp_val
    )
    np.testing.assert_array_equal(
        ds.get_parameter_data()[p_name_2][sp_name_2], that_sp_val
    )

    this_read_data = ds.get_parameter_data()[p_name_1][p_name_1]
    that_read_data = ds.get_parameter_data()[p_name_2][p_name_2]
    assert len(this_read_data) == 15
    assert len(that_read_data) == 15

    np.testing.assert_array_equal(this_read_data, np.zeros(15))
    np.testing.assert_array_equal(that_read_data, np.ones(15))


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array"])
@settings(deadline=None, max_examples=10)
@given(Ns=hst.lists(hst.integers(2, 10), min_size=2, max_size=5))
def test_datasaver_arrays_of_different_length(
    storage_type: Literal["numeric", "array"], Ns: list[int], bg_writing: bool
) -> None:
    """
    Test that we can save arrays of different length in a single call to
    datasaver.add_result
    """

    no_of_signals = len(Ns)

    meas = Measurement()
    meas.register_custom_parameter(
        "temperature", paramtype="numeric", label="Temperature", unit="K"
    )
    for n in range(no_of_signals):
        meas.register_custom_parameter(f"freqs{n}", paramtype=storage_type)
        meas.register_custom_parameter(
            f"signal{n}", paramtype=storage_type, setpoints=(f"freqs{n}", "temperature")
        )

    with meas.run(write_in_background=bg_writing) as datasaver:
        result_t = ("temperature", 70)
        result_freqs = [
            (f"freqs{n}", np.linspace(0, 1, Ns[n])) for n in range(no_of_signals)
        ]
        result_sigs = [
            (f"signal{n}", np.random.default_rng().standard_normal(Ns[n]))
            for n in range(no_of_signals)
        ]
        full_result: tuple[tuple[str, int | np.ndarray | str], ...] = tuple(
            result_freqs + result_sigs + [result_t]
        )
        datasaver.add_result(*full_result)

    ds = load_by_id(datasaver.run_id)

    assert isinstance(ds, DataSet)
    data = ds.get_parameter_data()

    assert list(data.keys()) == [f"signal{n}" for n in range(no_of_signals)]
    for n in range(no_of_signals):
        assert (data[f"signal{n}"]["temperature"] == np.array([70] * (Ns[n]))).all()


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_save_complex_num(
    complex_num_instrument: DummyInstrument, bg_writing: bool
) -> None:
    """
    Test that we can save various parameters mixed with complex parameters
    """

    # scalar complex parameter
    setparam = complex_num_instrument.setpoint
    param = complex_num_instrument.complex_num
    # array parameter
    arrayparam = complex_num_instrument.some_array
    # complex array parameter
    complexarrayparam = complex_num_instrument.some_complex_array
    some_complex_array_setpoints = complex_num_instrument.some_complex_array_setpoints

    meas = Measurement()
    meas.register_parameter(setparam, paramtype="numeric")
    meas.register_parameter(param, paramtype="complex", setpoints=(setparam,))
    meas.register_parameter(arrayparam, paramtype="array", setpoints=(setparam,))

    meas.register_parameter(some_complex_array_setpoints, paramtype="numeric")
    meas.register_parameter(
        complexarrayparam,
        paramtype="complex",
        setpoints=(setparam, some_complex_array_setpoints),
    )

    with meas.run(write_in_background=bg_writing) as datasaver:
        for i in range(10):
            setparam.set(i)
            datasaver.add_result(
                (setparam, setparam()),
                (param, param()),
                *expand_setpoints_helper(arrayparam),
                (some_complex_array_setpoints, some_complex_array_setpoints.get()),
                (complexarrayparam, complexarrayparam.get()),
            )

    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    data = ds.get_parameter_data()

    # scalar complex parameter
    setpoints_num = data["dummy_channel_inst_complex_num"][
        "dummy_channel_inst_setpoint"
    ]
    data_num = data["dummy_channel_inst_complex_num"]["dummy_channel_inst_complex_num"]

    assert_allclose(setpoints_num, np.arange(10))
    assert_allclose(data_num, np.arange(10) + 1j * np.arange(10))

    # array parameter
    setpoints1_array = data["dummy_channel_inst_some_array"][
        "dummy_channel_inst_setpoint"
    ]
    assert_allclose(setpoints1_array, np.repeat(np.arange(10), 5).reshape(10, 5))

    setpoints2_array = data["dummy_channel_inst_some_array"][
        "dummy_channel_inst_some_array_setpoints"
    ]

    assert_allclose(setpoints2_array, np.tile(np.arange(5), 10).reshape(10, 5))

    array_data = data["dummy_channel_inst_some_array"]["dummy_channel_inst_some_array"]

    assert_allclose(array_data, np.ones((10, 5)))

    # complex array parameter
    setpoints1_array = data["dummy_channel_inst_some_complex_array"][
        "dummy_channel_inst_setpoint"
    ]
    assert_allclose(setpoints1_array, np.repeat(np.arange(10), 5))

    setpoints2_array = data["dummy_channel_inst_some_complex_array"][
        "dummy_channel_inst_some_complex_array_setpoints"
    ]

    assert_allclose(setpoints2_array, np.tile(np.arange(5), 10))

    array_data = data["dummy_channel_inst_some_complex_array"][
        "dummy_channel_inst_some_complex_array"
    ]

    assert_allclose(array_data, np.ones(50) + 1j * np.ones(50))


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_save_and_reload_complex_standalone(
    complex_num_instrument: DummyInstrument, bg_writing: bool
) -> None:
    param = complex_num_instrument.complex_num
    complex_num_instrument.setpoint(1)
    Parameter("test", set_cmd=None, get_cmd=lambda: 1 + 1j, vals=vals.ComplexNumbers())
    meas = Measurement()
    meas.register_parameter(param)
    pval = param.get()
    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result((param, pval))
    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    data = ds.get_parameter_data()
    data_num = data["dummy_channel_inst_complex_num"]["dummy_channel_inst_complex_num"]
    assert_allclose(data_num, 1 + 1j)


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_save_complex_num_setpoints(
    complex_num_instrument: DummyInstrument, bg_writing: bool
) -> None:
    """
    Test that we can save a parameter with complex setpoints
    """
    setparam = complex_num_instrument.complex_setpoint
    param = complex_num_instrument.real_part
    meas = Measurement()
    meas.register_parameter(setparam, paramtype="complex")
    meas.register_parameter(param, paramtype="numeric", setpoints=(setparam,))

    with meas.run(write_in_background=bg_writing) as datasaver:
        for i in range(10):
            setparam.set(i + 1j * i)
            datasaver.add_result((setparam, setparam()), (param, param()))
    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    data = ds.get_parameter_data()
    setpoints_num = data["dummy_channel_inst_real_part"][
        "dummy_channel_inst_complex_setpoint"
    ]
    data_num = data["dummy_channel_inst_real_part"]["dummy_channel_inst_real_part"]

    assert_allclose(setpoints_num, np.arange(10) + 1j * np.arange(10))
    assert_allclose(data_num, np.arange(10))


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_save_complex_num_setpoints_array(
    complex_num_instrument: DummyInstrument, bg_writing: bool
) -> None:
    """
    Test that we can save an array parameter with complex setpoints
    """

    setparam = complex_num_instrument.complex_setpoint
    param = complex_num_instrument.some_array

    meas = Measurement()
    meas.register_parameter(setparam, paramtype="complex")
    meas.register_parameter(param, paramtype="array", setpoints=(setparam,))

    with meas.run(write_in_background=bg_writing) as datasaver:
        for i in range(10):
            setparam.set(i + 1j * i)
            datasaver.add_result(
                (setparam, setparam()), *expand_setpoints_helper(param)
            )
    ds = datasaver.dataset
    assert isinstance(ds, DataSet)
    data = ds.get_parameter_data()
    setpoints1 = data["dummy_channel_inst_some_array"][
        "dummy_channel_inst_complex_setpoint"
    ]
    setpoints2 = data["dummy_channel_inst_some_array"][
        "dummy_channel_inst_some_array_setpoints"
    ]
    data_num = data["dummy_channel_inst_some_array"]["dummy_channel_inst_some_array"]

    assert_allclose(
        setpoints1, np.repeat(np.arange(10) + 1j * np.arange(10), 5).reshape((10, 5))
    )
    assert_allclose(setpoints2, np.tile(np.arange(5), 10).reshape((10, 5)))

    assert_allclose(data_num, np.ones((10, 5)))


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_save_complex_as_num_raises(
    complex_num_instrument: DummyInstrument, bg_writing: bool
) -> None:
    setparam = complex_num_instrument.setpoint
    param = complex_num_instrument.complex_num
    meas = Measurement()
    meas.register_parameter(setparam, paramtype="numeric")
    meas.register_parameter(param, paramtype="numeric", setpoints=(setparam,))

    expected_msg = (
        "Parameter dummy_channel_inst_complex_num is of "
        'type "numeric", but got a result of '
        "type complex128"
    )

    with meas.run(write_in_background=bg_writing) as datasaver:
        setparam.set(0)
        with pytest.raises(ValueError, match=expected_msg):
            datasaver.add_result((setparam, setparam()), (param, param()))


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_save_numeric_as_complex_raises(
    complex_num_instrument: DummyInstrument, bg_writing: bool
) -> None:
    setparam = complex_num_instrument.setpoint
    param = complex_num_instrument.complex_num
    meas = Measurement()
    meas.register_parameter(setparam, paramtype="numeric")
    meas.register_parameter(param, paramtype="complex", setpoints=(setparam,))

    expected_msg = (
        "Parameter dummy_channel_inst_complex_num is of "
        'type "complex", but got a result of type int'
    )

    with meas.run(write_in_background=bg_writing) as datasaver:
        setparam.set(0)
        with pytest.raises(ValueError, match=expected_msg):
            datasaver.add_result((setparam, setparam()), (param, setparam()))


def test_parameter_inference(channel_array_instrument: DummyChannelInstrument) -> None:
    chan = channel_array_instrument.channels[0]
    # default values
    assert Measurement._infer_paramtype(chan.temperature, None) == "numeric"
    assert Measurement._infer_paramtype(chan.dummy_array_parameter, None) == "array"
    assert (
        Measurement._infer_paramtype(chan.dummy_parameter_with_setpoints, None)
        == "array"
    )
    assert Measurement._infer_paramtype(chan.dummy_multi_parameter, None) == "numeric"
    assert (
        Measurement._infer_paramtype(chan.dummy_scalar_multi_parameter, None)
        == "numeric"
    )
    assert (
        Measurement._infer_paramtype(chan.dummy_2d_multi_parameter, None) == "numeric"
    )
    assert Measurement._infer_paramtype(chan.dummy_text, None) == "text"
    assert Measurement._infer_paramtype(chan.dummy_complex, None) == "complex"

    # overwrite the default with sensible alternatives
    assert (
        Measurement._infer_paramtype(chan.dummy_array_parameter, "numeric") == "numeric"
    )
    assert (
        Measurement._infer_paramtype(chan.dummy_parameter_with_setpoints, "numeric")
        == "numeric"
    )
    assert Measurement._infer_paramtype(chan.dummy_multi_parameter, "array") == "array"
    assert (
        Measurement._infer_paramtype(chan.dummy_2d_multi_parameter, "array") == "array"
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.usefixtures("experiment")
def test_adding_parents(bg_writing: bool, DAC: DummyInstrument) -> None:
    """
    Test that we can register a DataSet as the parent of another DataSet
    as created by the Measurement
    """

    # The narrative of the test is that we do a measurement once, then learn
    # from the result of that where to measure next. We want to annotate the
    # second run as having the first run as predecessor

    meas = (
        Measurement()
        .register_parameter(DAC.ch1)
        .register_parameter(DAC.ch2, setpoints=[DAC.ch1])
    )

    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result((DAC.ch1, 0), (DAC.ch2, 1))

    parent_ds = datasaver.dataset

    meas = (
        Measurement()
        .register_parameter(DAC.ch1)
        .register_parameter(DAC.ch2, setpoints=[DAC.ch1])
        .register_parent(parent=parent_ds, link_type="predecessor")
    )

    with meas.run(write_in_background=bg_writing) as datasaver:
        datasaver.add_result((DAC.ch1, 1), (DAC.ch2, 2))

    child_ds = datasaver.dataset

    ds_links = child_ds.parent_dataset_links

    assert len(ds_links) == 1
    assert ds_links[0].tail == parent_ds.guid
    assert ds_links[0].head == child_ds.guid
    assert ds_links[0].edge_type == "predecessor"
