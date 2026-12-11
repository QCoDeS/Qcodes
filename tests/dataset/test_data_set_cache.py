from __future__ import annotations

import threading
import weakref
from math import ceil
from string import ascii_uppercase
from typing import TYPE_CHECKING, Any, Literal

import hypothesis.strategies as hst
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import HealthCheck, given, settings

from qcodes.dataset.data_set_cache import _append_rows, _insert_into_data_dict
from qcodes.dataset.data_set_protocol import DataSetType
from qcodes.dataset.descriptions.detect_shapes import detect_shape_of_measurement
from qcodes.dataset.measurements import Measurement

if TYPE_CHECKING:
    from collections.abc import Callable

    from qcodes.dataset.data_set_protocol import ParameterData
    from qcodes.dataset.experiment_container import Experiment
    from qcodes.instrument_drivers.mock_instruments import (
        DummyChannelInstrument,
        DummyInstrument,
    )
    from qcodes.parameters import Parameter


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("set_shape", [True, False])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=11))
def test_cache_standalone(
    experiment: Experiment,
    DMM: DummyInstrument,
    n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    set_shape: bool,
    in_memory_cache: bool,
) -> None:
    meas1 = Measurement()
    meas1.register_parameter(DMM.v1)

    meas_parameters1 = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )
    pws_shape_1 = 10
    pws_shape_2 = 3
    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(pws_shape_1)
    channel_array_instrument.A.dummy_start_2(2)
    channel_array_instrument.A.dummy_stop_2(7)
    channel_array_instrument.A.dummy_n_points_2(pws_shape_2)

    if set_shape:
        meas1.set_shapes(
            {
                DMM.v1.full_name: (n_points,),
                channel_array_instrument.A.dummy_multi_parameter.full_names[0]: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_multi_parameter.full_names[1]: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[0]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[1]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[0]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[1]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter.full_names[0]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter.full_names[1]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter_2.full_names[0]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter_2.full_names[1]: (
                    n_points,
                    2,
                    7,
                ),
                channel_array_instrument.A.dummy_array_parameter.full_name: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_complex_array_parameter.full_name: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_complex.full_name: (n_points,),
                channel_array_instrument.A.dummy_parameter_with_setpoints.full_name: (
                    n_points,
                    pws_shape_1,
                ),
                channel_array_instrument.A.dummy_parameter_with_setpoints_complex.full_name: (
                    n_points,
                    pws_shape_1,
                ),
            }
        )

    for param in meas_parameters1:
        meas1.register_parameter(param)

    meas2 = Measurement()

    meas_parameters2 = (channel_array_instrument.A.dummy_parameter_with_setpoints_2d,)

    if set_shape:
        meas2.set_shapes(
            {meas_parameters2[0].full_name: (n_points, pws_shape_1, pws_shape_2)}
        )

    for param in meas_parameters2:
        meas2.register_parameter(param)

    with (
        meas1.run(
            write_in_background=bg_writing, in_memory_cache=in_memory_cache
        ) as datasaver1,
        meas2.run(
            write_in_background=bg_writing, in_memory_cache=in_memory_cache
        ) as datasaver2,
    ):
        dataset1 = datasaver1.dataset
        dataset2 = datasaver2.dataset
        _assert_parameter_data_is_identical(
            dataset1.get_parameter_data(), dataset1.cache.data()
        )
        _assert_parameter_data_is_identical(
            dataset2.get_parameter_data(), dataset2.cache.data()
        )
        for _ in range(n_points):
            meas_vals1 = [(param, param.get()) for param in meas_parameters1]

            datasaver1.add_result(*meas_vals1)
            datasaver1.flush_data_to_database(block=True)

            meas_vals2 = [(param, param.get()) for param in meas_parameters2]

            datasaver2.add_result(*meas_vals2)
            datasaver2.flush_data_to_database(block=True)

            _assert_parameter_data_is_identical(
                dataset1.get_parameter_data(),
                dataset1.cache.data(),
                shaped_partial=set_shape,
            )
            _assert_parameter_data_is_identical(
                dataset2.get_parameter_data(),
                dataset2.cache.data(),
                shaped_partial=set_shape,
            )
    _assert_parameter_data_is_identical(
        dataset1.get_parameter_data(), dataset1.cache.data()
    )
    if in_memory_cache is False:
        assert dataset1.cache._loaded_from_completed_ds is True
    assert dataset1.completed is True
    assert dataset1.cache.live is in_memory_cache
    _assert_parameter_data_is_identical(
        dataset2.get_parameter_data(), dataset2.cache.data()
    )
    if in_memory_cache is False:
        assert dataset2.cache._loaded_from_completed_ds is True
    assert dataset2.completed is True
    assert dataset1.cache.live is in_memory_cache


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("set_shape", [True, False])
@pytest.mark.parametrize("setpoints_type", ["text", "numeric"])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=5,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=11))
def test_cache_1d(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    setpoints_type: Literal["text", "numeric"],
    set_shape: bool,
    in_memory_cache: bool,
) -> None:
    setpoints_param, setpoints_values = _prepare_setpoints_1d(
        DAC, channel_array_instrument, n_points, setpoints_type
    )

    meas1 = Measurement()

    meas1.register_parameter(setpoints_param)

    meas_parameters1 = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )
    pws_shape_1 = 10
    pws_shape_2 = 3
    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(pws_shape_1)
    channel_array_instrument.A.dummy_start_2(2)
    channel_array_instrument.A.dummy_stop_2(7)
    channel_array_instrument.A.dummy_n_points_2(pws_shape_2)

    if set_shape:
        meas1.set_shapes(
            {
                DMM.v1.full_name: (n_points,),
                channel_array_instrument.A.dummy_multi_parameter.full_names[0]: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_multi_parameter.full_names[1]: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[0]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[1]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[0]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[1]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter.full_names[0]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter.full_names[1]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter_2.full_names[0]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter_2.full_names[1]: (
                    n_points,
                    2,
                    7,
                ),
                channel_array_instrument.A.dummy_array_parameter.full_name: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_complex_array_parameter.full_name: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_complex.full_name: (n_points,),
                channel_array_instrument.A.dummy_parameter_with_setpoints.full_name: (
                    n_points,
                    pws_shape_1,
                ),
                channel_array_instrument.A.dummy_parameter_with_setpoints_complex.full_name: (
                    n_points,
                    pws_shape_1,
                ),
            }
        )

    for param in meas_parameters1:
        meas1.register_parameter(param, setpoints=(setpoints_param,))

    meas2 = Measurement()

    meas2.register_parameter(setpoints_param)

    meas_parameters2 = (channel_array_instrument.A.dummy_parameter_with_setpoints_2d,)

    if set_shape:
        meas2.set_shapes(
            {meas_parameters2[0].full_name: (n_points, pws_shape_1, pws_shape_2)}
        )

    for param in meas_parameters2:
        meas2.register_parameter(param, setpoints=(setpoints_param,))

    with (
        meas1.run(
            write_in_background=bg_writing, in_memory_cache=in_memory_cache
        ) as datasaver1,
        meas2.run(
            write_in_background=bg_writing, in_memory_cache=in_memory_cache
        ) as datasaver2,
    ):
        dataset1 = datasaver1.dataset
        dataset2 = datasaver2.dataset
        _assert_parameter_data_is_identical(
            dataset1.get_parameter_data(), dataset1.cache.data()
        )
        _assert_parameter_data_is_identical(
            dataset2.get_parameter_data(), dataset2.cache.data()
        )
        for v in setpoints_values:
            setpoints_param.set(v)

            meas_vals1 = [(param, param.get()) for param in meas_parameters1]

            datasaver1.add_result((setpoints_param, v), *meas_vals1)
            datasaver1.flush_data_to_database(block=True)

            meas_vals2 = [(param, param.get()) for param in meas_parameters2]

            datasaver2.add_result((setpoints_param, v), *meas_vals2)
            datasaver2.flush_data_to_database(block=True)

            _assert_parameter_data_is_identical(
                dataset1.get_parameter_data(),
                dataset1.cache.data(),
                shaped_partial=set_shape,
            )
            _assert_parameter_data_is_identical(
                dataset2.get_parameter_data(),
                dataset2.cache.data(),
                shaped_partial=set_shape,
            )
    _assert_parameter_data_is_identical(
        dataset1.get_parameter_data(), dataset1.cache.data()
    )
    if in_memory_cache is False:
        assert dataset1.cache._loaded_from_completed_ds is True
    assert dataset1.completed is True
    assert dataset1.cache.live is in_memory_cache
    _assert_parameter_data_is_identical(
        dataset2.get_parameter_data(), dataset2.cache.data()
    )
    if in_memory_cache is False:
        assert dataset2.cache._loaded_from_completed_ds is True
    assert dataset2.completed is True
    assert dataset1.cache.live is in_memory_cache


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("setpoints_type", ["text", "numeric"])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=101))
def test_cache_1d_every_other_point(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    setpoints_type: Literal["text", "numeric"],
    in_memory_cache: bool,
) -> None:
    setpoints_param, setpoints_values = _prepare_setpoints_1d(
        DAC, channel_array_instrument, n_points, setpoints_type
    )

    meas = Measurement()

    meas.register_parameter(setpoints_param)

    meas_parameters = (
        DMM.v1,
        channel_array_instrument.A.temperature,
        channel_array_instrument.B.temperature,
    )
    for param in meas_parameters:
        meas.register_parameter(param, setpoints=(setpoints_param,))

    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        for i, v in enumerate(setpoints_values):
            setpoints_param.set(v)

            meas_vals = [(param, param.get()) for param in meas_parameters]

            if i % 2 == 0:
                datasaver.add_result((setpoints_param, v), *meas_vals)
            else:
                datasaver.add_result((setpoints_param, v), *meas_vals[0:2])
            datasaver.flush_data_to_database(block=True)
            data = dataset.cache.data()
            assert (
                len(
                    data["dummy_channel_inst_ChanA_temperature"][
                        "dummy_channel_inst_ChanA_temperature"
                    ]
                )
                == i + 1
            )
            assert (
                len(
                    data["dummy_channel_inst_ChanB_temperature"][
                        "dummy_channel_inst_ChanB_temperature"
                    ]
                )
                == i // 2 + 1
            )
            _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )
    if in_memory_cache is False:
        assert dataset.cache._loaded_from_completed_ds is True
    assert dataset.completed is True
    assert dataset.cache.live is in_memory_cache
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=5,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(
    n_points_outer=hst.integers(min_value=1, max_value=11),
    n_points_inner=hst.integers(min_value=1, max_value=11),
)
def test_cache_2d(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points_outer: int,
    n_points_inner: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    in_memory_cache: bool,
) -> None:
    meas = Measurement()

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DAC.ch2)

    meas_parameters = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )
    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(10)
    for param in meas_parameters:
        meas.register_parameter(param, setpoints=(DAC.ch1, DAC.ch2))
    n_rows_written = 0
    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        for v1 in np.linspace(-1, 1, n_points_outer):
            for v2 in np.linspace(-1, 1, n_points_inner):
                DAC.ch1.set(v1)
                DAC.ch2.set(v2)
                meas_vals = [(param, param.get()) for param in meas_parameters]

                datasaver.add_result((DAC.ch1, v1), (DAC.ch2, v2), *meas_vals)
                datasaver.flush_data_to_database(block=True)
                n_rows_written += 1
                data = dataset.cache.data()
                _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array", None])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(
    n_points_outer=hst.integers(min_value=1, max_value=11),
    n_points_inner=hst.integers(min_value=1, max_value=11),
)
def test_cache_2d_num_with_multiple_storage_types(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points_outer: int,
    n_points_inner: int,
    bg_writing: bool,
    storage_type: Literal["numeric", "array"] | None,
    in_memory_cache: bool,
) -> None:
    meas = Measurement()

    meas.register_parameter(DAC.ch1, paramtype=storage_type)
    meas.register_parameter(DAC.ch2, paramtype=storage_type)
    meas.register_parameter(
        DMM.v1, setpoints=(DAC.ch1, DAC.ch2), paramtype=storage_type
    )
    array_used = _array_param_used_in_tree(meas)
    n_rows_written = 0
    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        for v1 in np.linspace(-1, 1, n_points_outer):
            for v2 in np.linspace(-1, 1, n_points_inner):
                DAC.ch1.set(v1)
                DAC.ch2.set(v2)
                datasaver.add_result(
                    (DAC.ch1, v1), (DAC.ch2, v2), (DMM.v1, DMM.v1.get())
                )
                datasaver.flush_data_to_database(block=True)
                n_rows_written += 1
                data = dataset.cache.data()
                if array_used:
                    shape: tuple[int, ...] = (n_rows_written, 1)
                else:
                    shape = (n_rows_written,)
                assert data[DMM.v1.full_name][DMM.v1.full_name].shape == shape
                assert data[DMM.v1.full_name][DAC.ch1.full_name].shape == shape
                _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array", None])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=21))
def test_cache_1d_array_in_1d(
    experiment: Experiment,
    DAC: DummyInstrument,
    channel_array_instrument: DummyChannelInstrument,
    n_points: int,
    bg_writing: bool,
    storage_type: Literal["numeric", "array"] | None,
    in_memory_cache: bool,
) -> None:
    param = channel_array_instrument.A.dummy_array_parameter
    meas = Measurement()
    meas.register_parameter(DAC.ch1, paramtype=storage_type)
    meas.register_parameter(param, setpoints=(DAC.ch1,), paramtype=storage_type)
    array_used = _array_param_used_in_tree(meas)

    setpoint_name = "_".join((param.instrument.full_name, param.setpoint_names[0]))

    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        for i, v1 in enumerate(np.linspace(-1, 1, n_points)):
            datasaver.add_result((DAC.ch1, v1), (param, param.get()))
            datasaver.flush_data_to_database(block=True)
            data = dataset.cache.data()
            n_rows_written = i + 1
            if array_used:
                shape: tuple[int, ...] = (n_rows_written, param.shape[0])
            else:
                shape = (n_rows_written * param.shape[0],)
            assert data[param.full_name][DAC.ch1.full_name].shape == shape
            assert data[param.full_name][setpoint_name].shape == shape
            assert data[param.full_name][param.full_name].shape == shape
            _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array", None])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=21))
def test_cache_multiparam_in_1d(
    experiment: Experiment,
    DAC: DummyInstrument,
    channel_array_instrument: DummyChannelInstrument,
    n_points: int,
    bg_writing: bool,
    storage_type: Literal["numeric", "array"] | None,
    in_memory_cache: bool,
) -> None:
    param = channel_array_instrument.A.dummy_2d_multi_parameter
    meas = Measurement()
    meas.register_parameter(DAC.ch1, paramtype=storage_type)
    meas.register_parameter(param, setpoints=(DAC.ch1,), paramtype=storage_type)
    array_used = _array_param_used_in_tree(meas)

    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        for i, v1 in enumerate(np.linspace(-1, 1, n_points)):
            datasaver.add_result((DAC.ch1, v1), (param, param.get()))
            datasaver.flush_data_to_database(block=True)
            data = dataset.cache.data()
            n_rows_written = i + 1
            for j, subparam in enumerate(param.full_names):
                if array_used:
                    expected_shape = (n_rows_written,) + param.shapes[j]
                else:
                    expected_shape = (n_rows_written * np.prod(param.shapes[j]),)
                assert data[subparam][subparam].shape == expected_shape
                assert data[subparam][DAC.ch1.full_name].shape == expected_shape
                for setpoint_name in param.setpoint_full_names[j]:
                    assert data[subparam][setpoint_name].shape == expected_shape
            _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["array", None])
@pytest.mark.parametrize("outer_param_type", ["numeric", "text"])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=21))
def test_cache_complex_array_param_in_1d(
    experiment: Experiment,
    DAC: DummyInstrument,
    channel_array_instrument: DummyChannelInstrument,
    n_points: int,
    bg_writing: bool,
    storage_type: Literal["array"] | None,
    outer_param_type: Literal["numeric", "text"],
    in_memory_cache: bool,
) -> None:
    param = channel_array_instrument.A.dummy_complex_array_parameter
    meas = Measurement()
    if outer_param_type == "numeric":
        outer_param = DAC.ch1
        outer_setpoints: npt.NDArray | list[str] = np.linspace(-1, 1, n_points)
        outer_storage_type = storage_type
    else:
        outer_param = channel_array_instrument.A.dummy_text
        outer_setpoints = ["A", "B", "C", "D"]
        outer_storage_type = "text"
    meas.register_parameter(outer_param, paramtype=outer_storage_type)
    meas.register_parameter(param, setpoints=(outer_param,), paramtype=storage_type)
    array_used = _array_param_used_in_tree(meas)
    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        for i, v1 in enumerate(outer_setpoints):
            datasaver.add_result((outer_param, v1), (param, param.get()))
            datasaver.flush_data_to_database(block=True)
            data = dataset.cache.data()
            n_rows_written = i + 1

            if array_used:
                expected_shape = (n_rows_written, *param.shape)
            else:
                expected_shape = n_rows_written * np.prod(param.shape)
            assert data[param.full_name][param.full_name].shape == expected_shape
            assert data[param.full_name][outer_param.full_name].shape == expected_shape
            for setpoint_name in param.setpoint_full_names:
                assert data[param.full_name][setpoint_name].shape == expected_shape
            _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("setpoints_type", ["text", "numeric"])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=11))
def test_cache_1d_shape(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    setpoints_type: Literal["text", "numeric"],
    in_memory_cache: bool,
) -> None:
    setpoints_param, setpoints_values = _prepare_setpoints_1d(
        DAC, channel_array_instrument, n_points, setpoints_type
    )

    meas = Measurement()

    meas.register_parameter(setpoints_param)

    meas_parameters = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )
    pws_n_points = 10
    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(pws_n_points)

    expected_shapes = {
        "dummy_dmm_v1": (n_points,),
        "dummy_channel_inst_ChanA_multi_setpoint_param_this": (n_points, 5),
        "dummy_channel_inst_ChanA_multi_setpoint_param_that": (n_points, 5),
        "dummy_channel_inst_ChanA_thisparam": (n_points,),
        "dummy_channel_inst_ChanA_thatparam": (n_points,),
        "dummy_channel_inst_ChanA_this": (n_points, 5, 3),
        "dummy_channel_inst_ChanA_that": (n_points, 5, 3),
        "dummy_channel_inst_ChanA_this_5_3": (n_points, 5, 3),
        "dummy_channel_inst_ChanA_this_2_7": (n_points, 2, 7),
        "dummy_channel_inst_ChanA_dummy_array_parameter": (n_points, 5),
        "dummy_channel_inst_ChanA_dummy_complex_array_parameter": (n_points, 5),
        "dummy_channel_inst_ChanA_dummy_complex": (n_points,),
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints": (
            n_points,
            pws_n_points,
        ),
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints_complex": (
            n_points,
            pws_n_points,
        ),
    }

    for param in meas_parameters:
        meas.register_parameter(param, setpoints=(setpoints_param,))
    meas.set_shapes(detect_shape_of_measurement(meas_parameters, (n_points,)))
    n_points_measured = 0
    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        for v in setpoints_values:
            n_points_measured += 1
            setpoints_param.set(v)

            meas_vals = [(param, param.get()) for param in meas_parameters]

            datasaver.add_result((setpoints_param, v), *meas_vals)
            datasaver.flush_data_to_database(block=True)
            cache_data_trees = dataset.cache.data()
            param_data_trees = dataset.get_parameter_data()
            _assert_partial_cache_is_as_expected(
                cache_data_trees,
                expected_shapes,
                n_points_measured,
                param_data_trees,
                cache_correct=True,
            )
    cache_data_trees = dataset.cache.data()
    param_data_trees = dataset.get_parameter_data()

    _assert_completed_cache_is_as_expected(
        cache_data_trees, param_data_trees, flatten=False
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("cache_size", ["too_large", "correct", "too_small"])
@settings(
    deadline=None,
    max_examples=5,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(
    n_points_outer=hst.integers(min_value=1, max_value=11),
    n_points_inner=hst.integers(min_value=1, max_value=11),
    pws_n_points=hst.integers(min_value=1, max_value=11),
)
def test_cache_2d_shape(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points_outer: int,
    n_points_inner: int,
    pws_n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    cache_size: Literal["too_large", "correct", "too_small"],
) -> None:
    meas = Measurement()

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DAC.ch2)

    meas_parameters = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )

    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(pws_n_points)
    for param in meas_parameters:
        meas.register_parameter(param, setpoints=(DAC.ch1, DAC.ch2))

    if cache_size == "too_small":
        meas.set_shapes(
            detect_shape_of_measurement(
                meas_parameters, (ceil(n_points_outer / 2), n_points_inner)
            )
        )
    elif cache_size == "too_large":
        meas.set_shapes(
            detect_shape_of_measurement(
                meas_parameters, (n_points_outer * 2, n_points_inner)
            )
        )
    else:
        meas.set_shapes(
            detect_shape_of_measurement(
                meas_parameters, (n_points_outer, n_points_inner)
            )
        )

    expected_shapes = {
        "dummy_dmm_v1": (n_points_outer, n_points_inner),
        "dummy_channel_inst_ChanA_multi_setpoint_param_this": (
            n_points_outer,
            n_points_inner,
            5,
        ),
        "dummy_channel_inst_ChanA_multi_setpoint_param_that": (
            n_points_outer,
            n_points_inner,
            5,
        ),
        "dummy_channel_inst_ChanA_thisparam": (n_points_outer, n_points_inner),
        "dummy_channel_inst_ChanA_thatparam": (n_points_outer, n_points_inner),
        "dummy_channel_inst_ChanA_this": (n_points_outer, n_points_inner, 5, 3),
        "dummy_channel_inst_ChanA_that": (n_points_outer, n_points_inner, 5, 3),
        "dummy_channel_inst_ChanA_this_5_3": (n_points_outer, n_points_inner, 5, 3),
        "dummy_channel_inst_ChanA_this_2_7": (n_points_outer, n_points_inner, 2, 7),
        "dummy_channel_inst_ChanA_dummy_array_parameter": (
            n_points_outer,
            n_points_inner,
            5,
        ),
        "dummy_channel_inst_ChanA_dummy_complex_array_parameter": (
            n_points_outer,
            n_points_inner,
            5,
        ),
        "dummy_channel_inst_ChanA_dummy_complex": (n_points_outer, n_points_inner),
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints": (
            n_points_outer,
            n_points_inner,
            pws_n_points,
        ),
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints_complex": (
            n_points_outer,
            n_points_inner,
            pws_n_points,
        ),
    }

    if cache_size == "correct":
        assert meas._shapes == expected_shapes

    with meas.run(write_in_background=bg_writing) as datasaver:
        dataset = datasaver.dataset
        # Check that parameter data and cache data are indential for empty datasets
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        n_points_measured = 0
        for v1 in np.linspace(-1, 1, n_points_outer):
            for v2 in np.linspace(-1, 1, n_points_inner):
                n_points_measured += 1
                DAC.ch1.set(v1)
                DAC.ch2.set(v2)
                meas_vals = [(param, param.get()) for param in meas_parameters]

                datasaver.add_result((DAC.ch1, v1), (DAC.ch2, v2), *meas_vals)
                datasaver.flush_data_to_database(block=True)
                param_data_trees = dataset.get_parameter_data()
                cache_data_trees = dataset.cache.data()

                _assert_partial_cache_is_as_expected(
                    cache_data_trees,
                    expected_shapes,
                    n_points_measured,
                    param_data_trees,
                    cache_size == "correct",
                )
    cache_data_trees = dataset.cache.data()
    param_data_trees = dataset.get_parameter_data()
    _assert_completed_cache_is_as_expected(
        cache_data_trees,
        param_data_trees,
        flatten=cache_size == "too_small",
        clip=cache_size == "too_large",
    )


def _assert_completed_cache_is_as_expected(
    cache_data_trees: ParameterData,
    param_data_trees: ParameterData,
    flatten: bool = False,
    clip: bool = False,
) -> None:
    # there is a tiny round trip loss in accuracy
    # when serializing float types
    approx_kinds = ("f", "c")

    for outer_key, cache_data_tree in cache_data_trees.items():
        for inner_key, cache_data in cache_data_tree.items():
            if flatten:
                if cache_data.dtype.kind in approx_kinds:
                    np.testing.assert_array_almost_equal(
                        cache_data.flatten(),
                        param_data_trees[outer_key][inner_key].flatten(),
                    )
                else:
                    np.testing.assert_array_equal(
                        cache_data.flatten(),
                        param_data_trees[outer_key][inner_key].flatten(),
                    )
            elif clip:
                size = param_data_trees[outer_key][inner_key].size
                if cache_data.dtype.kind in approx_kinds:
                    np.testing.assert_array_almost_equal(
                        cache_data.ravel()[:size],
                        param_data_trees[outer_key][inner_key].ravel(),
                    )
                else:
                    np.testing.assert_array_equal(
                        cache_data.ravel()[:size],
                        param_data_trees[outer_key][inner_key].ravel(),
                    )
            elif cache_data.dtype.kind in approx_kinds:
                np.testing.assert_array_almost_equal(
                    cache_data, param_data_trees[outer_key][inner_key]
                )
            else:
                np.testing.assert_array_equal(
                    cache_data, param_data_trees[outer_key][inner_key]
                )


def _assert_partial_cache_is_as_expected(
    cache_data_trees: ParameterData,
    expected_shapes: dict[str, tuple[int, ...]],
    n_points_measured: int,
    param_data_trees: ParameterData,
    cache_correct: bool = True,
) -> None:
    assert sorted(cache_data_trees.keys()) == sorted(expected_shapes.keys())
    # there is a tiny round trip loss in accuracy
    # when serializing float types
    approx_kinds = ("f", "c")

    for outer_key, cache_data_tree in cache_data_trees.items():
        exshape = expected_shapes[outer_key]
        if len(exshape) > 2:
            array_shape = np.prod(exshape[2:])
        else:
            array_shape = 1

        for inner_key, cache_data in cache_data_tree.items():
            if cache_correct:
                assert cache_data.shape == exshape
            if cache_data.dtype.kind in approx_kinds:
                np.testing.assert_array_almost_equal(
                    cache_data.ravel()[: n_points_measured * array_shape],
                    param_data_trees[outer_key][inner_key].ravel()[
                        : n_points_measured * array_shape
                    ],
                )
            else:
                np.testing.assert_array_equal(
                    cache_data.ravel()[: n_points_measured * array_shape],
                    param_data_trees[outer_key][inner_key].ravel()[
                        : n_points_measured * array_shape
                    ],
                )


def _assert_parameter_data_is_identical(
    expected: dict[str, dict[str, np.ndarray]],
    actual: dict[str, dict[str, np.ndarray]],
    shaped_partial: bool = False,
) -> None:
    assert expected.keys() == actual.keys()
    # there is a tiny round trip loss in accuracy
    # when serializing float types
    approx_kinds = ("f", "c")

    for outer_key, outer_val in expected.items():
        expected_inner = outer_val
        actual_inner = actual[outer_key]
        assert expected_inner.keys() == actual_inner.keys()
        for inner_key in expected_inner:
            expected_np_array = expected_inner[inner_key]
            actual_np_array = actual_inner[inner_key]
            if shaped_partial:
                if len(expected_np_array.shape) > 1:
                    assert expected_np_array.shape[1:] == actual_np_array.shape[1:]
                if expected_np_array.dtype.kind in approx_kinds:
                    np.testing.assert_array_almost_equal(
                        expected_np_array.ravel(),
                        actual_np_array.ravel()[: expected_np_array.size],
                    )
                else:
                    np.testing.assert_array_equal(
                        expected_np_array.ravel(),
                        actual_np_array.ravel()[: expected_np_array.size],
                    )
            elif expected_np_array.dtype.kind in approx_kinds:
                np.testing.assert_array_almost_equal(
                    expected_np_array.ravel(), actual_np_array.ravel()
                )
            else:
                np.testing.assert_array_equal(
                    expected_np_array.ravel(), actual_np_array.ravel()
                )


@pytest.mark.parametrize(
    "dataset_class", [DataSetType.DataSet, DataSetType.DataSetInMem]
)
def test_cache_append_without_shape_does_not_copy_collected_data(
    experiment: Experiment, dataset_class: DataSetType
) -> None:
    meas = Measurement(exp=experiment)
    meas.register_custom_parameter("x")
    meas.register_custom_parameter("t", paramtype="array")
    meas.register_custom_parameter("y", paramtype="array", setpoints=("x", "t"))
    t = np.linspace(0, 1, 32)
    collected = []
    n_copies = 0
    before: npt.NDArray | None = None
    with meas.run(dataset_class=dataset_class) as datasaver:
        for i in range(100):
            y = np.full(32, float(i))
            collected.append(y)
            datasaver.add_result(("x", i), ("t", t), ("y", y))
            after = datasaver.dataset.cache.data()["y"]["y"]
            if before is not None:
                n_copies += not np.shares_memory(before, after)
            before = after
        dataset = datasaver.dataset
    # the buffer grows by a factor of 1.5: about log(100) / log(1.5) copies
    assert n_copies <= 12
    np.testing.assert_array_equal(
        dataset.cache.data()["y"]["y"].ravel(), np.concatenate(collected)
    )
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize(
    "dataset_class", [DataSetType.DataSet, DataSetType.DataSetInMem]
)
def test_cache_append_without_shape_promotes_dtype_and_keeps_input_arrays(
    experiment: Experiment, dataset_class: DataSetType
) -> None:
    meas = Measurement(exp=experiment)
    meas.register_custom_parameter("x", paramtype="array")
    meas.register_custom_parameter("y", paramtype="array", setpoints=("x",))
    # the values of x are views of a larger array, which must not be written to;
    # add_result copies them, so _append_rows is also tested on its own below
    source = np.arange(100.0)
    with meas.run(dataset_class=dataset_class) as datasaver:
        for i in range(20):
            y = np.full(4, i) if i < 10 else np.full(4, i + 0.5)
            datasaver.add_result(("x", source[4 * i : 4 * i + 4]), ("y", y))
        dataset = datasaver.dataset
    np.testing.assert_array_equal(source, np.arange(100.0))
    data = dataset.cache.data()["y"]
    np.testing.assert_array_equal(data["x"].ravel(), np.arange(80.0))
    assert data["y"].dtype == np.float64
    np.testing.assert_array_equal(
        data["y"].ravel(), np.repeat([i if i < 10 else i + 0.5 for i in range(20)], 4)
    )


def test_append_rows_does_not_write_to_arrays_it_did_not_allocate() -> None:
    # a view of the first rows of an array not allocated by _append_rows, with
    # spare rows behind it that the new values would fit into
    source = np.array(np.arange(40.0).reshape(10, 4))
    expected_source = source.copy()
    existing = source[:3]
    new_values = np.full((2, 4), -1.0)
    appended = _append_rows(existing, new_values)
    assert appended is not None
    np.testing.assert_array_equal(source, expected_source)
    assert not np.shares_memory(appended, source)
    np.testing.assert_array_equal(
        appended, np.append(expected_source[:3], new_values, axis=0)
    )


def _every_second_row(appended: npt.NDArray) -> npt.NDArray:
    buffer = appended.base
    assert isinstance(buffer, np.ndarray)
    buffer[2] = [5.0, 6.0]  # the spare row, so that the view has known values
    return buffer[::2]


@pytest.mark.parametrize(
    "make_view",
    [
        pytest.param(lambda appended: appended.T, id="transposed"),
        pytest.param(lambda appended: appended.view(np.int64), id="reinterpreted"),
        pytest.param(_every_second_row, id="strided"),
    ],
)
def test_append_rows_extends_only_the_array_it_returned_last(
    make_view: Callable[[npt.NDArray], npt.NDArray],
) -> None:
    # a buffer of 3 rows, 2 of them filled; each view starts at the first element
    # of the buffer and has as many rows as are filled, but another layout or dtype
    appended = _append_rows(np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]]))
    assert appended is not None
    view = make_view(appended)
    new_values = np.full((1, 2), 9, dtype=view.dtype)
    expected = np.append(view, new_values, axis=0)
    result = _append_rows(view, new_values)
    assert result is not None
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


def test_append_rows_extends_a_shared_array_only_once() -> None:
    # two caches holding the same array: only the first append may use the spare
    # rows behind it, the second must copy
    shared = _append_rows(np.zeros((1, 2)), np.ones((1, 2)))
    assert shared is not None
    first = _append_rows(shared, np.full((1, 2), 5.0))
    second = _append_rows(shared, np.full((1, 2), 7.0))
    assert first is not None and second is not None
    assert np.shares_memory(first, shared)
    assert not np.shares_memory(second, shared)
    np.testing.assert_array_equal(first, [[0, 0], [1, 1], [5, 5]])
    np.testing.assert_array_equal(second, [[0, 0], [1, 1], [7, 7]])
    np.testing.assert_array_equal(shared, [[0, 0], [1, 1]])


def test_append_rows_extends_a_shared_array_in_one_thread_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # two caches holding the same array that append from two threads: the first
    # thread is stopped after it has written its row, before it records the array
    # it returns; the second must copy instead of writing into the same row
    first_has_written = threading.Event()
    second_is_done = threading.Event()

    class _BufferTails(dict[int, weakref.ref[npt.NDArray]]):
        def __setitem__(self, key: int, value: weakref.ref[npt.NDArray]) -> None:
            if threading.current_thread().name == "first":
                first_has_written.set()
                second_is_done.wait(timeout=10)
            super().__setitem__(key, value)

    monkeypatch.setattr("qcodes.dataset.data_set_cache._buffer_tails", _BufferTails())
    shared = _append_rows(np.zeros((1, 2)), np.ones((1, 2)))
    assert shared is not None
    results: dict[str, npt.NDArray | None] = {}

    def append(value: float) -> None:
        name = threading.current_thread().name
        results[name] = _append_rows(shared, np.full((1, 2), value))

    first = threading.Thread(target=append, args=(5.0,), name="first")
    second = threading.Thread(target=append, args=(7.0,), name="second")
    first.start()
    assert first_has_written.wait(timeout=10)
    second.start()
    second.join(timeout=10)
    second_is_done.set()
    first.join(timeout=10)
    assert not first.is_alive() and not second.is_alive()

    in_first, in_second = results["first"], results["second"]
    assert in_first is not None and in_second is not None
    assert not np.shares_memory(in_first, in_second)
    np.testing.assert_array_equal(in_first, [[0, 0], [1, 1], [5, 5]])
    np.testing.assert_array_equal(in_second, [[0, 0], [1, 1], [7, 7]])
    np.testing.assert_array_equal(shared, [[0, 0], [1, 1]])


@pytest.mark.parametrize("tracked", [False, True], ids=["new_buffer", "in_place"])
@pytest.mark.parametrize("unit", ["D", "s"])
def test_insert_into_data_dict_rejects_timedelta_appended_to_datetime(
    tracked: bool, unit: str
) -> None:
    # np.result_type gives the datetime dtype for this pair, but np.append casts
    # with the rule "same_kind" and raises; an assignment would store the
    # duration as a date counted from 1970-01-01
    dates = np.array(["2026-01-01", "2026-01-02"], dtype=f"M8[{unit}]")
    if tracked:
        existing = _append_rows(dates[:1], dates[1:])
        assert existing is not None
    else:
        existing = dates
    new_values = np.array([1], dtype=f"m8[{unit}]")
    assert _append_rows(existing, new_values) is None
    with pytest.raises(TypeError, match="same_kind"):
        _insert_into_data_dict(existing, new_values, None, None)
    np.testing.assert_array_equal(existing, dates)
    # a cast that np.append accepts is still written into the buffer
    later = np.array(["2026-01-03"], dtype="M8[D]")
    data, _ = _insert_into_data_dict(existing, later, None, None)
    np.testing.assert_array_equal(data, np.append(dates, later, axis=0))
    assert data.dtype == dates.dtype
    assert isinstance(data.base, np.ndarray)


@pytest.mark.parametrize("tracked", [False, True], ids=["new_buffer", "in_place"])
def test_insert_into_data_dict_falls_back_where_the_append_into_a_buffer_fails(
    tracked: bool,
) -> None:
    # bytes that are not ASCII pass the dtype check of _append_rows for an array
    # of str, but raise UnicodeDecodeError when written into its buffer; as with
    # np.append, the result is an array of objects
    if tracked:
        existing = _append_rows(np.array(["a"]), np.array(["b"]))
        assert existing is not None
    else:
        existing = np.array(["a", "b"])
    new_values = np.array([b"\xff"])
    data, write_status = _insert_into_data_dict(existing, new_values, None, None)
    assert write_status is None
    assert data.dtype == object
    assert len(data) == 3
    for row, expected in zip(data, (["a"], ["b"], [b"\xff"])):
        np.testing.assert_array_equal(row, expected)
    np.testing.assert_array_equal(existing, ["a", "b"])


def test_insert_into_data_dict_appends_ascii_bytes_to_str_into_a_buffer() -> None:
    existing = np.array(["a", "b"])
    new_values = np.array([b"c"])
    data, _ = _insert_into_data_dict(existing, new_values, None, None)
    assert data.dtype == np.dtype("<U1")
    np.testing.assert_array_equal(data, np.append(existing, new_values, axis=0))
    assert isinstance(data.base, np.ndarray)


def _array_param_used_in_tree(measurement: Measurement) -> bool:
    found_array = False
    for paramspecbase in measurement.parameters.values():
        if paramspecbase.type == "array":
            found_array = True
    return found_array


def _prepare_setpoints_1d(
    DAC: DummyInstrument,
    channel_array_instrument: DummyChannelInstrument,
    n_points: int,
    setpoints_type: Literal["numeric", "text"],
) -> tuple[Parameter[Any], npt.NDArray[np.float64] | list[str]]:
    # The parameter is either numeric or text, matching the type of the returned
    # values. A union of the two parameter types would not allow calling ``set``
    # with the values since the type checker cannot relate the two return values.
    if setpoints_type == "numeric":
        setpoints_param = DAC.ch1
        setpoints_values = np.linspace(-1, 1, n_points)
    else:
        setpoints_param = channel_array_instrument.A.dummy_text
        setpoints_values = [
            j * (i + 1) for i, j in enumerate(ascii_uppercase * (n_points // 26 + 1))
        ][0:n_points]
    return setpoints_param, setpoints_values
