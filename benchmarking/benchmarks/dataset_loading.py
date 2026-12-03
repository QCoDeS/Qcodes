"""
Benchmarks for the speed of loading data from the database used under the
QCoDeS dataset.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from typing import TYPE_CHECKING, ClassVar

import numpy as np

import qcodes
from qcodes.dataset import load_by_id
from qcodes.dataset.experiment_container import new_experiment
from qcodes.dataset.measurements import Measurement
from qcodes.dataset.sqlite.database import (
    _adapt_array,
    _adapt_complex,
    _convert_array,
    _convert_complex,
    _convert_numeric,
    initialise_database,
)
from qcodes.parameters import ManualParameter

if TYPE_CHECKING:
    from collections.abc import Callable

    from qcodes.dataset.data_set_protocol import ValuesType

_N_ROWS = 10_000
_N_ARRAY_POINTS = 100


def _values(paramtype: str) -> Callable[[int], ValuesType]:
    if paramtype == "numeric":
        return lambda i: 0.5 * i
    if paramtype == "complex":
        return lambda i: complex(i, -i)
    rng = np.random.default_rng(0)
    return lambda i: rng.random(_N_ARRAY_POINTS)


class GetParameterData:
    """
    Time loading all data of a completed dataset with ``get_parameter_data``.
    The dataset holds a numeric setpoint and a measured parameter of the given
    type, with ``_N_ROWS`` rows, and ``_N_ARRAY_POINTS`` points per row for
    array data.
    """

    params: ClassVar[list[str]] = ["numeric", "complex", "array"]
    param_names: ClassVar[list[str]] = ["paramtype"]
    timer = time.perf_counter

    def setup(self, paramtype: str) -> None:
        self.tmpdir = tempfile.mkdtemp()
        qcodes.config["core"]["db_location"] = os.path.join(self.tmpdir, "temp.db")
        qcodes.config["core"]["db_debug"] = False
        initialise_database()
        self.experiment = new_experiment("test-experiment", sample_name="test-sample")

        x = ManualParameter("x")
        y = ManualParameter("y")
        meas = Measurement(self.experiment)
        meas.register_parameter(x, paramtype="numeric")
        meas.register_parameter(y, setpoints=(x,), paramtype=paramtype)
        values = _values(paramtype)
        with meas.run() as datasaver:
            for i in range(_N_ROWS):
                datasaver.add_result((x, i), (y, values(i)))

        self.dataset = load_by_id(datasaver.run_id)

    def teardown(self, paramtype: str) -> None:
        self.dataset.conn.close()
        self.experiment.conn.close()
        shutil.rmtree(self.tmpdir)

    def time_get_parameter_data(self, paramtype: str) -> None:
        self.dataset.get_parameter_data()


class ConvertArray:
    """
    Time converting a single stored array value with ``n_points`` points
    back into an array. Sqlite calls this once per row and array parameter.
    """

    params: ClassVar[list[int]] = [1, 100, 10_000]
    param_names: ClassVar[list[str]] = ["n_points"]
    timer = time.perf_counter

    def setup(self, n_points: int) -> None:
        array = np.random.default_rng(0).random(n_points)
        self.stored = bytes(_adapt_array(array))

    def time_convert_array(self, n_points: int) -> None:
        _convert_array(self.stored)


class ConvertScalar:
    """
    Time converting a single stored complex or numeric value. Sqlite calls
    these once per row and parameter.
    """

    timer = time.perf_counter

    def setup(self) -> None:
        self.stored_complex = bytes(_adapt_complex(1 + 2j))

    def time_convert_complex(self) -> None:
        _convert_complex(self.stored_complex)

    def time_convert_numeric_integer(self) -> None:
        _convert_numeric(b"3.0")

    def time_convert_numeric_float(self) -> None:
        _convert_numeric(b"1.2345678901234")
