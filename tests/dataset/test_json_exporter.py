import copy
import json
from typing import TYPE_CHECKING, Any

import numpy as np

from qcodes.dataset.json_exporter import (
    export_data_as_json_heatmap,
    export_data_as_json_linear,
    json_template_heatmap,
    json_template_linear,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_export_data_as_json_linear(tmp_path: "Path") -> None:
    location = tmp_path / "linear.json"
    state = {"json": copy.deepcopy(json_template_linear)}
    state["json"]["x"]["name"] = "x"

    # the exporter is called with the results added since its previous call
    export_data_as_json_linear([(0, 10), (1, 11)], 2, state, str(location))
    export_data_as_json_linear([(2, 12)], 3, state, str(location))

    exported = json.loads(location.read_text())
    assert exported["type"] == "linear"
    assert exported["x"]["name"] == "x"
    assert exported["x"]["data"] == [0, 1, 2]
    assert exported["y"]["data"] == [10, 11, 12]
    assert json_template_linear["x"]["data"] == []


def test_export_data_as_json_linear_without_data(tmp_path: "Path") -> None:
    location = tmp_path / "linear.json"
    state = {"json": copy.deepcopy(json_template_linear)}

    export_data_as_json_linear([], 0, state, str(location))

    assert not location.exists()


def test_export_data_as_json_heatmap(tmp_path: "Path") -> None:
    location = tmp_path / "heatmap.json"
    xlen, ylen = 2, 3
    data: dict[str, Any] = {"xlen": xlen, "ylen": ylen, "location": 0}
    for axis in ("x", "y", "z"):
        data[axis] = np.full(xlen * ylen, None, dtype=object)
    state = {"json": copy.deepcopy(json_template_heatmap), "data": data}
    points = [(x, y, 10 * x + y) for x in range(xlen) for y in range(ylen)]

    # the exporter is called with the results added since its previous call
    # and the total number of results so far
    export_data_as_json_heatmap(points[:4], 4, state, str(location))
    export_data_as_json_heatmap(points[4:], 6, state, str(location))

    exported = json.loads(location.read_text())
    assert exported["type"] == "heatmap"
    assert exported["x"]["data"] == [0, 1]
    assert exported["y"]["data"] == [0, 1, 2]
    assert exported["z"]["data"] == [[0, 1, 2], [10, 11, 12]]
    assert json_template_heatmap["z"]["data"] == []
