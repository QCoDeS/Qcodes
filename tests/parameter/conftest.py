from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import pytest
from typing_extensions import Sentinel

import qcodes.validators as vals
from qcodes.instrument_drivers.mock_instruments import DummyChannelInstrument
from qcodes.parameters import ParamDataType, Parameter, ParamRawDataType

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from qcodes.instrument import InstrumentBase
    from qcodes.metadatable import SnapshotUpdate

# typing_extensions 4.16 renamed Sentinel to sentinel (matching builtins.sentinel
# in Python 3.15) and kept Sentinel as a soft-deprecated alias. We still use
# Sentinel because pyright (as of 1.1.414) does not yet ship typeshed stubs
# that export typing_extensions.sentinel. Switch once it does.
NOT_PASSED = Sentinel("NOT_PASSED")


@pytest.fixture(params=(True, False, NOT_PASSED))
def snapshot_get(request: pytest.FixtureRequest) -> bool | NOT_PASSED:
    return request.param


@pytest.fixture(params=(True, False, NOT_PASSED))
def snapshot_value(request: pytest.FixtureRequest) -> bool | NOT_PASSED:
    return request.param


@pytest.fixture(params=(None, False, NOT_PASSED))
def get_cmd(
    request: pytest.FixtureRequest,
) -> Literal[False] | NOT_PASSED | None:
    return request.param


@pytest.fixture(params=(True, False, NOT_PASSED))
def get_if_invalid(request: pytest.FixtureRequest) -> bool | NOT_PASSED:
    return request.param


@pytest.fixture(params=("All", "Never", "Only_invalid", NOT_PASSED))
def update(
    request: pytest.FixtureRequest,
) -> SnapshotUpdate | NOT_PASSED:
    return request.param


@pytest.fixture(params=(True, False))
def cache_is_valid(request: pytest.FixtureRequest) -> bool:
    return request.param


@pytest.fixture(name="dummy_instrument")
def _make_dummy_instrument() -> Generator[DummyChannelInstrument, None, None]:
    instr = DummyChannelInstrument("dummy")
    yield instr
    instr.close()


class GettableParam(Parameter):
    """Parameter that keeps track of number of get operations"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._get_count = 0

    def get_raw(self) -> int:
        self._get_count += 1
        return 42


class BetterGettableParam(Parameter):
    """Parameter that keeps track of number of get operations,
    But can actually store values"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._get_count = 0

    def get_raw(self) -> Any:
        self._get_count += 1
        return self.cache.raw_value


class SettableParam(Parameter):
    """Parameter that keeps track of number of set operations"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._set_count = 0
        super().__init__(*args, **kwargs)

    def set_raw(self, value: Any) -> None:
        self._set_count += 1


class OverwriteGetParam(Parameter):
    """Parameter that overwrites get."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._value = 42
        self.set_count = 0
        self.get_count = 0

    def get(self) -> int:
        self.get_count += 1
        return self._value


class OverwriteSetParam(Parameter):
    """Parameter that overwrites set."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._value = 42
        self.set_count = 0
        self.get_count = 0

    # overwriting set is not allowed and raises at runtime, which is what
    # test_parameter_with_overwritten_set_raises checks
    def set(self, value: Any) -> None:  # ty: ignore[incompatible-method-override]
        self.set_count += 1
        self._value = value


class GetSetRawParameter(Parameter):
    """Parameter that implements get and set raw"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def get_raw(self) -> ParamRawDataType:
        return self.cache.raw_value

    def set_raw(self, value: ParamRawDataType) -> None:
        pass


class BookkeepingValidator[T](vals.Validator[T]):
    """
    Validator that keeps track of what it validates
    """

    def __init__(
        self, min_value: float = -float("inf"), max_value: float = float("inf")
    ) -> None:
        self.values_validated: list[T] = []

    def validate(self, value: T, context: str = "") -> None:
        self.values_validated.append(value)

    is_numeric = True


class MemoryParameter(Parameter):
    def __init__(self, get_cmd: Callable[[], Any] | None = None, **kwargs: Any) -> None:
        self.set_values: list[Any] = []
        self.get_values: list[Any] = []
        super().__init__(
            set_cmd=self.add_set_value, get_cmd=self.create_get_func(get_cmd), **kwargs
        )

    def add_set_value(self, value: ParamDataType) -> None:
        self.set_values.append(value)

    def create_get_func(
        self, func: Callable[[], ParamDataType] | None
    ) -> Callable[[], ParamDataType]:
        def get_func() -> ParamDataType:
            if func is not None:
                val = func()
            else:
                val = self.cache.raw_value
            self.get_values.append(val)
            return val

        return get_func


class VirtualParameter(Parameter):
    def __init__(self, name: str, param: Parameter, **kwargs: Any) -> None:
        self._param = param
        super().__init__(name=name, **kwargs)

    @property
    def underlying_instrument(self) -> InstrumentBase | None:
        return self._param.instrument

    def get_raw(self) -> ParamRawDataType:
        return self._param.get()


class NoName(NamedTuple): ...


class WithName(NamedTuple):
    name: str


blank_instruments = (
    None,  # no instrument at all
    NoName(),  # no .name
    WithName(""),  # blank .name
)


named_instrument = WithName("astro")


class ParameterMemory:
    def __init__(self) -> None:
        self._value: Any | None = None

    def get(self) -> ParamDataType:
        return self._value

    def set(self, value: ParamDataType) -> None:
        self._value = value

    def set_p_prefixed(self, val: int) -> None:
        self._value = f"PVAL: {val:d}"

    @staticmethod
    def parse_set_p(val: int) -> str:
        return f"{val:d}"

    @staticmethod
    def strip_prefix(val: str) -> int:
        return int(val[6:])
