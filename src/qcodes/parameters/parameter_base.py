from __future__ import annotations

import collections.abc
import logging
import operator
import time
import warnings
from collections.abc import Iterator, MutableSet
from contextlib import contextmanager
from datetime import datetime
from functools import cached_property, wraps
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Protocol, overload

import numpy as np
from typing_extensions import TypedDict, TypeVar

from qcodes.metadatable import (
    Metadatable,
    MetadatableWithName,
    SnapshotUpdate,
    normalize_snapshot_update,
)
from qcodes.parameters import ParamSpecBase
from qcodes.utils import (
    DelegateAttributes,
    full_class,
    qcodes_abstractmethod,
)
from qcodes.validators import (
    Arrays,
    ComplexNumbers,
    Enum,
    Ints,
    Numbers,
    Strings,
    Validator,
)

from ..utils.types import NumberType
from . import parameter_access as _parameter_access
from .cache import _Cache, _CacheProtocol
from .named_repr import named_repr
from .permissive_range import permissive_range

# ParamDataType is legacy and has been replaced by a generic type variable
# ParamRawDataType reprecents the raw data type used in get_raw and set_raw
# and may be replaced by a generic type variable in the future
ParamDataType = Any
ParamRawDataType = Any

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence, Sized
    from types import TracebackType
    from typing import Concatenate, NotRequired

    from qcodes.dataset.data_set_protocol import ValuesType
    from qcodes.instrument import InstrumentBase
    from qcodes.logger.instrument_logger import InstrumentLoggerAdapter
# Cannot convert to PEP 695: uses default= which requires PEP 696 (Python 3.13+).
ParameterDataTypeVar = TypeVar("ParameterDataTypeVar", default=Any)
# Cannot convert to PEP 695: uses default= and covariant= which require PEP 696 (Python 3.13+).
# InstrumentTypeVar_co is a covariant type variable representing the instrument
# type associated with the parameter. It needs to be covariant to allow passing
# a Parameter bound to None or a specific instrument where the default is used in the type hint.
# Otherwise we see errors such as
# Type parameter "InstrumentType@ParameterBase" is invariant, but "None" is not the same as "InstrumentBase | None"
InstrumentTypeVar_co = TypeVar(
    "InstrumentTypeVar_co",
    bound="InstrumentBase | None",
    default="InstrumentBase | None",
    covariant=True,
)

LOG = logging.getLogger(__name__)


class _SetFunction[ValueT](Protocol):
    """
    Signature of the ``set`` method that ``ParameterBase`` generates by
    wrapping ``set_raw``. Unlike ``Callable[..., None]`` this keeps the type
    of the value so that ``parameter.set(value)`` is type checked in the same
    way as ``parameter(value)``.
    """

    def __call__(self, value: ValueT, **kwargs: Any) -> None: ...


class _SetParamContext:
    """
    This class is returned by the ``set_to`` method of parameter

    Example usage:

    >>> v = dac.voltage()
    >>> with dac.voltage.set_to(-1):
        ...     # Do stuff with the DAC output set to -1 V.
        ...
    >>> assert abs(dac.voltage() - v) <= tolerance

    """

    def __init__(
        self,
        parameter: ParameterBase,
        value: ParamDataType,
        allow_changes: bool = False,
    ):
        self._parameter: ParameterBase = parameter
        self._value = value
        self._allow_changes = allow_changes
        self._original_value = None
        self._original_settable: bool | None = None

    def __enter__(self) -> None:
        self._original_value = self._parameter.cache()

        if self._original_value != self._value:
            self._parameter.set(self._value)

        if not self._allow_changes:
            self._original_settable = self._parameter.settable
            self._parameter._settable = False

    def __exit__(
        self,
        typ: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if not self._allow_changes:
            assert self._original_settable is not None
            self._parameter._settable = self._original_settable

        if self._parameter.cache() != self._original_value:
            try:
                self._parameter.set(self._original_value)
            except Exception:
                # Likely an uninitialized Parameter
                LOG.info(
                    "Encountered an exception setting the original value "
                    "when exiting set_to context of "
                    f"{self._parameter.full_name}",
                    exc_info=True,
                )


def invert_val_mapping(val_mapping: Mapping[Any, Any]) -> dict[Any, Any]:
    """Inverts the value mapping dictionary for allowed parameter values"""
    return {v: k for k, v in val_mapping.items()}


class ParameterBaseKWArgs(
    TypedDict, Generic[ParameterDataTypeVar, InstrumentTypeVar_co]
):
    """
    This TypedDict defines the type of the kwargs that can be passed to
    the ``ParameterBase`` class.

    A subclass of ``ParameterBase`` should take
    ``**kwargs: Unpack[ParameterBaseKWArgs]`` as input and forward this to
    the super class to ensure that it can accept all the arguments
    defined here.
    """

    instrument: NotRequired[InstrumentTypeVar_co]
    """
    The instrument this parameter belongs to, if any.
    """
    snapshot_get: NotRequired[bool]
    """
    False prevents any update to the parameter during a snapshot,
    even if the snapshot was called with ``update=True``.
    Default True.
    """
    metadata: NotRequired[Mapping[Any, Any] | None]
    """
    Additional static metadata to add to this
    parameter's JSON snapshot.
    """
    step: NotRequired[float | None]
    """
    Max increment of parameter value.
    Larger changes are broken into multiple steps this size.
    When combined with delays, this acts as a ramp.
    """
    scale: NotRequired[float | Iterable[float] | None]
    """
    Scale to multiply value with before performing set.
    The internally multiplied value is stored in
    ``cache.raw_value``. Can account for a voltage divider.
    """
    offset: NotRequired[float | Iterable[float] | None]
    """
    Compensate for a parameter specific offset.
    get value = raw value - offset.
    set value = argument + offset.
    """
    inter_delay: NotRequired[float]
    """
    Minimum time (in seconds) between successive sets.
    If the previous set was less than this, it will wait until the
    condition is met. Can be set to 0 to go maximum speed with
    no errors.
    """
    post_delay: NotRequired[float]
    """
    Time (in seconds) to wait after the *start* of each set,
    whether part of a sweep or not. Can be set to 0 to go maximum
    speed with no errors.
    """
    val_mapping: NotRequired[Mapping[Any, Any] | None]
    """
    A bidirectional map of data/readable values to instrument codes,
    expressed as a dict: ``{data_val: instrument_code}``.
    """
    get_parser: NotRequired[Callable[..., Any] | None]
    """
    Function to transform the response from get to the final
    output value. See also ``val_mapping``.
    """
    set_parser: NotRequired[Callable[..., Any] | None]
    """
    Function to transform the input set value to an encoded
    value sent to the instrument. See also ``val_mapping``.
    """
    snapshot_value: NotRequired[bool]
    """
    False prevents parameter value to be stored in the snapshot.
    Useful if the value is large. Default True.
    """
    snapshot_exclude: NotRequired[bool]
    """
    True prevents parameter to be included in the snapshot.
    Useful if there are many of the same parameter which are
    clogging up the snapshot. Default False.
    """
    max_val_age: NotRequired[float | None]
    """
    The max time (in seconds) to trust a saved value obtained
    from ``cache.get`` (or ``get_latest``). If this parameter has not
    been set or measured more recently than this, perform an
    additional measurement.
    """
    vals: NotRequired[Validator[Any] | None]
    """
    A Validator object for this parameter.
    """
    abstract: NotRequired[bool | None]
    """
    Specifies if this parameter is abstract or not. Default is False.
    If the parameter is 'abstract', it *must* be overridden by a
    non-abstract parameter before the instrument containing this
    parameter can be instantiated.
    """
    bind_to_instrument: NotRequired[bool]
    """
    Should the parameter be registered as a delegate attribute
    on the instrument passed via the instrument argument.
    """
    register_name: NotRequired[str | None]
    """
    Specifies if the parameter should be registered in datasets
    using a different name than the parameter's ``full_name``.
    """
    on_set_callback: NotRequired[
        Callable[[ParameterBase, ParameterDataTypeVar], None] | None
    ]
    """
    Callback called when the parameter value is set.
    """


# The four helpers below convert between a parameter value and its raw
# counterpart. They are deliberately duck typed: they assume that the caller
# does not set ``scale``/``offset`` unless the data type is numeric, and either
# check for an iterable up front or fall back on catching ``TypeError``.
# Taking and returning ``Any`` keeps that boundary explicit, and keeps the
# generic ``ParameterDataTypeVar`` out of the arithmetic.


_CONVERSION_KIND: dict[Callable[[Any, Any], Any], str] = {
    operator.mul: "scale",
    operator.truediv: "scale",
    operator.add: "offset",
    operator.sub: "offset",
}


def _apply_elementwise(
    value: Any,
    conversion: Iterable[float],
    operation: Callable[[Any, Any], Any],
) -> tuple[Any, ...]:
    """Combine ``value`` and ``conversion`` element by element.

    Args:
        value: The (iterable) value to convert.
        conversion: The scale or offset to apply, one element per value.
        operation: The arithmetic operation to apply to each pair of elements.
            The operation also determines the name of the conversion used in
            the error message.

    Returns:
        The converted values.

    Raises:
        ValueError: If ``value`` and ``conversion`` are of different length.

    """
    try:
        return tuple(
            operation(val, sub_value)
            for val, sub_value in zip(value, conversion, strict=True)
        )
    except ValueError as err:
        kind = _CONVERSION_KIND[operation]
        raise ValueError(
            f"Cannot apply {kind} of length {_length_for_error(conversion)} "
            f"to a value of length {_length_for_error(value)}."
        ) from err


def _length_for_error(obj: Any) -> str:
    """The length of ``obj`` for use in an error message."""
    if isinstance(obj, collections.abc.Sized):
        return str(len(obj))
    return "unknown"


def _scale_raw_value(raw_value: Any, scale: float | Iterable[float]) -> Any:
    """Multiply a value by ``scale`` on the way to the instrument."""
    if isinstance(scale, collections.abc.Iterable):
        # Scale contains multiple elements, one for each value
        return _apply_elementwise(raw_value, scale, operator.mul)
    if isinstance(raw_value, collections.abc.Sequence):
        # Multiplying a sequence by a number repeats it rather than
        # scaling its elements, so these must be handled element wise.
        return tuple(val * scale for val in raw_value)
    # Use single scale for all values
    return raw_value * scale


def _offset_raw_value(raw_value: Any, offset: float | Iterable[float]) -> Any:
    """Add ``offset`` to a value on the way to the instrument."""
    if isinstance(offset, collections.abc.Iterable):
        # offset contains multiple elements, one for each value
        return _apply_elementwise(raw_value, offset, operator.add)
    if isinstance(raw_value, collections.abc.Sequence):
        # Adding a number to a sequence is an error, so these must be
        # handled element wise.
        return tuple(val + offset for val in raw_value)
    # Use single offset for all values
    return raw_value + offset


def _unoffset_value(value: Any, offset: float | Iterable[float]) -> Any:
    """Subtract ``offset`` from a value coming back from the instrument."""
    try:
        return value - offset
    except TypeError:
        if isinstance(offset, collections.abc.Iterable):
            # offset contains multiple elements, one for each value
            return _apply_elementwise(value, offset, operator.sub)
        elif isinstance(value, collections.abc.Iterable):
            # Use single offset for all values
            return tuple(val - offset for val in value)
        else:
            raise


def _unscale_value(value: Any, scale: float | Iterable[float]) -> Any:
    """Divide a value coming back from the instrument by ``scale``."""
    try:
        return value / scale
    except TypeError:
        if isinstance(scale, collections.abc.Iterable):
            # Scale contains multiple elements, one for each value
            return _apply_elementwise(value, scale, operator.truediv)
        elif isinstance(value, collections.abc.Iterable):
            # Use single scale for all values
            return tuple(val / scale for val in value)
        else:
            raise


class ParameterBase(
    MetadatableWithName, Generic[ParameterDataTypeVar, InstrumentTypeVar_co]
):
    """
    Shared behavior for all parameters. Not intended to be used
    directly, normally you should use ``Parameter``, ``ArrayParameter``,
    ``MultiParameter``, or ``CombinedParameter``.
    Note that ``CombinedParameter`` is not yet a subclass of ``ParameterBase``

    Args:
        name: the local name of the parameter. Must be a valid
            identifier, ie no spaces or special characters or starting with a
            number. If this parameter is part of an Instrument or Station,
            this should match how it will be referenced from that parent,
            ie ``instrument.name`` or ``instrument.parameters[name]``

        instrument: the instrument this parameter
            belongs to, if any

        snapshot_get: False prevents any update to the
            parameter during a snapshot, even if the snapshot was called with
            ``update=True``, for example if it takes too long to update.
            Default True.

        snapshot_value: False prevents parameter value to be
            stored in the snapshot. Useful if the value is large.

        snapshot_exclude: True prevents parameter to be
            included in the snapshot. Useful if there are many of the same
            parameter which are clogging up the snapshot.
            Default False

        step: max increment of parameter value.
            Larger changes are broken into multiple steps this size.
            When combined with delays, this acts as a ramp.

        scale: Scale to multiply value with before
            performing set. the internally multiplied value is stored in
            ``cache.raw_value``. Can account for a voltage divider.

        offset: Compensate for a parameter specific offset. (just as scale)
            get value = raw value - offset.
            set value = argument + offset.
            If offset and scale are used in combination, when getting a value,
            first an offset is added, then the scale is applied.

        inter_delay: Minimum time (in seconds) between successive sets.
            If the previous set was less than this, it will wait until the
            condition is met. Can be set to 0 to go maximum speed with
            no errors.

        post_delay: time (in seconds) to wait after the *start* of each set,
            whether part of a sweep or not. Can be set to 0 to go maximum
            speed with no errors.

        val_mapping: A bidirectional map data/readable values to instrument
            codes, expressed as a dict: ``{data_val: instrument_code}``
            For example, if the instrument uses '0' to mean 1V and '1' to mean
            10V, set val_mapping={1: '0', 10: '1'} and on the user side you
            only see 1 and 10, never the coded '0' and '1'
            If vals is omitted, will also construct a matching Enum validator.
            NOTE: only applies to get if get_cmd is a string, and to set if
            set_cmd is a string.
            You can use ``val_mapping`` with ``get_parser``, in which case
            ``get_parser`` acts on the return value from the instrument first,
            then ``val_mapping`` is applied (in reverse).

        get_parser: Function to transform the response from get to the final
            output value. See also val_mapping

        set_parser: Function to transform the input set value to an encoded
            value sent to the instrument. See also val_mapping.

        vals: a Validator object for this parameter

        max_val_age: The max time (in seconds) to trust a saved value obtained
            from ``cache.get`` (or ``get_latest``). If this parameter has not
            been set or measured more recently than this, perform an
            additional measurement.

        metadata: extra information to include with the
            JSON snapshot of the parameter

        abstract: Specifies if this parameter is abstract or not. Default
            is False. If the parameter is 'abstract', it *must* be overridden
            by a non-abstract parameter before the instrument containing
            this parameter can be instantiated. We override a parameter by
            adding one with the same name and unit. An abstract parameter
            can be added in a base class and overridden in a subclass.

        bind_to_instrument: Should the parameter be registered as a delegate attribute
            on the instrument passed via the instrument argument.

        register_name: Specifies if the parameter should be registered in datasets
            using a different name than the parameter's full_name

    """

    global_on_set_callback: ClassVar[
        Callable[[ParameterBase, ParamDataType], None] | None
    ] = None

    def __init__(
        self,
        name: str,
        *,
        # The bound and default for InstrumentTypeVar_co contain None, but
        # neither mypy (as of v1.19.0) nor ty accept None as the default for a
        # parameter annotated with the type variable itself.
        instrument: InstrumentTypeVar_co = None,  # type: ignore[assignment]  # ty: ignore[invalid-parameter-default]
        snapshot_get: bool = True,
        metadata: Mapping[Any, Any] | None = None,
        step: float | None = None,
        scale: float | Iterable[float] | None = None,
        offset: float | Iterable[float] | None = None,
        inter_delay: float = 0,
        post_delay: float = 0,
        val_mapping: Mapping[Any, Any] | None = None,
        get_parser: Callable[..., Any] | None = None,
        set_parser: Callable[..., Any] | None = None,
        snapshot_value: bool = True,
        snapshot_exclude: bool = False,
        max_val_age: float | None = None,
        vals: Validator[Any] | None = None,
        abstract: bool | None = False,
        bind_to_instrument: bool = True,
        register_name: str | None = None,
        on_set_callback: Callable[[ParameterBase, ParameterDataTypeVar], None]
        | None = None,
    ) -> None:
        super().__init__(metadata)
        if not str(name).isidentifier():
            raise ValueError(
                f"Parameter name must be a valid identifier, which "
                f"'{name}' is not. Parameter names "
                f"cannot start with a number and "
                f"must not contain spaces or special characters"
            )
        self._short_name = str(name)
        self._register_name = register_name
        self._instrument = instrument
        self._snapshot_get = snapshot_get
        self._snapshot_value = snapshot_value
        self.snapshot_exclude = snapshot_exclude
        self.on_set_callback = on_set_callback

        self._depends_on: ParameterSet = ParameterSet()
        self._has_control_of: ParameterSet = ParameterSet()
        self._is_controlled_by: ParameterSet = ParameterSet()
        self._param_spec: ParamSpecBase | None = None
        if not isinstance(vals, (Validator, type(None))):
            raise TypeError("vals must be None or a Validator")
        elif val_mapping is not None:
            vals = Enum(*val_mapping.keys())
        if vals is not None:
            self._vals: list[Validator[Any]] = [vals]
        else:
            self._vals = []

        self.step = step
        self.scale = scale
        self.offset = offset

        self.inter_delay = inter_delay
        self.post_delay = post_delay

        self.val_mapping = val_mapping
        if val_mapping is None:
            self.inverse_val_mapping = None
        else:
            self.inverse_val_mapping = invert_val_mapping(val_mapping)

        self.get_parser: Callable[..., Any] | None = get_parser
        self.set_parser: Callable[..., Any] | None = set_parser

        # ``_Cache`` stores "latest" value (and raw value) and timestamp
        # when it was set or measured
        self.cache: _CacheProtocol[ParameterDataTypeVar] = _Cache[ParameterDataTypeVar](
            self, max_val_age=max_val_age
        )
        # ``GetLatest`` is left from previous versions where it would
        # implement a subset of features which ``_Cache`` has.
        # It is left for now for backwards compatibility reasons and shall
        # be deprecated and removed in the future versions.
        self.get_latest: GetLatest[ParameterDataTypeVar]
        self.get_latest = GetLatest[ParameterDataTypeVar](self)

        self.get: Callable[..., ParameterDataTypeVar]
        self._gettable = False
        if self._implements_get_raw:
            self.get = self._wrap_get(self.get_raw)
            self._gettable = True
        elif hasattr(self, "get"):
            raise RuntimeError(
                f"Overwriting get in a subclass of "
                f"ParameterBase: "
                f"{self.full_name} is not allowed."
            )

        self.set: _SetFunction[ParameterDataTypeVar]
        self._settable: bool = False
        if self._implements_set_raw:
            self.set = self._wrap_set(self.set_raw)
            self._settable = True
        elif hasattr(self, "set"):
            raise RuntimeError(
                f"Overwriting set in a subclass of "
                f"ParameterBase: "
                f"{self.full_name} is not allowed."
            )

        # subclasses should extend this list with extra attributes they
        # want automatically included in the snapshot
        self._meta_attrs = [
            "name",
            "instrument",
            "step",
            "scale",
            "offset",
            "inter_delay",
            "post_delay",
            "val_mapping",
            "vals",
            "validators",
        ]

        # Specify time of last set operation, used when comparing to delay to
        # check if additional waiting time is needed before next set
        self._t_last_set = time.perf_counter()
        # should we call validate when getting data. default to False
        # intended to be changed in a subclass if you want the subclass
        # to perform a validation on get
        self._validate_on_get: bool = False
        self._abstract = abstract

        if instrument is not None and bind_to_instrument:
            found_as_delegate = instrument.parameters.get(name, False)
            # we allow properties since a pattern that has been seen in the wild
            # is properties that are used to wrap parameters of the same name
            # to define an interface for the instrument
            is_property = isinstance(
                getattr(instrument.__class__, name, None), property
            )
            found_as_attr = not is_property and hasattr(instrument, name)

            if found_as_delegate or found_as_attr:
                existing_parameter = instrument.parameters.get(name, None)

                if existing_parameter is not None and not existing_parameter.abstract:
                    raise KeyError(
                        f"Duplicate parameter name {name} on instrument {instrument}"
                    )
                if existing_parameter is None:
                    existing_attribute = getattr(instrument, name, None)
                    if isinstance(existing_attribute, ParameterBase):
                        raise KeyError(
                            f"Duplicate parameter name {name} on instrument {instrument}"
                        )
                    elif existing_attribute is not None:
                        warnings.warn(
                            f"Parameter {name} overrides an attribute of the same name on instrument {instrument} "
                            "This will be an error in the future.",
                        )

            instrument.parameters[name] = self

    @property
    def _implements_get_raw(self) -> bool:
        implements_get_raw = hasattr(self, "get_raw") and not getattr(
            self.get_raw, "__qcodes_is_abstract_method__", False
        )
        return implements_get_raw

    @property
    def _implements_set_raw(self) -> bool:
        implements_set_raw = hasattr(self, "set_raw") and not getattr(
            self.set_raw, "__qcodes_is_abstract_method__", False
        )
        return implements_set_raw

    def _get_logger(self) -> InstrumentLoggerAdapter | logging.Logger:
        if self.root_instrument is not None:
            mylogger: InstrumentLoggerAdapter | logging.Logger = (
                self.root_instrument.log
            )
        else:
            mylogger = LOG

        return mylogger

    def _build__doc__(self) -> str | None:
        return self.__doc__

    @property
    def vals(self) -> Validator | None:
        """
        The first validator of the parameter. None
        if no validators are set for this parameter.

        :getter: Returns the first validator or None if no validators.
        :setter: Sets the first validator. Set to None to remove the first validator.

        Raises:
            RuntimeError: If removing the first validator when more than one validator is set.

        """
        validators = self.validators

        if len(validators):
            return validators[0]
        else:
            return None

    @vals.setter
    def vals(self, vals: Validator | None) -> None:
        if vals is not None and len(self._vals) > 0:
            self._vals[0] = vals
        elif vals is not None:
            self._vals = [vals]
        elif len(self._vals) == 1:
            self._vals = []
        elif len(self._vals) > 1:
            raise RuntimeError(
                "Cannot remove default validator from parameter with additional validators."
            )
        else:
            # setting the validator to None but the parameter already doesn't have a validator
            pass
        self.__doc__ = self._build__doc__()

    def add_validator(self, vals: Validator) -> None:
        """Add a validator for the parameter. The parameter is validated against
        all validators in reverse order of how they are added.

        Args:
            vals: Validator to add to the parameter.

        """
        self._vals.append(vals)
        self.__doc__ = self._build__doc__()

    def remove_validator(self) -> Validator | None:
        """
        Remove the last validator added to the parameter and return it.
        Returns None if there are no validators associated with the parameter.

        Returns:
            The last validator added to the parameter or None if there are no
            validators associated with the parameter.

        """
        if len(self._vals) > 0:
            removed = self._vals.pop()
            self.__doc__ = self._build__doc__()
            return removed
        else:
            return None

    @property
    def validators(self) -> tuple[Validator, ...]:
        """
        Tuple of all validators associated with the parameter.

        :getter: All validators associated with the parameter.
        """

        return tuple(self._vals)

    @contextmanager
    def extra_validator(self, vals: Validator) -> Generator[None, None, None]:
        """
        Contextmanager to to temporarily add a validator to the parameter within the
        given context. The validator is removed from the parameter when the context
        ends.
        """
        self.add_validator(vals)
        yield
        self.remove_validator()

    @property
    def raw_value(self) -> ParamRawDataType:
        """
        Note that this property will be deprecated soon. Use
        ``cache.raw_value`` instead.

        Represents the cached raw value of the parameter.

        :getter: Returns the cached raw value of the parameter.
        """
        return self.cache.raw_value

    @qcodes_abstractmethod
    def get_raw(self) -> ParamRawDataType:
        """
        ``get_raw`` is called to perform the actual data acquisition from the
        instrument. This method should either be overwritten to perform the
        desired operation or alternatively for :class:`.Parameter` a
        suitable method is automatically generated if ``get_cmd`` is supplied
        to the parameter constructor. The method is automatically wrapped to
        provide a ``get`` method on the parameter instance.
        """
        raise NotImplementedError

    @qcodes_abstractmethod
    def set_raw(self, value: ParamRawDataType) -> None:
        """
        ``set_raw`` is called to perform the actual setting of a parameter on
        the instrument. This method should either be overwritten to perform the
        desired operation or alternatively for :class:`.Parameter` a
        suitable method is automatically generated if ``set_cmd`` is supplied
        to the parameter constructor. The method is automatically wrapped to
        provide a ``set`` method on the parameter instance.
        """
        raise NotImplementedError

    def __str__(self) -> str:
        """Include the instrument name with the Parameter name if possible."""
        inst_name = getattr(self._instrument, "name", "")
        if inst_name:
            return f"{inst_name}_{self.name}"
        else:
            return self.name

    def __repr__(self) -> str:
        return named_repr(self)

    @overload
    def __call__(self) -> ParameterDataTypeVar:
        pass

    @overload
    def __call__(self, value: ParameterDataTypeVar, **kwargs: Any) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> ParameterDataTypeVar | None:
        if len(args) == 0 and len(kwargs) == 0:
            if self.gettable:
                return self.get()
            else:
                raise NotImplementedError(f"no get cmd found in Parameter {self.name}")
        elif self.settable:
            self.set(*args, **kwargs)
            return None
        else:
            raise NotImplementedError(f"no set cmd found in Parameter {self.name}")

    def snapshot_base(
        self,
        update: bool | SnapshotUpdate | None = "Only_invalid",
        params_to_skip_update: Sequence[str] | None = None,
    ) -> dict[Any, Any]:
        """
        State of the parameter as a JSON-compatible dict (everything that
        the custom JSON encoder class
        :class:`.NumpyJSONEncoder` supports).

        If the parameter has been initiated with ``snapshot_value=False``,
        the snapshot will NOT include the ``value`` and ``raw_value`` of the
        parameter.

        Args:
            update: What to do about the value stored in the snapshot.

                * ``"All"``: update the state by calling ``parameter.get()``
                  unless ``snapshot_get`` of the parameter is ``False``.
                * ``"Only_invalid"`` (the default): call ``parameter.get()``
                  only if the parameter's cache is invalid, i.e. use
                  ``cache.get(get_if_invalid=True)``, otherwise use the cached
                  value. This never calls ``get()`` if ``snapshot_get`` is
                  ``False`` or the parameter is not gettable.
                * ``"Never"``: never call ``parameter.get()``, always use the
                  latest cached value.
            params_to_skip_update: No effect but may be passed from superclass

        Returns:
            base snapshot

        """
        update = normalize_snapshot_update(update)

        if self.snapshot_exclude:
            warnings.warn(
                f"Parameter ({self.full_name}) is used in the snapshot while it "
                f"should be excluded from the snapshot",
                stacklevel=2,
            )

        state: dict[str, Any] = {"__class__": full_class(self), "full_name": str(self)}

        if self.snapshot_value:
            has_get = self.gettable
            allowed_to_call_get_when_snapshotting = (
                self._snapshot_get and update != "Never"
            )
            can_call_get_when_snapshotting = (
                allowed_to_call_get_when_snapshotting and has_get
            )

            if can_call_get_when_snapshotting and update == "All":
                state["value"] = self.get()
            else:
                # ``get_if_invalid`` is True only for ``"Only_invalid"`` (when
                # the parameter is gettable and ``snapshot_get`` is True), so
                # that only parameters with an invalid cache are refreshed.
                state["value"] = self.cache.get(
                    get_if_invalid=can_call_get_when_snapshotting
                )

            state["raw_value"] = self.cache.raw_value

        state["ts"] = self.cache.timestamp

        if isinstance(state["ts"], datetime):
            dttime: datetime = state["ts"]
            state["ts"] = dttime.isoformat(sep=" ", timespec="seconds")

        for attr in set(self._meta_attrs):
            if attr == "instrument" and self._instrument is not None:
                state.update(
                    {
                        "instrument": full_class(self._instrument),
                        "instrument_name": self._instrument.name,
                    }
                )
            elif attr == "validators":
                state["validators"] = [repr(validator) for validator in self.validators]
            else:
                val = getattr(self, attr, None)
                if val is not None:
                    attr_strip = attr.lstrip("_")  # strip leading underscores
                    if isinstance(val, Validator):
                        state[attr_strip] = repr(val)
                    elif isinstance(val, Metadatable):
                        state[attr_strip] = val.snapshot(update=update)
                    else:
                        state[attr_strip] = val

        return state

    @property
    def snapshot_value(self) -> bool:
        """
        If True the value of the parameter will be included in the snapshot.
        """
        return self._snapshot_value

    def _from_value_to_raw_value(self, value: ParameterDataTypeVar) -> ParamRawDataType:
        raw_value: ParamRawDataType

        if self.val_mapping is not None:
            # Convert set values using val_mapping dictionary
            raw_value = self.val_mapping[value]
        else:
            raw_value = value

        # transverse transformation in reverse order as compared to
        # getter: apply scale first
        if self.scale is not None:
            raw_value = _scale_raw_value(raw_value, self.scale)

        # apply offset next
        if self.offset is not None:
            raw_value = _offset_raw_value(raw_value, self.offset)

        # parser last
        if self.set_parser is not None:
            raw_value = self.set_parser(raw_value)

        return raw_value

    def _from_raw_value_to_value(
        self, raw_value: ParamRawDataType
    ) -> ParameterDataTypeVar:
        # ``value`` keeps the parameter's data type as its declared type; the
        # offset and scale transformations below rely on duck typing and are
        # therefore delegated to the helpers at the top of this module.
        value: ParameterDataTypeVar

        if self.get_parser is not None:
            value = self.get_parser(raw_value)
        else:
            value = raw_value

        # apply offset first (native scale)
        if self.offset is not None and value is not None:
            value = _unoffset_value(value, self.offset)

        # scale second
        if self.scale is not None and value is not None:
            value = _unscale_value(value, self.scale)

        if self.inverse_val_mapping is not None:
            if value in self.inverse_val_mapping:
                value = self.inverse_val_mapping[value]
            elif value is not None:
                # an empty cache (None) is returned as it is
                try:
                    value = self.inverse_val_mapping[int(value)]  # type: ignore[call-overload]
                except (ValueError, KeyError):
                    raise KeyError(f"'{value}' not in val_mapping")

        return value

    def _wrap_get(
        self, get_function: Callable[..., ParamRawDataType]
    ) -> Callable[..., ParameterDataTypeVar]:
        @wraps(get_function)
        def get_wrapper(*args: Any, **kwargs: Any) -> ParameterDataTypeVar:
            if not self.gettable:
                raise TypeError("Trying to get a parameter that is not gettable.")
            if self.abstract:
                raise NotImplementedError(
                    f"Trying to get an abstract parameter: {self.full_name}"
                )
            sinks = _parameter_access._active_sinks.get()
            timestamp = t0 = 0.0
            if sinks:
                timestamp = time.time()
                t0 = time.perf_counter()
            raw_value = None
            try:
                # There might be cases where a .get also has args/kwargs
                raw_value = get_function(*args, **kwargs)

                value = self._from_raw_value_to_value(raw_value)

                if self._validate_on_get:
                    self.validate(value)

                self.cache._update_with(value=value, raw_value=raw_value)

            except Exception as e:
                if sinks:
                    _parameter_access._record(
                        sinks,
                        self,
                        "get",
                        value=None,
                        raw_value=raw_value,
                        timestamp=timestamp,
                        duration=time.perf_counter() - t0,
                        exception=e,
                    )
                e.args = (*e.args, f"getting {self}")
                raise

            if sinks:
                _parameter_access._record(
                    sinks,
                    self,
                    "get",
                    value=value,
                    raw_value=raw_value,
                    timestamp=timestamp,
                    duration=time.perf_counter() - t0,
                )
            return value

        return get_wrapper

    def _wrap_set(
        self, set_function: Callable[Concatenate[ParamRawDataType, ...], None]
    ) -> _SetFunction[ParameterDataTypeVar]:
        # ``set_function`` (normally ``set_raw``) is called with the raw value
        # followed by any keyword arguments given to ``set``. It is deliberately
        # not typed as ``_SetFunction[ParamRawDataType]``: that protocol requires
        # accepting arbitrary keyword arguments, which ``set_raw`` as declared on
        # this class, and as overridden by most drivers, does not. Requiring
        # ``**kwargs`` would either reject those implementations or force
        # ``_SetFunction`` to drop ``**kwargs``, rejecting ``set`` calls with
        # keyword arguments for parameters whose ``set_raw`` does accept them.
        @wraps(set_function)
        def set_wrapper(value: ParameterDataTypeVar, **kwargs: Any) -> None:
            try:
                if not self.settable:
                    raise TypeError("Trying to set a parameter that is not settable.")
                if self.abstract:
                    raise NotImplementedError(
                        f"Trying to set an abstract parameter: {self.full_name}"
                    )
                self.validate(value)

                # the code below is written in a duck typed way that assumes that
                # the user has correctly set step size etc. This could be rewritten

                # In some cases intermediate sweep values must be used.
                # Unless `self.step` is defined, get_sweep_values will return
                # a list containing only `value`.
                # The steps are deliberately untyped: ``get_ramp_values`` works
                # in terms of numbers rather than the parameter's data type.
                steps: Sequence[Any] = self.get_ramp_values(value, step=self.step)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

                for val_step in steps:
                    # even if the final value is valid we may be generating
                    # steps that are not so validate them too
                    self.validate(val_step)

                    sinks = _parameter_access._active_sinks.get()
                    conversion_start = time.perf_counter() if sinks else 0.0
                    raw_val_step = self._from_value_to_raw_value(val_step)
                    # Part of the access's duration, which excludes the delays.
                    conversion_time = (
                        time.perf_counter() - conversion_start if sinks else 0.0
                    )

                    # Check if delay between set operations is required
                    t_elapsed = time.perf_counter() - self._t_last_set
                    if t_elapsed < self.inter_delay:
                        # Sleep until time since last set is larger than
                        # self.inter_delay
                        time.sleep(self.inter_delay - t_elapsed)

                    # Start timer to measure execution time of set_function
                    t0 = time.perf_counter()
                    timestamp = time.time() if sinks else 0.0

                    try:
                        set_function(raw_val_step, **kwargs)
                    except Exception as e:
                        if sinks:
                            _parameter_access._record(
                                sinks,
                                self,
                                "set",
                                value=val_step,
                                raw_value=raw_val_step,
                                timestamp=timestamp,
                                duration=conversion_time + time.perf_counter() - t0,
                                exception=e,
                            )
                        raise

                    # Update last set time (used for calculating delays)
                    self._t_last_set = time.perf_counter()

                    # Check if any delay after setting is required
                    t_elapsed = self._t_last_set - t0
                    if t_elapsed < self.post_delay:
                        # Sleep until total time is larger than self.post_delay
                        time.sleep(self.post_delay - t_elapsed)

                    self.cache._update_with(value=val_step, raw_value=raw_val_step)

                    self._call_on_set_callback(val_step)

                    if sinks:
                        _parameter_access._record(
                            sinks,
                            self,
                            "set",
                            value=val_step,
                            raw_value=raw_val_step,
                            timestamp=timestamp,
                            duration=conversion_time + t_elapsed,
                        )

            except Exception as e:
                e.args = (*e.args, f"setting {self} to {value}")
                raise

        return set_wrapper

    def _call_on_set_callback(self, value: ParameterDataTypeVar) -> None:
        try:
            if self.on_set_callback is not None:
                self.on_set_callback(self, value)
            elif self.__class__.global_on_set_callback is not None:
                self.__class__.global_on_set_callback(self, value)
        except Exception as e:
            LOG.warning(
                f"Exception {e} in on set callback "
                f"for {self.full_name} with value {value}",
                exc_info=True,
            )

    def get_ramp_values(
        self, value: NumberType | Sized, step: NumberType | None = None
    ) -> Sequence[NumberType | Sized]:
        """
        Return values to sweep from current value to target value.
        This method can be overridden to have a custom sweep behaviour.
        It can even be overridden by a generator.

        Args:
            value: target value
            step: maximum step size

        Returns:
            List of stepped values, including target value.

        """
        if step is None:
            return [value]
        else:
            if isinstance(value, collections.abc.Sized) and len(value) > 1:
                raise RuntimeError(
                    "Don't know how to step a parameter with more than one value"
                )
            if self.get_latest() is None:
                self.get()
            start_value = self.get_latest()
            if not (
                isinstance(start_value, NumberType) and isinstance(value, NumberType)
            ):
                # parameter is numeric but either one of the endpoints
                # is not or the starting point is unknown. The later
                # can happen for a non gettable parameter in the initial set
                # operation.
                LOG.warning(
                    f"cannot sweep {self.name} from {start_value!r} "
                    f"to {value!r} - jumping."
                )
                return [value]

            # drop the initial value, we're already there
            return [*permissive_range(start_value, value, step)[1:], value]

    @cached_property
    def _validate_context(self) -> str:
        # return string describing the context for a validator
        if self._instrument:
            context = (
                (
                    getattr(self._instrument, "name", "")
                    or str(self._instrument.__class__)
                )
                + "."
                + self.name
            )
        else:
            context = self.name
        return "Parameter: " + context

    def validate(self, value: ParameterDataTypeVar) -> None:
        """
        Validate the value supplied.

        Args:
            value: value to validate

        Raises:
            TypeError: If the value is of the wrong type.
            ValueError: If the value is outside the bounds specified by the
               validator.

        """
        for validator in reversed(self._vals):
            if validator is not None:
                validator.validate(value, self._validate_context)

    @property
    def step(self) -> NumberType | None:
        """
        Stepsize that this Parameter uses during set operation.
        Stepsize must be a positive number or None.
        If step is a positive number, this is the maximum value change
        allowed in one hardware call, so a single set can result in many
        calls to the hardware if the starting value is far from the target.
        All but the final change will attempt to change by +/- step exactly.
        If step is None stepping will not be used.

        :getter: Returns the current stepsize.
        :setter: Sets the value of the step.

        Raises:
            TypeError: if step is set to not numeric or None
            ValueError: if step is set to negative
            TypeError:  if step is set to not integer or None for an
                integer parameter
            TypeError: if step is set to not a number on None

        """
        return self._step

    @step.setter
    def step(self, step: NumberType | None) -> None:
        if step is None:
            self._step: NumberType | None = step
        elif not all(getattr(vals, "is_numeric", True) for vals in self._vals):
            raise TypeError("you can only step numeric parameters")
        elif not isinstance(step, NumberType):
            raise TypeError("step must be a number")
        elif step == 0:
            self._step = None
        elif step <= 0:
            raise ValueError("step must be positive")
        elif any(isinstance(vals, Ints) for vals in self._vals) and not isinstance(
            step, int
        ):
            raise TypeError("step must be a positive int for an Ints parameter")

        else:
            self._step = step

    @property
    def post_delay(self) -> float:
        """
        Delay time after *start* of set operation, for each set.
        The actual time will not be shorter than this, but may be longer
        if the underlying set call takes longer.

        Typically used in conjunction with `step` to create an effective
        ramp rate, but can also be used without a `step` to enforce a delay
        *after* every set. One might think of post_delay as how long a set
        operation is supposed to take. For example, there might be an
        instrument that needs extra time after setting a parameter although
        the command for setting the parameter returns quickly.

        :getter: Returns the current post_delay.
        :setter: Sets the value of the post_delay.

        Raises:
            TypeError: If delay is not int nor float
            ValueError: If delay is negative

        """
        return self._post_delay

    @post_delay.setter
    def post_delay(self, post_delay: float) -> None:
        if not isinstance(post_delay, NumberType):
            raise TypeError(f"post_delay ({post_delay}) must be a number")
        if post_delay < 0:
            raise ValueError(f"post_delay ({post_delay}) must not be negative")
        self._post_delay = post_delay

    @property
    def inter_delay(self) -> float:
        """
        Delay time between consecutive set operations.
        The actual time will not be shorter than this, but may be longer
        if the underlying set call takes longer.

        Typically used in conjunction with `step` to create an effective
        ramp rate, but can also be used without a `step` to enforce a delay
        *between* sets.

        :getter: Returns the current inter_delay.
        :setter: Sets the value of the inter_delay.

        Raises:
            TypeError: If delay is not int nor float
            ValueError: If delay is negative

        """
        return self._inter_delay

    @inter_delay.setter
    def inter_delay(self, inter_delay: float) -> None:
        if not isinstance(inter_delay, NumberType):
            raise TypeError(f"inter_delay ({inter_delay}) must be a number")
        if inter_delay < 0:
            raise ValueError(f"inter_delay ({inter_delay}) must not be negative")
        self._inter_delay = inter_delay

    @property
    def name(self) -> str:
        """Name of the parameter. This is identical to :meth:`short_name`."""
        return self._short_name

    @property
    def short_name(self) -> str:
        """Short name of the parameter. This is without the name of the
        instrument or submodule that the parameter may be bound to. For
        full name refer to :meth:`full_name`."""
        return self._short_name

    @property
    def full_name(self) -> str:
        """
        Name of the parameter including the name of the instrument and
        submodule that the parameter may be bound to. The names are separated
        by underscores, like this: ``instrument_submodule_parameter``.

        The name is cached on first access if it is built by the default
        implementations of :attr:`name_parts`, :attr:`short_name` and
        :attr:`instrument`, and the name of the instrument is cached too.
        Otherwise, the name is computed on every access.
        """
        full_name: str | None = self.__dict__.get("_cached_full_name")
        if full_name is None:
            full_name = "_".join(self.name_parts)
            if self._has_static_name:
                self.__dict__["_cached_full_name"] = full_name
        return full_name

    @cached_property
    def _has_static_name(self) -> bool:
        """
        Whether :attr:`full_name` cannot change after the parameter
        has been created.
        """
        cls = type(self)
        return (
            cls.name_parts is ParameterBase.name_parts
            and cls.short_name is ParameterBase.short_name
            and cls.instrument is ParameterBase.instrument
            and (
                self._instrument is None
                or getattr(self._instrument, "_has_static_name", False) is True
            )
        )

    @property
    def register_name(self) -> str:
        """
        Name that will be used to register this parameter in a dataset
        By default, this returns ``full_name`` or the value of the
        ``register_name`` argument if it was passed at initialization.
        """
        return self._register_name or self.full_name

    @property
    def instrument(self) -> InstrumentTypeVar_co:
        """
        Return the first instrument that this parameter is bound to.
        E.g if this is bound to a channel it will return the channel
        and not the instrument that the channel is bound too. Use
        :meth:`root_instrument` to get the real instrument.
        """
        return self._instrument

    @property
    def root_instrument(self) -> InstrumentBase | None:
        """
        Return the fundamental instrument that this parameter belongs too.
        E.g if the parameter is bound to a channel this will return the
        fundamental instrument that that channel belongs to. Use
        :meth:`instrument` to get the channel.
        """
        if self._instrument is not None:
            return self._instrument.root_instrument
        else:
            return None

    def set_to(
        self, value: ParameterDataTypeVar, allow_changes: bool = False
    ) -> _SetParamContext:
        """
        Use a context manager to temporarily set a parameter to a value. By
        default, the parameter value cannot be changed inside the context.
        This may be overridden with ``allow_changes=True``.

        Examples:
            >>> from qcodes.parameters import Parameter
            >>> p = Parameter("p", set_cmd=None, get_cmd=None)
            >>> p.set(2)
            >>> with p.set_to(3):
            ...     print(f"p value in with block {p.get()}")  # prints 3
            ...     p.set(5)  # raises an exception
            >>> print(f"p value outside with block {p.get()}")  # prints 2
            >>> with p.set_to(3, allow_changes=True):
            ...     p.set(5)  # now this works
            >>> print(f"value after second block: {p.get()}")  # still prints 2

        """
        context_manager = _SetParamContext(self, value, allow_changes=allow_changes)
        return context_manager

    def restore_at_exit(self, allow_changes: bool = True) -> _SetParamContext:
        """
        Use a context manager to restore the value of a parameter after a
        ``with`` block.

        By default, the parameter value may be changed inside the block, but
        this can be prevented with ``allow_changes=False``. This can be
        useful, for example, for debugging a complex measurement that
        unintentionally modifies a parameter.

        Example:
            >>> p = Parameter("p", set_cmd=None, get_cmd=None)
            >>> p.set(2)
            >>> with p.restore_at_exit():
            ...     p.set(3)
            ...     print(f"value inside with block: {p.get()}")  # prints 3
            >>> print(f"value after with block: {p.get()}")  # prints 2
            >>> with p.restore_at_exit(allow_changes=False):
            ...     p.set(5)  # raises an exception

        """
        return self.set_to(self.cache(), allow_changes=allow_changes)

    @property
    def name_parts(self) -> list[str]:
        """
        List of the parts that make up the full name of this parameter
        """
        if self.instrument is not None:
            name_parts = getattr(self.instrument, "name_parts", [])
            if name_parts == []:
                # add fallback for the case where someone has bound
                # the parameter to something that is not an instrument
                # but perhaps it has a name anyway?
                name = getattr(self.instrument, "name", None)
                if name is not None:
                    name_parts = [name]
        else:
            name_parts = []

        name_parts.append(self.short_name)
        return name_parts

    @property
    def gettable(self) -> bool:
        """
        Is it allowed to call get on this parameter?
        """
        return self._gettable

    @property
    def settable(self) -> bool:
        """
        Is it allowed to call set on this parameter?
        """
        return self._settable

    @property
    def underlying_instrument(self) -> InstrumentBase | None:
        """
        Returns an instance of the underlying hardware instrument that this
        parameter communicates with, per this parameter's implementation.

        This is useful in the case where a parameter does not belongs to
        an instrument instance that represents a real hardware instrument
        but actually uses a real hardware instrument in its implementation
        (e.g. via calls to one or more parameters of that real hardware
        instrument). This is also useful when a parameter does belong to
        an instrument instance but that instance does not represent the
        real hardware instrument that the parameter interacts with: hence
        ``root_instrument`` of the parameter cannot be the
        ``hardware_instrument``, however ``underlying_instrument`` can be
        implemented to return the ``hardware_instrument``.

        By default it returns the ``root_instrument`` of the parameter.
        """
        return self.root_instrument

    @property
    def abstract(self) -> bool | None:
        return self._abstract

    @property
    def param_spec(self) -> ParamSpecBase:
        if self._param_spec is None:
            match self.vals:
                case Arrays():
                    paramtype = "array"
                case Strings():
                    paramtype = "text"
                case ComplexNumbers():
                    paramtype = "complex"
                case _:
                    paramtype = "numeric"

            self._param_spec = ParamSpecBase(
                name=self.register_name,
                paramtype=paramtype,
                label=None,
                unit=None,
            )
        return self._param_spec

    @property
    def paramtype(self) -> str:
        return self.param_spec.type

    @paramtype.setter
    def paramtype(self, paramtype: str) -> None:
        self._set_paramtype(paramtype)  # Indirected here, so subclasses can override

    def _set_paramtype(self, paramtype: str) -> None:
        paramtype = paramtype.lower()
        if paramtype not in ["array", "text", "complex", "numeric"]:
            raise ValueError(f"{paramtype} is not a valid paramtype")
        if self.paramtype == paramtype:
            return
        new_vals: Validator
        match paramtype:
            case "array":
                new_vals = Arrays()
            case "text":
                new_vals = Strings()
            case "complex":
                new_vals = ComplexNumbers()
            case "numeric":
                new_vals = Numbers()
            case _:
                raise NotImplementedError("This should not be possible")
        if self.vals is None:
            self.vals = new_vals
        elif type(self.vals) is not type(new_vals):
            LOG.warning(
                f"Tried to set a new paramtype {paramtype}, but this parameter already has paramtype {self.paramtype} which does not match"
            )
        self.param_spec.type = paramtype

    @property
    def depends_on(self) -> ParameterSet:
        return self._depends_on

    @property
    def has_control_of(self) -> ParameterSet:
        return self._has_control_of

    @property
    def is_controlled_by(self) -> ParameterSet:
        # This is equivalent to the "inferred_from" relationship
        return self._is_controlled_by

    def unpack_self(self, value: ValuesType) -> list[tuple[ParameterBase, ValuesType]]:
        if isinstance(self.vals, Arrays):
            if not isinstance(value, np.ndarray):
                raise TypeError(
                    f"Expected data for Parameter with Array validator "
                    f"to be a numpy array but got: {type(value)}"
                )

            if self.vals.shape is not None and value.shape != self.vals.shape:
                raise TypeError(
                    f"Expected data with shape {self.vals.shape}, "
                    f"but got {value.shape} for parameter: {self.full_name}"
                )
        return [(self, value)]


class GetLatest(DelegateAttributes, Generic[ParameterDataTypeVar]):
    """
    Wrapper for a class:`.Parameter` that just returns the last set or measured
    value stored in the class:`.Parameter` itself. If get has never been called
    on the parameter or the time since get was called is larger than
    ``max_val_age``, get will be called on the parameter. If the parameter
    does not implement get, set should be called (or the initial_value set)
    before calling get on this wrapper. It is an error to set
    ``max_val_age`` for a parameter that does not have a get function.

    The functionality of this class is subsumed and improved in
    parameter's cache that is accessible via ``.cache`` attribute of the
    :class:`.Parameter`. Use of ``parameter.cache`` is recommended over use of
    ``parameter.get_latest``.

    Examples:
        >>> # Can be called:
        >>> param.get_latest()
        >>> # Or used as if it were a gettable-only parameter itself:
        >>> Loop(...).each(param.get_latest)

    Args:
        parameter: Parameter to be wrapped.

    """

    def __init__(self, parameter: ParameterBase):
        self.parameter = parameter

    delegate_attr_objects: ClassVar[list[str]] = ["parameter"]
    omit_delegate_attrs: ClassVar[list[str]] = ["set"]

    def get(self) -> ParameterDataTypeVar:
        """
        Return latest value if time since get was less than
        `max_val_age`, otherwise perform `get()` and
        return result. A `get()` will also be performed if the
        parameter never has been captured.

        It is recommended to use ``parameter.cache.get()`` instead.
        """
        return self.parameter.cache.get()

    def get_timestamp(self) -> datetime | None:
        """
        Return the age of the latest parameter value.

        It is recommended to use ``parameter.cache.timestamp`` instead.
        """
        return self.cache.timestamp

    def get_raw_value(self) -> ParamRawDataType | None:
        """
        Return latest raw value of the parameter.

        It is recommended to use ``parameter.cache.raw_value`` instead.
        """
        return self.cache._raw_value

    def __call__(self) -> ParameterDataTypeVar:
        """
        Same as ``get()``

        It is recommended to use ``parameter.cache()`` instead.
        """
        return self.cache()


# Does not implement __hash__, not clear it needs to
class ParameterSet[P: ParameterBase](MutableSet[P]):  # noqa: PLW1641
    """A set-like container that preserves the insertion order of its parameters.

    This class implements the common set interface methods while maintaining
    the order in which parameters were first added.
    """

    def __init__(self, parameters: Sequence[P] | None = None) -> None:
        self._dict: dict[P, None] = {}
        if parameters is not None:
            for item in parameters:
                self.add(item)

    def add(self, value: P) -> None:
        self._dict[value] = None

    def remove(self, value: P) -> None:
        self._dict.pop(value)

    def discard(self, value: P) -> None:
        if value in self._dict:
            self._dict.pop(value)

    def clear(self) -> None:
        self._dict.clear()

    def pop(self) -> P:
        if not self._dict:
            raise KeyError("pop from an empty ParameterSet")
        item = next(iter(self._dict))
        self._dict.pop(item)
        return item

    def union(self, other: ParameterSet[P]) -> ParameterSet[P]:
        result = ParameterSet(list(self._dict.keys()))
        for item in other:
            result.add(item)
        return result

    def intersection(self, other: ParameterSet[P]) -> ParameterSet[P]:
        result: ParameterSet[P] = ParameterSet()
        for item in self:
            if item in other:
                result.add(item)
        return result

    def difference(self, other: ParameterSet[P]) -> ParameterSet[P]:
        result: ParameterSet[P] = ParameterSet()
        for item in self:
            if item not in other:
                result.add(item)
        return result

    def issubset(self, other: ParameterSet[P] | set) -> bool:
        return all(item in other for item in self)

    def issuperset(self, other: ParameterSet[P] | set) -> bool:
        return all(item in self for item in other)

    def update(self, other: Iterable[P]) -> None:
        for item in other:
            self.add(item)

    def __iter__(self) -> Iterator[P]:
        return iter(self._dict)

    def __contains__(self, item: object) -> bool:
        return item in self._dict

    def __len__(self) -> int:
        return len(self._dict)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ParameterSet):
            return set(self._dict) == set(other._dict)
        return False

    def __repr__(self) -> str:
        if not self:
            return f"{self.__class__.__name__}()"
        return f"{self.__class__.__name__}({list(self._dict.keys())})"

    def __or__(self, other: object) -> ParameterSet[P]:
        if isinstance(other, ParameterSet):
            return self.union(other)
        raise NotImplementedError(
            f"OR operation is not defined between ParameterSet and {type(other)}"
        )

    def __and__(self, other: object) -> ParameterSet[P]:
        if isinstance(other, ParameterSet):
            return self.intersection(other)
        raise NotImplementedError(
            f"AND operation is not defined between ParameterSet and {type(other)}"
        )

    def __sub__(self, other: object) -> ParameterSet[P]:
        if isinstance(other, ParameterSet):
            return self.difference(other)
        raise NotImplementedError(
            f"Difference operation is not defined between ParameterSet and {type(other)}"
        )

    def __le__(self, other: object) -> bool:
        if isinstance(other, ParameterSet):
            return self.issubset(other)
        raise NotImplementedError(
            f"<= operation is not defined between ParameterSet and {type(other)}"
        )

    def __ge__(self, other: object) -> bool:
        if isinstance(other, ParameterSet):
            return self.issuperset(other)
        raise NotImplementedError(
            f">+ operation is not defined between ParameterSet and {type(other)}"
        )
