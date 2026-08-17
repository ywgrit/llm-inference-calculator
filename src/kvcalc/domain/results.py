"""Immutable calculation-output contracts shared by all calculator stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Iterator, Mapping, Sequence

from .model import ConfigError


class ResultClass(Enum):
    EXACT = "exact"
    LOWER_BOUND = "lower_bound"
    ESTIMATE = "estimate"


_BYTE_UNITS = frozenset({"bytes", "B"})
_TIME_UNITS = frozenset({"seconds", "s", "milliseconds", "ms", "microseconds", "us", "nanoseconds", "ns"})


def _nonempty_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} must be non-empty text.")
    return value


def _sequence(value: object, field_name: str, *, allow_empty: bool) -> tuple[object, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{field_name} must be a sequence.")
    result = tuple(value)
    if not allow_empty and not result:
        raise ConfigError(f"{field_name} must not be empty.")
    return result


@dataclass(frozen=True, slots=True, init=False)
class FrozenMapping(Mapping[str, object]):
    """A recursively immutable mapping with explicit conversion for renderers."""

    _items: tuple[tuple[str, object], ...]
    _index: Mapping[str, object]

    def __init__(self, values: Mapping[str, object], field_name: str = "mapping") -> None:
        items = []
        for key, value in values.items():
            if not isinstance(key, str):
                raise ConfigError(f"{field_name} mapping keys must be strings.")
            items.append((key, _freeze_data(value, field_name)))
        frozen_items = tuple(items)
        object.__setattr__(self, "_items", frozen_items)
        object.__setattr__(self, "_index", MappingProxyType(dict(frozen_items)))

    def __getitem__(self, key: str) -> object:
        return self._index[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._index)

    def __len__(self) -> int:
        return len(self._items)


def _freeze_data(value: object, field_name: str) -> object:
    if isinstance(value, FrozenMapping):
        return value
    if isinstance(value, Mapping):
        return FrozenMapping(value, field_name)
    if isinstance(value, (str, bytes)):
        return value
    if isinstance(value, Sequence):
        return tuple(_freeze_data(item, field_name) for item in value)
    if isinstance(value, frozenset):
        return frozenset(_freeze_data(item, field_name) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_data(item, field_name) for item in value)
    return value


def to_plain_data(value: object) -> object:
    """Convert domain-frozen nested data to standard renderer-friendly values."""

    if isinstance(value, FrozenMapping):
        return {key: to_plain_data(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [to_plain_data(item) for item in value]
    if isinstance(value, frozenset):
        return [to_plain_data(item) for item in value]
    return value


def _frozen_mapping(value: object, field_name: str) -> FrozenMapping:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{field_name} must be a mapping.")
    return FrozenMapping(value, field_name)


def _nonempty_display_content(value: object, field_name: str) -> None:
    if value is None:
        raise ConfigError(f"{field_name} must not contain empty content.")
    if isinstance(value, str) and not value.strip():
        raise ConfigError(f"{field_name} must not contain empty content.")
    if isinstance(value, (Mapping, Sequence)) and not isinstance(value, (str, bytes)) and not value:
        raise ConfigError(f"{field_name} must not contain empty content.")


def _normalize_intermediates(value: object, *, user_visible: bool) -> object:
    if isinstance(value, Mapping):
        if user_visible and not value:
            raise ConfigError("intermediates must not be empty.")
        if user_visible:
            for key, item in value.items():
                _nonempty_display_content(key, "intermediates")
                _nonempty_display_content(item, "intermediates")
        return _frozen_mapping(value, "intermediates")

    values = _sequence(value, "intermediates", allow_empty=not user_visible)
    if user_visible:
        for item in values:
            _nonempty_display_content(item, "intermediates")
    return tuple(_freeze_data(item, "intermediates") for item in values)


def _normalize_text_sequence(value: object, field_name: str, *, user_visible: bool) -> tuple[object, ...]:
    values = _sequence(value, field_name, allow_empty=not user_visible)
    for item in values:
        _nonempty_text(item, field_name)
    return values


@dataclass(frozen=True)
class Metric:
    id: str
    name: str
    value: object
    unit: str
    result_class: ResultClass

    def __post_init__(self) -> None:
        _nonempty_text(self.id, "metric id")
        _nonempty_text(self.name, "metric name")
        _nonempty_text(self.unit, "metric.unit")
        if not isinstance(self.result_class, ResultClass):
            raise ConfigError("metric.result_class must be a ResultClass.")
        if self.unit in _BYTE_UNITS and (isinstance(self.value, bool) or not isinstance(self.value, int)):
            raise ConfigError("bytes metric values must be integers.")
        if self.unit in _BYTE_UNITS and self.value < 0:
            raise ConfigError("bytes metric values must be non-negative.")
        if self.unit in _TIME_UNITS and not isinstance(self.value, Decimal):
            raise ConfigError("time metric values must be Decimal instances.")
        if self.unit in _TIME_UNITS and not self.value.is_finite():
            raise ConfigError("time metric values must be finite.")
        if self.unit in _TIME_UNITS and self.value < 0:
            raise ConfigError("time metric values must be non-negative.")
        object.__setattr__(self, "value", _freeze_data(self.value, "metric.value"))


@dataclass(frozen=True)
class CalculationStep:
    id: str
    title: str
    metric: Metric
    formula: str = ""
    substitution: str = ""
    intermediates: tuple[str, ...] | Sequence[str] | Mapping[str, object] = field(default_factory=tuple)
    engineering_meaning: str = ""
    follow_up_ids: tuple[str, ...] | Sequence[str] = field(default_factory=tuple)
    boundaries: tuple[str, ...] | Sequence[str] = field(default_factory=tuple)
    provenance: tuple[str, ...] | Sequence[str] = field(default_factory=tuple)
    assumptions: tuple[str, ...] | Sequence[str] = field(default_factory=tuple)
    user_visible: bool = True

    def __post_init__(self) -> None:
        _nonempty_text(self.id, "step id")
        _nonempty_text(self.title, "step title")
        if not isinstance(self.metric, Metric):
            raise ConfigError("metric must be a Metric.")
        if not isinstance(self.user_visible, bool):
            raise ConfigError("user_visible must be true or false.")
        if self.user_visible:
            for field_name in ("formula", "substitution", "engineering_meaning"):
                _nonempty_text(getattr(self, field_name), field_name)
        object.__setattr__(
            self,
            "intermediates",
            _normalize_intermediates(self.intermediates, user_visible=self.user_visible),
        )
        for field_name in ("follow_up_ids", "boundaries", "provenance", "assumptions"):
            object.__setattr__(
                self,
                field_name,
                _normalize_text_sequence(
                    getattr(self, field_name), field_name, user_visible=self.user_visible
                ),
            )
        if not self.user_visible:
            return


@dataclass(frozen=True)
class Invocation:
    id: str
    name: str
    inputs: Mapping[str, object] = field(default_factory=dict)
    outputs: Mapping[str, object] = field(default_factory=dict)
    provenance: tuple[str, ...] = field(default_factory=tuple)
    phase: str | None = None
    index: int | None = None
    active_requests: int | None = None
    active_tokens: int | None = None

    def __post_init__(self) -> None:
        _nonempty_text(self.id, "invocation id")
        _nonempty_text(self.name, "invocation name")
        object.__setattr__(self, "inputs", _frozen_mapping(self.inputs, "inputs"))
        object.__setattr__(self, "outputs", _frozen_mapping(self.outputs, "outputs"))
        provenance = _sequence(self.provenance, "provenance", allow_empty=True)
        for value in provenance:
            _nonempty_text(value, "provenance")
        object.__setattr__(self, "provenance", provenance)
        if self.phase is not None and self.phase not in ("prefill", "decode"):
            raise ConfigError("phase must be 'prefill' or 'decode'.")
        for field_name, minimum in (("index", 0), ("active_requests", 1), ("active_tokens", 1)):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < minimum
            ):
                raise ConfigError(f"{field_name} must be an integer greater than or equal to {minimum}.")


@dataclass(frozen=True)
class CommunicationEvent:
    id: str
    name: str
    payload_bytes: int
    result_class: ResultClass
    source: str | None = None
    destination: str | None = None
    duration_seconds: Decimal | None = None

    def __post_init__(self) -> None:
        _nonempty_text(self.id, "communication event id")
        _nonempty_text(self.name, "communication event name")
        if isinstance(self.payload_bytes, bool) or not isinstance(self.payload_bytes, int) or self.payload_bytes < 0:
            raise ConfigError("payload_bytes must be a non-negative integer.")
        if not isinstance(self.result_class, ResultClass):
            raise ConfigError("result_class must be a ResultClass.")
        if self.duration_seconds is not None and not isinstance(self.duration_seconds, Decimal):
            raise ConfigError("duration_seconds must be a Decimal when provided.")
        if self.duration_seconds is not None and not self.duration_seconds.is_finite():
            raise ConfigError("duration_seconds must be finite when provided.")
        if self.duration_seconds is not None and self.duration_seconds < 0:
            raise ConfigError("duration_seconds must be non-negative when provided.")


@dataclass(frozen=True)
class CalculationReport:
    invocations: tuple[Invocation, ...] = field(default_factory=tuple)
    steps: tuple[CalculationStep, ...] = field(default_factory=tuple)
    communication_events: tuple[CommunicationEvent, ...] = field(default_factory=tuple)
    metrics: tuple[Metric, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for field_name, expected_type in (
            ("invocations", Invocation),
            ("steps", CalculationStep),
            ("communication_events", CommunicationEvent),
            ("metrics", Metric),
        ):
            values = _sequence(getattr(self, field_name), field_name, allow_empty=True)
            if not all(isinstance(value, expected_type) for value in values):
                raise ConfigError(f"{field_name} contains an invalid value.")
            object.__setattr__(self, field_name, values)
