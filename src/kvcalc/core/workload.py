"""Deterministic workload observation and invocation series."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from kvcalc.domain.model import ConfigError, WorkloadConfig
from kvcalc.domain.results import Invocation


@dataclass(frozen=True)
class WorkloadSeries:
    prompt_lengths: tuple[int, ...]
    generation_lengths: tuple[int, ...]
    populated_lengths: tuple[int, ...]
    reservation_lengths: tuple[int, ...]
    prefill: tuple[Invocation, ...]
    decode: tuple[Invocation, ...]

    def __post_init__(self) -> None:
        for field_name, minimum in (
            ("prompt_lengths", 1),
            ("generation_lengths", 0),
            ("populated_lengths", 1),
            ("reservation_lengths", 1),
        ):
            object.__setattr__(
                self,
                field_name,
                _normalize_integer_sequence(getattr(self, field_name), field_name, minimum),
            )
        request_count = len(self.prompt_lengths)
        if request_count == 0:
            raise ConfigError("prompt_lengths must not be empty.")
        for field_name in ("generation_lengths", "populated_lengths", "reservation_lengths"):
            if len(getattr(self, field_name)) != request_count:
                raise ConfigError(f"{field_name} must contain one entry per request.")
        for field_name, allow_empty in (("prefill", False), ("decode", True)):
            values = getattr(self, field_name)
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise ConfigError(f"{field_name} must be a sequence of Invocation values.")
            normalized = tuple(values)
            if not allow_empty and not normalized:
                raise ConfigError(f"{field_name} must not be empty.")
            if not all(isinstance(value, Invocation) for value in normalized):
                raise ConfigError(f"{field_name} must contain only Invocation values.")
            object.__setattr__(self, field_name, normalized)


def _normalize_integer_sequence(
    values: object,
    field_name: str,
    minimum: int,
) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ConfigError(f"{field_name} must be a sequence.")
    normalized = tuple(values)
    for value in normalized:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ConfigError(f"{field_name} values must be integers greater than or equal to {minimum}.")
    return normalized


def build_workload_series(
    workload: WorkloadConfig | None = None,
    *,
    batch: int | None = None,
    prompt: int | None = None,
    generate: int | None = None,
    prompt_lengths: Sequence[int] | None = None,
    generation_lengths: Sequence[int] | None = None,
    active_batch_trace: Sequence[int] | None = None,
    observation: Literal["returned_outputs", "continuation_ready"] | None = None,
) -> WorkloadSeries:
    """Build a series from a config or equivalent direct arguments."""

    if workload is not None:
        if not isinstance(workload, WorkloadConfig):
            raise ConfigError("workload must be a WorkloadConfig.")
        if any(
            value is not None
            for value in (
                batch,
                prompt,
                generate,
                prompt_lengths,
                generation_lengths,
                active_batch_trace,
                observation,
            )
        ):
            raise ConfigError("Direct workload arguments cannot be combined with WorkloadConfig.")
        config = workload
    else:
        config = _config_from_direct_arguments(
            batch=batch,
            prompt=prompt,
            generate=generate,
            prompt_lengths=prompt_lengths,
            generation_lengths=generation_lengths,
            active_batch_trace=active_batch_trace,
            observation=observation,
        )
    return _build_series(config)


def _config_from_direct_arguments(
    *,
    batch: int | None,
    prompt: int | None,
    generate: int | None,
    prompt_lengths: Sequence[int] | None,
    generation_lengths: Sequence[int] | None,
    active_batch_trace: Sequence[int] | None,
    observation: Literal["returned_outputs", "continuation_ready"] | None,
) -> WorkloadConfig:
    length_source = prompt_lengths if prompt_lengths is not None else generation_lengths
    if batch is None:
        if length_source is None:
            raise ConfigError("batch is required when per-request lengths are omitted.")
        batch = len(length_source)
    if prompt is None:
        if prompt_lengths is None or not prompt_lengths:
            raise ConfigError("prompt or prompt_lengths is required.")
        prompt = prompt_lengths[0]
    if generate is None:
        generate = max(generation_lengths, default=0) if generation_lengths is not None else 0
    return WorkloadConfig(
        batch=batch,
        prompt=prompt,
        generate=generate,
        prompt_lengths=prompt_lengths,
        generation_lengths=generation_lengths,
        active_batch_trace=active_batch_trace,
        observation=observation or "returned_outputs",
    )


def _build_series(config: WorkloadConfig) -> WorkloadSeries:
    prompt_lengths = (
        tuple(config.prompt_lengths)
        if config.prompt_lengths is not None
        else (config.prompt,) * config.batch
    )
    generation_lengths = (
        tuple(config.generation_lengths)
        if config.generation_lengths is not None
        else (config.generate,) * config.batch
    )
    forwarded_lengths = tuple(
        generation if config.observation == "continuation_ready" else max(generation - 1, 0)
        for generation in generation_lengths
    )
    populated_lengths = tuple(
        prompt_length + forwarded
        for prompt_length, forwarded in zip(prompt_lengths, forwarded_lengths, strict=True)
    )
    reservation_lengths = tuple(
        prompt_length + generation
        for prompt_length, generation in zip(prompt_lengths, generation_lengths, strict=True)
    )
    prefill = (
        Invocation(
            id="workload.prefill.0",
            name="Prefill invocation 0",
            phase="prefill",
            index=0,
            active_requests=config.batch,
            active_tokens=sum(prompt_lengths),
            inputs={"active_request_indices": tuple(range(config.batch))},
        ),
    )
    decode = _decode_invocations(config, forwarded_lengths)
    return WorkloadSeries(
        prompt_lengths=prompt_lengths,
        generation_lengths=generation_lengths,
        populated_lengths=populated_lengths,
        reservation_lengths=reservation_lengths,
        prefill=prefill,
        decode=decode,
    )


def _decode_invocations(
    config: WorkloadConfig,
    forwarded_lengths: tuple[int, ...],
) -> tuple[Invocation, ...]:
    if config.active_batch_trace is not None:
        return tuple(
            Invocation(
                id=f"workload.decode.{index}",
                name=f"Decode invocation {index}",
                phase="decode",
                index=index,
                active_requests=active_requests,
                active_tokens=active_requests,
            )
            for index, active_requests in enumerate(config.active_batch_trace)
        )

    invocation_count = max(forwarded_lengths, default=0)
    invocations = []
    for index in range(invocation_count):
        active_indices = tuple(
            request_index
            for request_index, forwarded in enumerate(forwarded_lengths)
            if forwarded > index
        )
        invocations.append(
            Invocation(
                id=f"workload.decode.{index}",
                name=f"Decode invocation {index}",
                phase="decode",
                index=index,
                active_requests=len(active_indices),
                active_tokens=len(active_indices),
                inputs={"active_request_indices": active_indices},
            )
        )
    return tuple(invocations)
