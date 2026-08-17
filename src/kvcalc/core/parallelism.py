"""Exact TP and PP inference communication event generation.

Events retain every workload invocation independently.  Event-family totals are
computed from those immutable invocation rows, so a caller cannot supply totals
that disagree with the selected collective primitive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Mapping, Sequence

from kvcalc.domain.model import ConfigError
from kvcalc.domain.results import Invocation, ResultClass

from .collectives import (
    CollectiveTraffic,
    p2p,
    ring_allgather,
    ring_allreduce,
    ring_reducescatter,
)
from .validate import ValidatedConfiguration, validate_configuration


ParallelDimension = Literal["tp", "pp", "ep", "cp", "pd"]
ParallelPhase = Literal["prefill", "decode"]

_TP_BOUNDARIES = ("attention_output", "mlp_output")
_PP_LANE_COORDINATES = ("replica", "cp", "ep", "tp")
_PRIMITIVE_BUILDERS = {
    "allreduce": ring_allreduce,
    "allgather": ring_allgather,
    "reducescatter": ring_reducescatter,
}
_MAX_SAFE_DECIMAL_DIGITS = 512


def _require_int(value: object, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "non-negative" if minimum == 0 else "positive"
        raise ConfigError(f"{field_name} must be a {qualifier} integer.")
    return value


def _require_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} must be non-empty text.")
    return value


def _text_tuple(values: object, field_name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ConfigError(f"{field_name} must be a sequence of non-empty text.")
    result = tuple(values)
    if not result or not all(isinstance(value, str) and value.strip() for value in result):
        raise ConfigError(f"{field_name} must contain non-empty text.")
    return result


def _format_exact_int(value: int) -> str:
    decimal_digits_upper_bound = value.bit_length() * 30103 // 100000 + 1
    return str(value) if decimal_digits_upper_bound <= _MAX_SAFE_DECIMAL_DIGITS else hex(value)


def _format_exact_bytes(value: int) -> str:
    return f"{_format_exact_int(value)} bytes"


def _format_exact_int_tuple(values: Sequence[int]) -> str:
    return "(" + ", ".join(_format_exact_int(value) for value in values) + ")"


@dataclass(frozen=True, slots=True)
class ParallelEventInvocation:
    """Traffic for one workload invocation, optionally repeated by local layers."""

    workload_invocation_id: str
    phase: ParallelPhase
    workload_index: int
    active_tokens: int
    element_count: int
    element_bytes: int
    repeat_count: int
    traffic: CollectiveTraffic

    def __post_init__(self) -> None:
        _require_text(self.workload_invocation_id, "workload_invocation_id")
        if self.phase not in ("prefill", "decode"):
            raise ConfigError("phase must be 'prefill' or 'decode'.")
        _require_int(self.workload_index, "workload_index", minimum=0)
        _require_int(self.active_tokens, "active_tokens", minimum=1)
        _require_int(self.element_count, "element_count", minimum=1)
        _require_int(self.element_bytes, "element_bytes", minimum=1)
        _require_int(self.repeat_count, "repeat_count", minimum=1)
        if not isinstance(self.traffic, CollectiveTraffic):
            raise ConfigError("traffic must be CollectiveTraffic.")
        if self.traffic.input_elements != self.element_count:
            raise ConfigError("traffic.input_elements must equal element_count.")
        if self.traffic.element_bytes != self.element_bytes:
            raise ConfigError("traffic.element_bytes must equal element_bytes.")
        if self.traffic.result_class is not ResultClass.EXACT:
            raise ConfigError("invocation traffic must be exact.")

    @property
    def launch_count(self) -> int:
        return self.repeat_count

    @property
    def send_bytes_per_rank(self) -> int:
        return self.repeat_count * self.traffic.send_bytes_per_rank

    @property
    def recv_bytes_per_rank(self) -> int:
        return self.repeat_count * self.traffic.recv_bytes_per_rank

    @property
    def one_group_aggregate_injected_bytes(self) -> int:
        return self.repeat_count * self.traffic.aggregate_injected_bytes

    @property
    def one_group_aggregate_received_bytes(self) -> int:
        return self.repeat_count * self.traffic.aggregate_received_bytes


@dataclass(frozen=True, slots=True)
class ParallelCommunicationEvent:
    """A coalesced family of identical TP groups or PP lanes."""

    id: str
    name: str
    dimension: ParallelDimension
    phase: ParallelPhase
    boundary: str
    primitive: str
    group_size: int
    group_multiplicity: int
    invocations: tuple[ParallelEventInvocation, ...] | Sequence[ParallelEventInvocation]
    pipeline_stage: int | None = None
    source_stage: int | None = None
    destination_stage: int | None = None
    lane_coordinates: tuple[str, ...] | Sequence[str] = field(default_factory=tuple)
    formula: str = field(init=False)
    substitution: str = field(init=False)
    assumptions: tuple[str, ...] = field(init=False)
    boundaries: tuple[str, ...] = field(init=False)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        _require_text(self.id, "event id")
        _require_text(self.name, "event name")
        if self.dimension not in ("tp", "pp"):
            raise ConfigError("TP/PP event dimension must be 'tp' or 'pp'.")
        if self.phase not in ("prefill", "decode"):
            raise ConfigError("event phase must be 'prefill' or 'decode'.")
        _require_text(self.boundary, "boundary")
        _require_text(self.primitive, "primitive")
        _require_int(self.group_size, "group_size", minimum=1)
        _require_int(self.group_multiplicity, "group_multiplicity", minimum=1)

        if isinstance(self.invocations, (str, bytes)) or not isinstance(
            self.invocations, Sequence
        ):
            raise ConfigError("invocations must be a sequence.")
        invocations = tuple(self.invocations)
        if not invocations or not all(
            isinstance(invocation, ParallelEventInvocation) for invocation in invocations
        ):
            raise ConfigError("invocations must contain ParallelEventInvocation values.")
        if any(invocation.phase != self.phase for invocation in invocations):
            raise ConfigError("every invocation phase must match the event phase.")
        if any(invocation.traffic.primitive != self.primitive for invocation in invocations):
            raise ConfigError("every invocation primitive must match the event primitive.")
        if any(invocation.traffic.ranks != self.group_size for invocation in invocations):
            raise ConfigError("every invocation traffic rank count must equal group_size.")
        object.__setattr__(self, "invocations", invocations)

        if isinstance(self.lane_coordinates, (str, bytes)) or not isinstance(
            self.lane_coordinates, Sequence
        ):
            raise ConfigError("lane_coordinates must be a sequence.")
        lane_coordinates = tuple(self.lane_coordinates)
        if not all(isinstance(value, str) and value.strip() for value in lane_coordinates):
            raise ConfigError("lane_coordinates must contain non-empty text.")
        object.__setattr__(self, "lane_coordinates", lane_coordinates)
        self._validate_dimension_metadata()

        formula = (
            "event_send_per_rank = sum(invocation.repeat_count * "
            "invocation.traffic.send_bytes_per_rank); event_recv_per_rank = "
            "sum(invocation.repeat_count * invocation.traffic.recv_bytes_per_rank); "
            "one_group_aggregate = sum(invocation.repeat_count * "
            "invocation.traffic.aggregate_injected_bytes); cluster_aggregate = "
            "group_multiplicity * one_group_aggregate"
        )
        substitution = (
            f"launches={_format_exact_int(self.launch_count)}, "
            f"send_per_rank={_format_exact_bytes(self.send_bytes_per_rank)}, "
            f"recv_per_rank={_format_exact_bytes(self.recv_bytes_per_rank)}, "
            "one_group_aggregate="
            f"{_format_exact_bytes(self.one_group_aggregate_injected_bytes)}, "
            f"group_multiplicity={_format_exact_int(self.group_multiplicity)}, "
            f"cluster_aggregate={_format_exact_bytes(self.cluster_aggregate_injected_bytes)}"
        )
        assumptions = self._expected_assumptions()
        primitive_boundaries = tuple(
            dict.fromkeys(
                boundary
                for invocation in invocations
                for boundary in invocation.traffic.boundaries
            )
        )
        event_boundaries = (
            "Event totals include payload traffic and launches only.",
            "Excludes topology mapping, runtime fusion, overlap, and contention.",
        )
        object.__setattr__(self, "formula", formula)
        object.__setattr__(self, "substitution", substitution)
        object.__setattr__(self, "assumptions", assumptions)
        object.__setattr__(self, "boundaries", primitive_boundaries + event_boundaries)

    def _validate_dimension_metadata(self) -> None:
        if self.dimension == "tp":
            if self.pipeline_stage is None:
                raise ConfigError("TP events require pipeline_stage.")
            _require_int(self.pipeline_stage, "pipeline_stage", minimum=0)
            if self.source_stage is not None or self.destination_stage is not None:
                raise ConfigError("TP events do not use source_stage or destination_stage.")
            if self.lane_coordinates:
                raise ConfigError("TP events do not use PP lane_coordinates.")
            if self.boundary not in _TP_BOUNDARIES:
                raise ConfigError("TP event boundary is not supported.")
            if self.primitive not in _PRIMITIVE_BUILDERS:
                raise ConfigError("TP event primitive is not supported.")
            return

        if self.pipeline_stage is not None:
            raise ConfigError("PP events use source_stage and destination_stage, not pipeline_stage.")
        if self.source_stage is None or self.destination_stage is None:
            raise ConfigError("PP events require source_stage and destination_stage.")
        _require_int(self.source_stage, "source_stage", minimum=0)
        _require_int(self.destination_stage, "destination_stage", minimum=1)
        if self.destination_stage != self.source_stage + 1:
            raise ConfigError("PP events must connect adjacent pipeline stages.")
        if self.boundary != f"stage_{self.source_stage}_to_{self.destination_stage}":
            raise ConfigError(
                "PP boundary must agree with source_stage and destination_stage."
            )
        if self.primitive != "p2p" or self.group_size != 2:
            raise ConfigError("PP events must use two-rank p2p traffic.")
        if self.lane_coordinates != _PP_LANE_COORDINATES:
            raise ConfigError(
                "PP lane_coordinates must identify matching (replica, cp, ep, tp) coordinates."
            )

    def _expected_assumptions(self) -> tuple[str, ...]:
        common = (
            "Validated local workload ownership is coalesced only across equally sized groups.",
            "Every invocation remains separate; repeat_count represents repeated local-layer launches.",
        )
        if self.dimension == "tp":
            return common + (
                "A TP group varies tp and fixes (replica, pp, cp, ep).",
                "The payload uses model activation dtype, not KV-cache dtype.",
                "Frameworks may fuse, overlap, or select a different activation layout.",
            )
        return common + (
            "Adjacent stages connect matching (replica, cp, ep, tp) coordinates.",
            "Each TP lane transfers the full hidden activation after TP reduction.",
        )

    @property
    def launch_count(self) -> int:
        return sum(invocation.launch_count for invocation in self.invocations)

    @property
    def send_bytes_per_rank(self) -> int:
        return sum(invocation.send_bytes_per_rank for invocation in self.invocations)

    @property
    def recv_bytes_per_rank(self) -> int:
        return sum(invocation.recv_bytes_per_rank for invocation in self.invocations)

    @property
    def one_group_aggregate_injected_bytes(self) -> int:
        return sum(
            invocation.one_group_aggregate_injected_bytes for invocation in self.invocations
        )

    @property
    def one_group_aggregate_received_bytes(self) -> int:
        return sum(
            invocation.one_group_aggregate_received_bytes for invocation in self.invocations
        )

    @property
    def cluster_aggregate_injected_bytes(self) -> int:
        return self.group_multiplicity * self.one_group_aggregate_injected_bytes

    @property
    def cluster_aggregate_received_bytes(self) -> int:
        return self.group_multiplicity * self.one_group_aggregate_received_bytes


@dataclass(frozen=True, slots=True)
class ParallelEventReport:
    """Immutable exact aggregate of communication event families."""

    dimension: ParallelDimension
    events: tuple[ParallelCommunicationEvent, ...] | Sequence[ParallelCommunicationEvent]
    assumptions: tuple[str, ...] | Sequence[str]
    boundaries: tuple[str, ...] | Sequence[str]
    pipeline_stage_count: int
    formula: str = field(init=False)
    substitution: str = field(init=False)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        if self.dimension not in ("tp", "pp"):
            raise ConfigError("TP/PP report dimension must be 'tp' or 'pp'.")
        _require_int(self.pipeline_stage_count, "pipeline_stage_count", minimum=1)
        if isinstance(self.events, (str, bytes)) or not isinstance(self.events, Sequence):
            raise ConfigError("events must be a sequence.")
        events = tuple(self.events)
        if not all(isinstance(event, ParallelCommunicationEvent) for event in events):
            raise ConfigError("events must contain ParallelCommunicationEvent values.")
        if any(event.dimension != self.dimension for event in events):
            raise ConfigError("every event dimension must match the report dimension.")
        for event in events:
            if event.dimension == "tp":
                assert event.pipeline_stage is not None
                if event.pipeline_stage >= self.pipeline_stage_count:
                    raise ConfigError(
                        "event pipeline stage must be less than pipeline_stage_count."
                    )
            else:
                assert event.source_stage is not None
                assert event.destination_stage is not None
                if (
                    event.source_stage >= self.pipeline_stage_count
                    or event.destination_stage >= self.pipeline_stage_count
                ):
                    raise ConfigError(
                        "event PP boundary stages must be less than pipeline_stage_count."
                    )
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "assumptions", _text_tuple(self.assumptions, "assumptions"))
        object.__setattr__(self, "boundaries", _text_tuple(self.boundaries, "boundaries"))
        formula = (
            "pipeline_stage_bytes = sum(event per-rank bytes incident on that stage); "
            "report send_bytes_per_rank and recv_bytes_per_rank are the exact worst-stage "
            "values; cluster total = sum(event cluster total), where each event reconciles "
            "from immutable invocation traffic and includes group_multiplicity"
        )
        substitution = (
            f"events={_format_exact_int(len(events))}, "
            f"launches={_format_exact_int(self.launch_count)}, "
            "send_bytes_by_pipeline_stage="
            f"{_format_exact_int_tuple(self.send_bytes_by_pipeline_stage)}, "
            "recv_bytes_by_pipeline_stage="
            f"{_format_exact_int_tuple(self.recv_bytes_by_pipeline_stage)}, "
            f"worst_stage_send={_format_exact_bytes(self.send_bytes_per_rank)}, "
            f"worst_stage_recv={_format_exact_bytes(self.recv_bytes_per_rank)}, "
            "one_group_aggregate="
            f"{_format_exact_bytes(self.one_group_aggregate_injected_bytes)}, "
            f"cluster_aggregate={_format_exact_bytes(self.cluster_aggregate_injected_bytes)}"
        )
        object.__setattr__(self, "formula", formula)
        object.__setattr__(self, "substitution", substitution)

    @property
    def launch_count(self) -> int:
        return sum(event.launch_count for event in self.events)

    @property
    def cluster_launch_count(self) -> int:
        return sum(event.launch_count * event.group_multiplicity for event in self.events)

    @property
    def send_bytes_per_rank(self) -> int:
        """Return the exact worst physical pipeline-stage rank send volume."""

        return max(self.send_bytes_by_pipeline_stage, default=0)

    @property
    def recv_bytes_per_rank(self) -> int:
        """Return the exact worst physical pipeline-stage rank receive volume."""

        return max(self.recv_bytes_by_pipeline_stage, default=0)

    @property
    def send_bytes_by_pipeline_stage(self) -> tuple[int, ...]:
        totals = [0] * self.pipeline_stage_count
        for event in self.events:
            stage = event.pipeline_stage if event.dimension == "tp" else event.source_stage
            assert stage is not None
            totals[stage] += event.send_bytes_per_rank
        return tuple(totals)

    @property
    def recv_bytes_by_pipeline_stage(self) -> tuple[int, ...]:
        totals = [0] * self.pipeline_stage_count
        for event in self.events:
            stage = event.pipeline_stage if event.dimension == "tp" else event.destination_stage
            assert stage is not None
            totals[stage] += event.recv_bytes_per_rank
        return tuple(totals)

    @property
    def one_group_aggregate_injected_bytes(self) -> int:
        return sum(event.one_group_aggregate_injected_bytes for event in self.events)

    @property
    def one_group_aggregate_received_bytes(self) -> int:
        return sum(event.one_group_aggregate_received_bytes for event in self.events)

    @property
    def cluster_aggregate_injected_bytes(self) -> int:
        return sum(event.cluster_aggregate_injected_bytes for event in self.events)

    @property
    def cluster_aggregate_received_bytes(self) -> int:
        return sum(event.cluster_aggregate_received_bytes for event in self.events)


def build_tp_events(validated: ValidatedConfiguration) -> ParallelEventReport:
    """Generate exact TP activation collective events from validated ownership."""

    validated = _canonical_validated(validated)
    parallel = validated.parallel
    assumptions = (
        "TP events use local EP request ownership and local CP sequence shards.",
        "tp=1 emits no network events; the exact zero is retained by this report.",
    )
    boundaries = (
        "Models only attention-output and MLP-output activation collectives.",
        "Does not infer framework fusion, overlap, topology, or contention.",
    )
    if parallel.tp == 1:
        return ParallelEventReport(
            "tp", (), assumptions, boundaries, pipeline_stage_count=parallel.pp
        )
    return _build_tp_report(
        stage_layers=validated.pipeline_layers,
        phases=(
            ("prefill", validated.series.prefill),
            ("decode", validated.series.decode),
        ),
        local_tokens=lambda invocation: _local_active_tokens(validated, invocation),
        hidden_size=validated.model.hidden_size,
        element_bytes=validated.model.activation_dtype.bytes,
        tp=parallel.tp,
        profile=parallel.tp_profile,
        pad=parallel.collective_padding,
        group_multiplicity=parallel.replicas * parallel.cp * parallel.ep,
        assumptions=assumptions,
        boundaries=boundaries,
    )


def build_pp_events(validated: ValidatedConfiguration) -> ParallelEventReport:
    """Generate adjacent-stage P2P activation transfers for matching PP lanes."""

    validated = _canonical_validated(validated)
    parallel = validated.parallel
    assumptions = (
        "PP events use local EP request ownership and local CP sequence shards.",
        "pp=1 emits no network events; the exact zero is retained by this report.",
        "Adjacent stages connect matching (replica, cp, ep, tp) coordinates.",
    )
    boundaries = (
        "Uses one full hidden activation per TP lane at every adjacent stage boundary.",
        "Does not model pipeline bubbles, scheduling, topology, overlap, or contention.",
    )
    if parallel.pp == 1:
        return ParallelEventReport(
            "pp", (), assumptions, boundaries, pipeline_stage_count=parallel.pp
        )

    events = []
    group_multiplicity = parallel.replicas * parallel.cp * parallel.ep * parallel.tp
    for phase, workload_invocations in (
        ("prefill", validated.series.prefill),
        ("decode", validated.series.decode),
    ):
        if not workload_invocations:
            continue
        invocations = tuple(
            _event_invocation(
                invocation,
                phase=phase,
                active_tokens=_local_active_tokens(validated, invocation),
                hidden_size=validated.model.hidden_size,
                element_bytes=validated.model.activation_dtype.bytes,
                repeat_count=1,
                traffic_builder=lambda elements, element_bytes: p2p(elements, element_bytes),
            )
            for invocation in workload_invocations
        )
        for source_stage in range(parallel.pp - 1):
            destination_stage = source_stage + 1
            events.append(
                ParallelCommunicationEvent(
                    id=f"pp.{phase}.stage_{source_stage}_to_{destination_stage}",
                    name=(
                        f"PP {phase} stage {source_stage} to {destination_stage} activation"
                    ),
                    dimension="pp",
                    phase=phase,
                    boundary=f"stage_{source_stage}_to_{destination_stage}",
                    primitive="p2p",
                    group_size=2,
                    group_multiplicity=group_multiplicity,
                    invocations=invocations,
                    source_stage=source_stage,
                    destination_stage=destination_stage,
                    lane_coordinates=_PP_LANE_COORDINATES,
                )
            )
    return ParallelEventReport(
        "pp",
        tuple(events),
        assumptions,
        boundaries,
        pipeline_stage_count=parallel.pp,
    )


def tp_events_for_uniform_decode(
    *,
    layers: int,
    batch: int,
    steps: int,
    hidden_size: int,
    element_bytes: int,
    tp: int,
    profile: Literal["allreduce", "reduce_scatter_allgather"] = "allreduce",
) -> ParallelEventReport:
    """Convenience worked-example builder using the production TP event arithmetic."""

    for field_name, value, minimum in (
        ("layers", layers, 1),
        ("batch", batch, 1),
        ("steps", steps, 0),
        ("hidden_size", hidden_size, 1),
        ("element_bytes", element_bytes, 1),
        ("tp", tp, 1),
    ):
        _require_int(value, field_name, minimum=minimum)
    if profile not in ("allreduce", "reduce_scatter_allgather"):
        raise ConfigError("profile must be 'allreduce' or 'reduce_scatter_allgather'.")
    assumptions = (
        "Uniform decode gives every invocation the same active batch.",
        "tp=1 emits no network events; the exact zero is retained by this report.",
    )
    boundaries = (
        "This convenience report contains decode activation collectives only.",
        "Does not infer prefill traffic, framework fusion, overlap, topology, or contention.",
    )
    if tp == 1 or steps == 0:
        return ParallelEventReport("tp", (), assumptions, boundaries, pipeline_stage_count=1)
    workload_invocations = tuple(
        Invocation(
            id=f"uniform.decode.{index}",
            name=f"Uniform decode invocation {index}",
            phase="decode",
            index=index,
            active_requests=batch,
            active_tokens=batch,
        )
        for index in range(steps)
    )
    return _build_tp_report(
        stage_layers=(layers,),
        phases=(("decode", workload_invocations),),
        local_tokens=lambda invocation: invocation.active_tokens or 0,
        hidden_size=hidden_size,
        element_bytes=element_bytes,
        tp=tp,
        profile=profile,
        pad=False,
        group_multiplicity=1,
        assumptions=assumptions,
        boundaries=boundaries,
    )


def _build_tp_report(
    *,
    stage_layers: tuple[int, ...],
    phases: Sequence[tuple[ParallelPhase, Sequence[Invocation]]],
    local_tokens: Callable[[Invocation], int],
    hidden_size: int,
    element_bytes: int,
    tp: int,
    profile: str,
    pad: bool,
    group_multiplicity: int,
    assumptions: tuple[str, ...],
    boundaries: tuple[str, ...],
) -> ParallelEventReport:
    primitives = (
        ("allreduce",)
        if profile == "allreduce"
        else ("allgather", "reducescatter")
    )
    events = []
    for stage, layer_count in enumerate(stage_layers):
        for phase, workload_invocations in phases:
            if not workload_invocations:
                continue
            for boundary in _TP_BOUNDARIES:
                for primitive in primitives:
                    builder = _PRIMITIVE_BUILDERS[primitive]
                    invocations = tuple(
                        _event_invocation(
                            invocation,
                            phase=phase,
                            active_tokens=local_tokens(invocation),
                            hidden_size=hidden_size,
                            element_bytes=element_bytes,
                            repeat_count=layer_count,
                            traffic_builder=lambda elements, bytes_, builder=builder: builder(
                                elements, bytes_, tp, pad
                            ),
                        )
                        for invocation in workload_invocations
                    )
                    events.append(
                        ParallelCommunicationEvent(
                            id=f"tp.{phase}.stage_{stage}.{boundary}.{primitive}",
                            name=f"TP {phase} stage {stage} {boundary} {primitive}",
                            dimension="tp",
                            phase=phase,
                            boundary=boundary,
                            primitive=primitive,
                            group_size=tp,
                            group_multiplicity=group_multiplicity,
                            invocations=invocations,
                            pipeline_stage=stage,
                        )
                    )
    return ParallelEventReport(
        "tp",
        tuple(events),
        assumptions,
        boundaries,
        pipeline_stage_count=len(stage_layers),
    )


def _event_invocation(
    workload_invocation: Invocation,
    *,
    phase: ParallelPhase,
    active_tokens: int,
    hidden_size: int,
    element_bytes: int,
    repeat_count: int,
    traffic_builder: Callable[[int, int], CollectiveTraffic],
) -> ParallelEventInvocation:
    if workload_invocation.index is None:
        raise ConfigError("workload invocation index must be present.")
    elements = active_tokens * hidden_size
    traffic = traffic_builder(elements, element_bytes)
    return ParallelEventInvocation(
        workload_invocation_id=workload_invocation.id,
        phase=phase,
        workload_index=workload_invocation.index,
        active_tokens=active_tokens,
        element_count=elements,
        element_bytes=element_bytes,
        repeat_count=repeat_count,
        traffic=traffic,
    )


def _local_active_tokens(
    validated: ValidatedConfiguration,
    invocation: Invocation,
    *,
    ep_index: int = 0,
    cp_index: int = 0,
) -> int:
    """Return active tokens for one validated canonical EP/CP ownership shard."""

    inputs = invocation.inputs
    if not isinstance(inputs, Mapping):
        raise ConfigError("workload invocation inputs must be a mapping.")
    active_indices = inputs.get("active_request_indices")
    if active_indices is None:
        if validated.parallel.ep != 1 or validated.parallel.cp != 1:
            raise ConfigError(
                "aggregate decode traces require ep=1 and cp=1 for local event ownership."
            )
        if invocation.active_requests is None:
            raise ConfigError("aggregate decode invocation requires active_requests.")
        return invocation.active_requests
    if isinstance(active_indices, (str, bytes)) or not isinstance(active_indices, Sequence):
        raise ConfigError("active_request_indices must be a sequence.")

    owned_requests = validated.expert_request_ranges[ep_index]
    local_indices = tuple(index for index in active_indices if index in owned_requests)
    if invocation.phase == "decode":
        return len(local_indices)
    if invocation.phase != "prefill":
        raise ConfigError("workload invocation phase must be prefill or decode.")
    return sum(
        len(validated.context_sequence_ranges[index][cp_index]) for index in local_indices
    )


def _canonical_validated(validated: object) -> ValidatedConfiguration:
    if not isinstance(validated, ValidatedConfiguration):
        raise ConfigError("validated must be a ValidatedConfiguration.")
    canonical = validate_configuration(
        validated.model,
        validated.workload,
        validated.parallel,
        validated.topology,
        series=validated.series,
    )
    if canonical != validated:
        raise ConfigError(
            "validated derived context must match canonical validation output; "
            "rebuild it with validate_configuration."
        )
    return canonical


__all__ = [
    "ParallelCommunicationEvent",
    "ParallelEventInvocation",
    "ParallelEventReport",
    "build_pp_events",
    "build_tp_events",
    "tp_events_for_uniform_decode",
]
