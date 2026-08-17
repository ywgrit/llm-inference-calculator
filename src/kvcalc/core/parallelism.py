"""Inference communication event generation for orthogonal parallel dimensions.

Events retain every workload invocation independently.  Event-family totals are
computed from those immutable invocation rows, so a caller cannot supply totals
that disagree with the selected collective primitive.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Literal, Mapping, Sequence

from kvcalc.domain.model import (
    ConfigError,
    ModelConfig,
    PDConfig,
    ParallelConfig,
    TopologyConfig,
    WorkloadConfig,
)
from kvcalc.domain.results import Invocation, ResultClass

from .collectives import (
    CollectiveTraffic,
    p2p,
    ring_allgather,
    ring_allreduce,
    ring_reducescatter,
    uniform_pairwise_alltoall,
)
from .kv_cache import KVLayout, build_kv_layout
from .paging import KVPlacementReport, allocate_pages, calculate_kv_report
from .placement import RankCoord, iter_rank_coords, pipeline_layer_allocation
from .validate import ValidatedConfiguration, validate_configuration
from .workload import WorkloadSeries


ParallelDimension = Literal["tp", "pp", "ep", "cp", "pd"]
ParallelPhase = Literal["prefill", "decode"]

_TP_BOUNDARIES = ("attention_output", "mlp_output")
_EP_BOUNDARIES = ("dispatch", "combine")
_CP_BOUNDARY = "kv_context_exchange"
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
    top_k: int | None = None
    payload_hidden: int | None = None
    ep_payload_mode: Literal["full_hidden", "tp_sharded"] | None = None
    lane_coordinates: tuple[str, ...] | Sequence[str] = field(default_factory=tuple)
    formula: str = field(init=False)
    substitution: str = field(init=False)
    assumptions: tuple[str, ...] = field(init=False)
    boundaries: tuple[str, ...] = field(init=False)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        _require_text(self.id, "event id")
        _require_text(self.name, "event name")
        if self.dimension not in ("tp", "pp", "ep", "cp"):
            raise ConfigError("event dimension must be 'tp', 'pp', 'ep', or 'cp'.")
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
        if self.top_k is not None:
            substitution += f", top_k={_format_exact_int(self.top_k)}"
        if self.payload_hidden is not None:
            substitution += f", payload_hidden={_format_exact_int(self.payload_hidden)}"
        if self.ep_payload_mode is not None:
            substitution += f", ep_payload_mode={self.ep_payload_mode}"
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
        object.__setattr__(
            self,
            "result_class",
            ResultClass.ESTIMATE if self.dimension == "ep" else ResultClass.EXACT,
        )

    def _validate_dimension_metadata(self) -> None:
        if self.dimension in ("tp", "ep", "cp"):
            if self.pipeline_stage is None:
                raise ConfigError(f"{self.dimension.upper()} events require pipeline_stage.")
            _require_int(self.pipeline_stage, "pipeline_stage", minimum=0)
            if self.source_stage is not None or self.destination_stage is not None:
                raise ConfigError(
                    f"{self.dimension.upper()} events do not use source_stage or destination_stage."
                )
            if self.lane_coordinates:
                raise ConfigError(
                    f"{self.dimension.upper()} events do not use PP lane_coordinates."
                )
            if self.dimension == "tp":
                if (
                    self.top_k is not None
                    or self.payload_hidden is not None
                    or self.ep_payload_mode is not None
                ):
                    raise ConfigError(
                        "TP events do not use top_k, payload_hidden, or ep_payload_mode."
                    )
                if self.boundary not in _TP_BOUNDARIES:
                    raise ConfigError("TP event boundary is not supported.")
                if self.primitive not in _PRIMITIVE_BUILDERS:
                    raise ConfigError("TP event primitive is not supported.")
            elif self.dimension == "ep":
                _require_int(self.top_k, "top_k", minimum=1)
                _require_int(self.payload_hidden, "payload_hidden", minimum=1)
                if self.ep_payload_mode not in ("full_hidden", "tp_sharded"):
                    raise ConfigError(
                        "EP events require ep_payload_mode 'full_hidden' or 'tp_sharded'."
                    )
                if self.boundary not in _EP_BOUNDARIES or self.primitive != "alltoall":
                    raise ConfigError(
                        "EP events require dispatch/combine uniform alltoall traffic."
                    )
                if any(
                    invocation.element_count
                    != invocation.active_tokens * self.top_k * self.payload_hidden
                    for invocation in self.invocations
                ):
                    raise ConfigError(
                        "EP invocation element_count must equal "
                        "active_tokens * top_k * payload_hidden."
                    )
            else:
                if (
                    self.top_k is not None
                    or self.payload_hidden is not None
                    or self.ep_payload_mode is not None
                ):
                    raise ConfigError(
                        "CP events do not use top_k, payload_hidden, or ep_payload_mode."
                    )
                if self.boundary != _CP_BOUNDARY or self.primitive != "allgather":
                    raise ConfigError("CP events require KV context exchange allgather traffic.")
            return

        if self.pipeline_stage is not None:
            raise ConfigError("PP events use source_stage and destination_stage, not pipeline_stage.")
        if (
            self.top_k is not None
            or self.payload_hidden is not None
            or self.ep_payload_mode is not None
        ):
            raise ConfigError(
                "PP events do not use top_k, payload_hidden, or ep_payload_mode."
            )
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
        if self.dimension == "pp":
            return common + (
                "Adjacent stages connect matching (replica, cp, ep, tp) coordinates.",
                "Each TP lane transfers the full hidden activation after TP reduction.",
            )
        if self.dimension == "ep":
            payload_assumption = (
                "EP payload width is explicitly TP-sharded."
                if self.ep_payload_mode == "tp_sharded"
                else "EP payload width uses the full hidden dimension."
            )
            return common + (
                "Uniform routing is a model assumption, not measured router behavior.",
                "An EP group varies ep and fixes (replica, pp, cp, tp).",
                "Dispatch and combine use activation dtype payloads.",
                payload_assumption,
            )
        return common + (
            "A CP group varies cp and fixes (replica, pp, ep, tp).",
            "Ring AllGather models a final KV message assembled from equal local blocks.",
            "KV payloads use model KV dtype and the canonical TP-local KV layout.",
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
class EventSourceEvidence:
    """Canonical immutable inputs from which production event reports are derived."""

    model: ModelConfig
    workload: WorkloadConfig
    series: WorkloadSeries
    parallel: ParallelConfig
    topology: TopologyConfig
    pipeline_layers: tuple[int, ...] | Sequence[int]

    def __post_init__(self) -> None:
        if not isinstance(self.model, ModelConfig):
            raise ConfigError("source evidence model must be a ModelConfig.")
        if not isinstance(self.workload, WorkloadConfig):
            raise ConfigError("source evidence workload must be a WorkloadConfig.")
        if not isinstance(self.series, WorkloadSeries):
            raise ConfigError("source evidence series must be a WorkloadSeries.")
        if not isinstance(self.parallel, ParallelConfig):
            raise ConfigError("source evidence parallel must be a ParallelConfig.")
        if not isinstance(self.topology, TopologyConfig):
            raise ConfigError("source evidence topology must be a TopologyConfig.")
        if isinstance(self.pipeline_layers, (str, bytes)) or not isinstance(
            self.pipeline_layers, Sequence
        ):
            raise ConfigError("source evidence pipeline_layers must be a sequence.")
        pipeline_layers = tuple(self.pipeline_layers)
        canonical = validate_configuration(
            self.model,
            self.workload,
            self.parallel,
            self.topology,
            series=self.series,
        )
        if canonical.series != self.series:
            raise ConfigError("source evidence series must match its workload.")
        if canonical.pipeline_layers != pipeline_layers:
            raise ConfigError("source evidence pipeline_layers must match canonical allocation.")
        object.__setattr__(self, "series", canonical.series)
        object.__setattr__(self, "pipeline_layers", pipeline_layers)


@dataclass(frozen=True, slots=True)
class ParallelEventReport:
    """Immutable aggregate of exact or explicitly modeled communication families."""

    dimension: ParallelDimension
    events: tuple[ParallelCommunicationEvent, ...] | Sequence[ParallelCommunicationEvent]
    assumptions: tuple[str, ...] | Sequence[str]
    boundaries: tuple[str, ...] | Sequence[str]
    pipeline_stage_count: int
    pipeline_layers: tuple[int, ...] | Sequence[int]
    parallel: ParallelConfig
    source_evidence: EventSourceEvidence
    formula: str = field(init=False)
    substitution: str = field(init=False)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        if self.dimension not in ("tp", "pp", "ep", "cp"):
            raise ConfigError("report dimension must be 'tp', 'pp', 'ep', or 'cp'.")
        if not isinstance(self.parallel, ParallelConfig):
            raise ConfigError("parallel must be a ParallelConfig.")
        if not isinstance(self.source_evidence, EventSourceEvidence):
            raise ConfigError("source_evidence must be EventSourceEvidence.")
        _require_int(self.pipeline_stage_count, "pipeline_stage_count", minimum=1)
        if isinstance(self.pipeline_layers, (str, bytes)) or not isinstance(
            self.pipeline_layers, Sequence
        ):
            raise ConfigError("pipeline_layers must be a sequence.")
        pipeline_layers = tuple(self.pipeline_layers)
        if len(pipeline_layers) != self.parallel.pp:
            raise ConfigError("pipeline_layers must contain exactly parallel.pp entries.")
        for layer_count in pipeline_layers:
            _require_int(layer_count, "pipeline_layers", minimum=1)
        try:
            expected_pipeline_layers = pipeline_layer_allocation(
                sum(pipeline_layers),
                self.parallel,
            )
        except ConfigError as error:
            raise ConfigError("pipeline_layers must match report parallel allocation.") from error
        if pipeline_layers != expected_pipeline_layers:
            raise ConfigError("pipeline_layers must match report parallel allocation.")
        object.__setattr__(self, "pipeline_layers", pipeline_layers)
        if pipeline_layers != self.source_evidence.pipeline_layers:
            raise ConfigError("pipeline_layers must match source evidence.")
        if isinstance(self.events, (str, bytes)) or not isinstance(self.events, Sequence):
            raise ConfigError("events must be a sequence.")
        events = tuple(self.events)
        if not all(isinstance(event, ParallelCommunicationEvent) for event in events):
            raise ConfigError("events must contain ParallelCommunicationEvent values.")
        if any(event.dimension != self.dimension for event in events):
            raise ConfigError("every event dimension must match the report dimension.")
        for event in events:
            if event.dimension != "pp":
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
        if self.pipeline_stage_count != self.parallel.pp:
            raise ConfigError("pipeline_stage_count must equal parallel.pp.")
        if self.pipeline_stage_count != len(pipeline_layers):
            raise ConfigError("pipeline_stage_count must equal len(pipeline_layers).")
        expected_group_size = {
            "tp": self.parallel.tp,
            "pp": 2,
            "ep": self.parallel.ep,
            "cp": self.parallel.cp,
        }[self.dimension]
        expected_group_multiplicity = {
            "tp": self.parallel.replicas * self.parallel.cp * self.parallel.ep,
            "pp": (
                self.parallel.replicas
                * self.parallel.cp
                * self.parallel.ep
                * self.parallel.tp
            ),
            "ep": self.parallel.replicas * self.parallel.cp * self.parallel.tp,
            "cp": self.parallel.replicas * self.parallel.ep * self.parallel.tp,
        }[self.dimension]
        if any(event.group_size != expected_group_size for event in events):
            raise ConfigError("event group_size must match report parallel.")
        if any(
            event.group_multiplicity != expected_group_multiplicity for event in events
        ):
            raise ConfigError("event group_multiplicity must match report parallel.")
        if not self.parallel.collective_padding and any(
            invocation.traffic.padding_bytes != 0
            or invocation.traffic.padded_elements
            != invocation.traffic.input_elements
            for event in events
            for invocation in event.invocations
        ):
            raise ConfigError(
                "parallel.collective_padding=false cannot retain padded traffic evidence."
            )
        if self.dimension in ("tp", "cp") and any(
            invocation.repeat_count != pipeline_layers[event.pipeline_stage]
            for event in events
            for invocation in event.invocations
            if event.pipeline_stage is not None
        ):
            raise ConfigError(
                f"{self.dimension.upper()} invocation repeat_count must match pipeline_layers."
            )
        if self.dimension == "pp" and any(
            invocation.repeat_count != 1
            for event in events
            for invocation in event.invocations
        ):
            raise ConfigError("PP invocation repeat_count must be one per boundary.")
        if self.dimension == "ep":
            repeats_by_stage: dict[int, set[int]] = {}
            for event in events:
                assert event.pipeline_stage is not None
                stage_repeats = repeats_by_stage.setdefault(event.pipeline_stage, set())
                stage_repeats.update(
                    invocation.repeat_count for invocation in event.invocations
                )
            if any(len(repeats) > 1 for repeats in repeats_by_stage.values()):
                raise ConfigError(
                    "EP repeat_count must be consistent within the same pipeline stage."
                )
            if any(
                next(iter(repeats)) > pipeline_layers[stage]
                for stage, repeats in repeats_by_stage.items()
                if repeats
            ):
                raise ConfigError("EP repeat_count must not exceed pipeline_layers.")
            expected_payload_mode = (
                "tp_sharded"
                if self.parallel.ep_payload_sharded_by_tp
                else "full_hidden"
            )
            if any(event.ep_payload_mode != expected_payload_mode for event in events):
                raise ConfigError("EP payload mode must match report parallel configuration.")
        if self.dimension == "tp" and self.parallel.tp > 1:
            expected_primitives = (
                {"allreduce"}
                if self.parallel.tp_profile == "allreduce"
                else {"allgather", "reducescatter"}
            )
            primitive_signatures: dict[tuple[str, int, str], list[str]] = {}
            for event in events:
                assert event.pipeline_stage is not None
                signature = (event.phase, event.pipeline_stage, event.boundary)
                primitive_signatures.setdefault(signature, []).append(event.primitive)
            if any(
                set(primitives) != expected_primitives
                or len(primitives) != len(expected_primitives)
                for primitives in primitive_signatures.values()
            ):
                raise ConfigError(
                    "parallel.tp_profile must match each TP primitive signature."
                )
        if self.parallel != self.source_evidence.parallel:
            raise ConfigError("report parallel must match source evidence.")
        self._validate_source_projection(events)
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "assumptions", _text_tuple(self.assumptions, "assumptions"))
        object.__setattr__(self, "boundaries", _text_tuple(self.boundaries, "boundaries"))
        quality = (
            "modeled estimate under stated routing assumptions"
            if self.dimension == "ep" and events
            else "exact"
        )
        formula = (
            "pipeline_stage_bytes = sum(event per-rank bytes incident on that stage); "
            f"report values are a {quality} worst-stage aggregation; "
            "cluster total = sum(event cluster total), where each event reconciles "
            "from immutable invocation traffic and includes group_multiplicity"
        )
        substitution = (
            f"events={_format_exact_int(len(events))}, "
            f"launches={_format_exact_int(self.launch_count)}, "
            "send_bytes_by_pipeline_stage="
            f"{_format_exact_int_tuple(self.send_bytes_by_pipeline_stage)}, "
            "recv_bytes_by_pipeline_stage="
            f"{_format_exact_int_tuple(self.recv_bytes_by_pipeline_stage)}, "
            f"pipeline_layers={_format_exact_int_tuple(self.pipeline_layers)}, "
            f"worst_stage_send={_format_exact_bytes(self.send_bytes_per_rank)}, "
            f"worst_stage_recv={_format_exact_bytes(self.recv_bytes_per_rank)}, "
            "one_group_aggregate="
            f"{_format_exact_bytes(self.one_group_aggregate_injected_bytes)}, "
            f"cluster_aggregate={_format_exact_bytes(self.cluster_aggregate_injected_bytes)}"
        )
        object.__setattr__(self, "formula", formula)
        object.__setattr__(self, "substitution", substitution)
        object.__setattr__(
            self,
            "result_class",
            ResultClass.ESTIMATE
            if self.dimension == "ep" and events
            else ResultClass.EXACT,
        )

    def _validate_source_projection(
        self,
        events: tuple[ParallelCommunicationEvent, ...],
    ) -> None:
        evidence = self.source_evidence
        validated = validate_configuration(
            evidence.model,
            evidence.workload,
            evidence.parallel,
            evidence.topology,
            series=evidence.series,
        )
        phase_invocations = {
            "prefill": validated.series.prefill,
            "decode": validated.series.decode,
        }
        nonempty_phases = tuple(
            phase for phase, invocations in phase_invocations.items() if invocations
        )
        expected_signatures: list[tuple[object, ...]] = []
        if self.dimension == "tp" and self.parallel.tp > 1:
            primitives = (
                ("allreduce",)
                if self.parallel.tp_profile == "allreduce"
                else ("allgather", "reducescatter")
            )
            expected_signatures = [
                (phase, stage, boundary, primitive)
                for phase in nonempty_phases
                for stage in range(self.parallel.pp)
                for boundary in _TP_BOUNDARIES
                for primitive in primitives
            ]
        elif self.dimension == "pp" and self.parallel.pp > 1:
            expected_signatures = [
                (
                    phase,
                    source_stage,
                    source_stage + 1,
                    f"stage_{source_stage}_to_{source_stage + 1}",
                    "p2p",
                )
                for phase in nonempty_phases
                for source_stage in range(self.parallel.pp - 1)
            ]
        elif self.dimension == "ep" and self.parallel.ep > 1:
            assert validated.model.moe is not None
            stage_moe_layers = _stage_moe_layer_counts(
                validated.pipeline_layers,
                dense_layers=validated.model.moe.dense_layers,
            )
            expected_signatures = [
                (phase, stage, boundary, "alltoall")
                for phase in nonempty_phases
                for stage, moe_layers in enumerate(stage_moe_layers)
                if moe_layers > 0
                for boundary in _EP_BOUNDARIES
            ]
        elif self.dimension == "cp" and self.parallel.cp > 1:
            expected_signatures = [
                ("prefill", stage, _CP_BOUNDARY, "allgather")
                for stage in range(self.parallel.pp)
            ]

        actual_signatures = [
            (
                (
                    event.phase,
                    event.source_stage,
                    event.destination_stage,
                    event.boundary,
                    event.primitive,
                )
                if self.dimension == "pp"
                else (
                    event.phase,
                    event.pipeline_stage,
                    event.boundary,
                    event.primitive,
                )
            )
            for event in events
        ]
        if Counter(actual_signatures) != Counter(expected_signatures):
            raise ConfigError(
                f"{self.dimension.upper()} event signatures must exactly match source evidence."
            )

        layout = build_kv_layout(validated.model, validated.parallel)
        stage_moe_layers = (
            _stage_moe_layer_counts(
                validated.pipeline_layers,
                dense_layers=validated.model.moe.dense_layers,
            )
            if validated.model.moe is not None
            else tuple(0 for _ in validated.pipeline_layers)
        )
        expected_ep_payload_hidden = (
            validated.model.hidden_size // validated.parallel.tp
            if validated.parallel.ep_payload_sharded_by_tp
            else validated.model.hidden_size
        )
        expected_ep_mode = (
            "tp_sharded"
            if validated.parallel.ep_payload_sharded_by_tp
            else "full_hidden"
        )
        for event in events:
            source_invocations = phase_invocations[event.phase]
            expected_invocation_keys = tuple(
                (invocation.id, invocation.index) for invocation in source_invocations
            )
            actual_invocation_keys = tuple(
                (invocation.workload_invocation_id, invocation.workload_index)
                for invocation in event.invocations
            )
            if actual_invocation_keys != expected_invocation_keys:
                raise ConfigError(
                    "event invocations must exactly match phase source evidence."
                )
            if self.dimension == "ep" and (
                validated.model.moe is None
                or event.top_k != validated.model.moe.top_k
                or event.payload_hidden != expected_ep_payload_hidden
                or event.ep_payload_mode != expected_ep_mode
            ):
                raise ConfigError("EP factor metadata must exactly match source evidence.")
            for invocation, source_invocation in zip(
                event.invocations,
                source_invocations,
                strict=True,
            ):
                active_tokens = _local_active_tokens(validated, source_invocation)
                if invocation.active_tokens != active_tokens:
                    raise ConfigError("invocation active_tokens must match source evidence.")
                if self.dimension in ("tp", "pp"):
                    expected_elements = active_tokens * validated.model.hidden_size
                    expected_element_bytes = validated.model.activation_dtype.bytes
                    expected_repeat = (
                        validated.pipeline_layers[event.pipeline_stage]
                        if self.dimension == "tp"
                        else 1
                    )
                elif self.dimension == "ep":
                    assert validated.model.moe is not None
                    assert event.pipeline_stage is not None
                    expected_elements = (
                        active_tokens
                        * validated.model.moe.top_k
                        * expected_ep_payload_hidden
                    )
                    expected_element_bytes = validated.model.activation_dtype.bytes
                    expected_repeat = stage_moe_layers[event.pipeline_stage]
                else:
                    assert event.pipeline_stage is not None
                    expected_elements = (
                        active_tokens
                        * validated.parallel.cp
                        * layout.local_elements_per_token_per_layer
                    )
                    expected_element_bytes = validated.model.kv_dtype.bytes
                    expected_repeat = validated.pipeline_layers[event.pipeline_stage]
                if (
                    invocation.element_count != expected_elements
                    or invocation.element_bytes != expected_element_bytes
                    or invocation.repeat_count != expected_repeat
                ):
                    raise ConfigError(
                        "invocation shape, dtype, and repeat_count must match source evidence."
                    )

    @property
    def launch_count(self) -> int:
        return sum(event.launch_count for event in self.events)

    @property
    def cluster_launch_count(self) -> int:
        return sum(event.launch_count * event.group_multiplicity for event in self.events)

    @property
    def send_bytes_per_rank(self) -> int:
        """Return the worst-stage send volume under this report's result class."""

        return max(self.send_bytes_by_pipeline_stage, default=0)

    @property
    def recv_bytes_per_rank(self) -> int:
        """Return the worst-stage receive volume under this report's result class."""

        return max(self.recv_bytes_by_pipeline_stage, default=0)

    @property
    def send_bytes_by_pipeline_stage(self) -> tuple[int, ...]:
        totals = [0] * self.pipeline_stage_count
        for event in self.events:
            stage = event.pipeline_stage if event.dimension != "pp" else event.source_stage
            assert stage is not None
            totals[stage] += event.send_bytes_per_rank
        return tuple(totals)

    @property
    def recv_bytes_by_pipeline_stage(self) -> tuple[int, ...]:
        totals = [0] * self.pipeline_stage_count
        for event in self.events:
            stage = event.pipeline_stage if event.dimension != "pp" else event.destination_stage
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


@dataclass(frozen=True, slots=True)
class PDTransferEvent:
    """One exact point-to-point KV transfer between matching PD rank coordinates."""

    id: str
    linear_rank: int
    coord: RankCoord
    source_node: int
    source_local_gpu: int
    destination_node: int
    destination_local_gpu: int
    payload_mode: Literal["effective", "allocated"]
    effective_prompt_bytes: int
    allocated_prompt_bytes: int
    payload_bytes: int
    traffic: CollectiveTraffic
    formula: str = field(init=False)
    substitution: str = field(init=False)
    assumptions: tuple[str, ...] = field(init=False)
    boundaries: tuple[str, ...] = field(init=False)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        _require_text(self.id, "event id")
        _require_int(self.linear_rank, "linear_rank", minimum=0)
        if not isinstance(self.coord, RankCoord):
            raise ConfigError("coord must be a RankCoord.")
        for axis in ("replica", "pp", "cp", "ep", "tp"):
            _require_int(getattr(self.coord, axis), f"coord.{axis}", minimum=0)
        for field_name in (
            "source_node",
            "source_local_gpu",
            "destination_node",
            "destination_local_gpu",
            "effective_prompt_bytes",
            "allocated_prompt_bytes",
            "payload_bytes",
        ):
            _require_int(getattr(self, field_name), field_name, minimum=0)
        if self.source_node == self.destination_node:
            raise ConfigError("PD source and destination endpoints must use different nodes.")
        if self.source_local_gpu != self.destination_local_gpu:
            raise ConfigError("PD v1 source and destination local GPU indices must match.")
        if self.payload_mode not in ("effective", "allocated"):
            raise ConfigError("payload_mode must be 'effective' or 'allocated'.")
        if self.allocated_prompt_bytes < self.effective_prompt_bytes:
            raise ConfigError(
                "allocated_prompt_bytes must not be smaller than effective_prompt_bytes."
            )
        expected_payload_bytes = (
            self.effective_prompt_bytes
            if self.payload_mode == "effective"
            else self.allocated_prompt_bytes
        )
        if self.payload_bytes != expected_payload_bytes:
            raise ConfigError("payload_bytes must select exact prompt bytes by payload_mode.")
        if not isinstance(self.traffic, CollectiveTraffic):
            raise ConfigError("traffic must be CollectiveTraffic.")
        if (
            self.traffic.primitive != "p2p"
            or self.traffic.input_elements != self.payload_bytes
            or self.traffic.element_bytes != 1
        ):
            raise ConfigError("PD traffic must be byte-granular p2p traffic for payload_bytes.")
        object.__setattr__(
            self,
            "formula",
            "payload_bytes = effective_prompt_bytes when mode=effective else "
            "allocated_prompt_bytes; p2p bytes = payload_bytes",
        )
        object.__setattr__(
            self,
            "substitution",
            f"linear_rank={_format_exact_int(self.linear_rank)}, "
            f"payload_mode={self.payload_mode}, "
            f"effective_prompt={_format_exact_bytes(self.effective_prompt_bytes)}, "
            f"allocated_prompt={_format_exact_bytes(self.allocated_prompt_bytes)}, "
            f"payload={_format_exact_bytes(self.payload_bytes)}",
        )
        object.__setattr__(
            self,
            "assumptions",
            (
                "Source and destination use the same canonical TP-fastest rank coordinate.",
                "PD v1 transfers one selected KV payload per rank without resharding.",
            ),
        )
        object.__setattr__(
            self,
            "boundaries",
            self.traffic.boundaries
            + (
                "Endpoint evidence is retained; node scope and timing are classified later.",
            ),
        )

    @property
    def send_bytes(self) -> int:
        return self.traffic.send_bytes_per_rank

    @property
    def recv_bytes(self) -> int:
        return self.traffic.recv_bytes_per_rank

    @property
    def source_coord(self) -> RankCoord:
        return self.coord

    @property
    def destination_coord(self) -> RankCoord:
        return self.coord


@dataclass(frozen=True, slots=True)
class PDTransferReport:
    """Immutable aggregate of one-to-one PD KV transfer rows."""

    events: tuple[PDTransferEvent, ...] | Sequence[PDTransferEvent]
    assumptions: tuple[str, ...] | Sequence[str]
    boundaries: tuple[str, ...] | Sequence[str]
    parallel: ParallelConfig
    gpus_per_node: int
    source_nodes: tuple[int, ...] | Sequence[int]
    destination_nodes: tuple[int, ...] | Sequence[int]
    pd_config: PDConfig
    source_evidence: EventSourceEvidence
    formula: str = field(init=False)
    substitution: str = field(init=False)
    dimension: Literal["pd"] = field(init=False, default="pd")
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        if isinstance(self.events, (str, bytes)) or not isinstance(self.events, Sequence):
            raise ConfigError("events must be a sequence.")
        events = tuple(self.events)
        if not all(isinstance(event, PDTransferEvent) for event in events):
            raise ConfigError("events must contain PDTransferEvent values.")
        if not isinstance(self.parallel, ParallelConfig):
            raise ConfigError("parallel must be a ParallelConfig.")
        if not isinstance(self.pd_config, PDConfig):
            raise ConfigError("pd_config must be a PDConfig.")
        if not isinstance(self.source_evidence, EventSourceEvidence):
            raise ConfigError("source_evidence must be EventSourceEvidence.")
        _require_int(self.gpus_per_node, "gpus_per_node", minimum=1)
        node_lists = {}
        for field_name in ("source_nodes", "destination_nodes"):
            values = getattr(self, field_name)
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise ConfigError(f"{field_name} must be a sequence.")
            nodes = tuple(values)
            for node in nodes:
                _require_int(node, field_name, minimum=0)
            if len(set(nodes)) != len(nodes):
                raise ConfigError(f"{field_name} must not contain duplicate nodes.")
            node_lists[field_name] = nodes
            object.__setattr__(self, field_name, nodes)
        if node_lists["source_nodes"] != self.pd_config.source_nodes or (
            node_lists["destination_nodes"] != self.pd_config.destination_nodes
        ):
            raise ConfigError("report ordered node lists must match PD config.")
        if tuple(event.linear_rank for event in events) != tuple(range(len(events))):
            raise ConfigError(
                "PD canonical rank rows must be contiguous in linear-rank order."
            )
        if events and self.parallel.replicas != 1:
            raise ConfigError("PD v1 event coordinates require parallel.replicas=1.")
        if tuple(event.coord for event in events) != (
            iter_rank_coords(self.parallel) if events else ()
        ):
            raise ConfigError(
                "PD canonical rank rows and coordinates must exactly match the canonical "
                "parallel lattice."
            )
        if len({event.payload_mode for event in events}) > 1:
            raise ConfigError("PD events in one report must use the same payload_mode.")
        if bool(events) != self.pd_config.enabled:
            raise ConfigError(
                "PD canonical rank rows must match the config enabled state."
            )
        if any(event.payload_mode != self.pd_config.payload_mode for event in events):
            raise ConfigError("event payload_mode must match PD config.")
        source_endpoints = {
            (event.source_node, event.source_local_gpu) for event in events
        }
        destination_endpoints = {
            (event.destination_node, event.destination_local_gpu) for event in events
        }
        if len(source_endpoints) != len(events) or len(destination_endpoints) != len(events):
            raise ConfigError("PD source and destination endpoints must be unique.")
        source_node_set = set(node_lists["source_nodes"])
        destination_node_set = set(node_lists["destination_nodes"])
        if events and source_node_set & destination_node_set:
            raise ConfigError("PD source and destination node sets must not overlap.")
        if events:
            if (
                len(node_lists["source_nodes"]) * self.gpus_per_node
                < self.parallel.required_gpus
                or len(node_lists["destination_nodes"]) * self.gpus_per_node
                < self.parallel.required_gpus
            ):
                raise ConfigError("PD ordered node slots must cover the parallel lattice.")
            for event in events:
                node_slot, local_gpu = divmod(event.linear_rank, self.gpus_per_node)
                if (
                    event.source_node != node_lists["source_nodes"][node_slot]
                    or event.destination_node
                    != node_lists["destination_nodes"][node_slot]
                    or event.source_local_gpu != local_gpu
                    or event.destination_local_gpu != local_gpu
                ):
                    raise ConfigError(
                        "PD event endpoints must match ordered node slots and local GPU indices."
                    )
        evidence = self.source_evidence
        if self.parallel != evidence.parallel:
            raise ConfigError("PD parallel must match source evidence.")
        if self.gpus_per_node != evidence.topology.gpus_per_node:
            raise ConfigError("PD gpus_per_node must match source evidence topology.")
        evidence_pd = evidence.topology.pd if evidence.topology.pd is not None else PDConfig()
        if self.pd_config != evidence_pd:
            raise ConfigError("PD config must match source evidence topology.")
        canonical = validate_configuration(
            evidence.model,
            evidence.workload,
            evidence.parallel,
            evidence.topology,
            series=evidence.series,
        )
        if events:
            canonical_kv = calculate_kv_report(canonical)
            if len(events) != len(canonical_kv.ranks):
                raise ConfigError("PD events must contain every canonical rank row exactly once.")
            for event, rank in zip(events, canonical_kv.ranks, strict=True):
                expected_effective = rank.bytes.prompt_bytes
                expected_allocated = (
                    allocate_pages(rank.local_prompt_lengths, rank.block_size).allocated_tokens
                    * rank.local_layer_count
                    * rank.local_bytes_per_token_per_layer
                )
                if (
                    event.linear_rank != rank.linear_rank
                    or event.coord != rank.coord
                    or event.effective_prompt_bytes != expected_effective
                    or event.allocated_prompt_bytes != expected_allocated
                ):
                    raise ConfigError(
                        "PD canonical rank prompt byte evidence must match source evidence."
                    )
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "assumptions", _text_tuple(self.assumptions, "assumptions"))
        object.__setattr__(self, "boundaries", _text_tuple(self.boundaries, "boundaries"))
        object.__setattr__(self, "formula", "total_payload_bytes = sum(event.payload_bytes)")
        object.__setattr__(
            self,
            "substitution",
            f"transfers={_format_exact_int(len(events))}, "
            f"total_payload={_format_exact_bytes(self.total_payload_bytes)}",
        )

    @property
    def total_payload_bytes(self) -> int:
        return sum(event.payload_bytes for event in self.events)

    @property
    def cluster_aggregate_injected_bytes(self) -> int:
        return sum(event.traffic.aggregate_injected_bytes for event in self.events)


@dataclass(frozen=True, slots=True)
class ParallelEventBundle:
    """All inference communication dimensions built from one canonical configuration."""

    tp: ParallelEventReport
    pp: ParallelEventReport
    ep: ParallelEventReport
    cp: ParallelEventReport
    pd: PDTransferReport
    parallel: ParallelConfig
    topology: TopologyConfig

    def __post_init__(self) -> None:
        expected = (
            ("tp", self.tp),
            ("pp", self.pp),
            ("ep", self.ep),
            ("cp", self.cp),
        )
        if any(
            not isinstance(report, ParallelEventReport) or report.dimension != dimension
            for dimension, report in expected
        ):
            raise ConfigError("bundle TP/PP/EP/CP reports must match their dimensions.")
        if not isinstance(self.pd, PDTransferReport):
            raise ConfigError("bundle pd must be a PDTransferReport.")
        if not isinstance(self.parallel, ParallelConfig):
            raise ConfigError("bundle parallel must be a ParallelConfig.")
        if not isinstance(self.topology, TopologyConfig):
            raise ConfigError("bundle topology must be a TopologyConfig.")
        if self.parallel.required_gpus > self.topology.available_gpus:
            raise ConfigError(
                "bundle parallel.required_gpus must not exceed topology.available_gpus."
            )
        if self.pd.parallel != self.parallel:
            raise ConfigError("PD lattice must match bundle parallel.")
        topology_pd = self.topology.pd if self.topology.pd is not None else PDConfig()
        if self.pd.pd_config != topology_pd:
            raise ConfigError("PD config must match bundle topology.")
        if topology_pd.enabled and any(
            node >= self.topology.nodes
            for node in (*topology_pd.source_nodes, *topology_pd.destination_nodes)
        ):
            raise ConfigError("PD node ids must be less than topology.nodes.")
        if self.pd.gpus_per_node != self.topology.gpus_per_node:
            raise ConfigError("PD gpus_per_node must match bundle topology.")
        stage_counts = {report.pipeline_stage_count for _dimension, report in expected}
        if stage_counts != {self.parallel.pp}:
            raise ConfigError("bundle reports must use one matching pipeline_stage_count.")
        pipeline_layer_vectors = {
            report.pipeline_layers for _dimension, report in expected
        }
        if len(pipeline_layer_vectors) != 1:
            raise ConfigError("bundle reports must use matching pipeline_layers.")
        for dimension, report in expected:
            if report.parallel != self.parallel:
                raise ConfigError(
                    f"{dimension.upper()} report parallel must match bundle parallel."
                )
        source_evidence = self.tp.source_evidence
        if any(
            report.source_evidence != source_evidence
            for _dimension, report in expected[1:]
        ) or self.pd.source_evidence != source_evidence:
            raise ConfigError("all bundle reports must use matching source evidence.")
        if source_evidence.parallel != self.parallel:
            raise ConfigError("bundle parallel must match source evidence.")
        if source_evidence.topology != self.topology:
            raise ConfigError("bundle topology must match source evidence.")
        for dimension, report, degree in (
            ("TP", self.tp, self.parallel.tp),
            ("EP", self.ep, self.parallel.ep),
            ("CP", self.cp, self.parallel.cp),
        ):
            if any(event.group_size != degree for event in report.events):
                raise ConfigError(
                    f"{dimension} report group sizes must match bundle parallel."
                )


@dataclass(frozen=True, slots=True)
class UniformTPDecodeSummary:
    """Self-validating TP worked example independent of canonical configuration reports."""

    layers: int
    batch: int
    steps: int
    hidden_size: int
    element_bytes: int
    tp: int
    profile: Literal["allreduce", "reduce_scatter_allgather"]
    events: tuple[ParallelCommunicationEvent, ...] | Sequence[ParallelCommunicationEvent]
    formula: str = field(init=False)
    substitution: str = field(init=False)
    assumptions: tuple[str, ...] = field(init=False)
    boundaries: tuple[str, ...] = field(init=False)
    dimension: Literal["tp"] = field(init=False, default="tp")
    pipeline_stage_count: int = field(init=False, default=1)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        for field_name, value, minimum in (
            ("layers", self.layers, 1),
            ("batch", self.batch, 1),
            ("steps", self.steps, 0),
            ("hidden_size", self.hidden_size, 1),
            ("element_bytes", self.element_bytes, 1),
            ("tp", self.tp, 1),
        ):
            _require_int(value, f"uniform TP decode {field_name}", minimum=minimum)
        if self.profile not in ("allreduce", "reduce_scatter_allgather"):
            raise ConfigError(
                "uniform TP decode profile must be 'allreduce' or "
                "'reduce_scatter_allgather'."
            )
        if isinstance(self.events, (str, bytes)) or not isinstance(
            self.events, Sequence
        ):
            raise ConfigError("uniform TP decode events must be a sequence.")
        events = tuple(self.events)
        if not all(isinstance(event, ParallelCommunicationEvent) for event in events):
            raise ConfigError(
                "uniform TP decode events must contain communication events."
            )
        primitives = (
            ("allreduce",)
            if self.profile == "allreduce"
            else ("allgather", "reducescatter")
        )
        expected_signatures = (
            []
            if self.tp == 1 or self.steps == 0
            else [
                ("decode", 0, boundary, primitive)
                for boundary in _TP_BOUNDARIES
                for primitive in primitives
            ]
        )
        actual_signatures = [
            (event.phase, event.pipeline_stage, event.boundary, event.primitive)
            for event in events
        ]
        if Counter(actual_signatures) != Counter(expected_signatures):
            raise ConfigError(
                "uniform TP decode event signatures must exactly match retained inputs."
            )
        expected_invocations = tuple(
            (f"uniform.decode.{index}", index) for index in range(self.steps)
        )
        for event in events:
            if event.group_size != self.tp or event.group_multiplicity != 1:
                raise ConfigError(
                    "uniform TP decode TP group metadata must match retained inputs."
                )
            if any(
                invocation.traffic.padding_bytes != 0
                or invocation.traffic.padded_elements
                != invocation.traffic.input_elements
                for invocation in event.invocations
            ):
                raise ConfigError("uniform TP decode traffic must be unpadded.")
            actual_invocations = tuple(
                (invocation.workload_invocation_id, invocation.workload_index)
                for invocation in event.invocations
            )
            if actual_invocations != expected_invocations:
                raise ConfigError(
                    "uniform TP decode invocations must exactly match retained steps."
                )
            if any(
                invocation.active_tokens != self.batch
                or invocation.element_count != self.batch * self.hidden_size
                or invocation.element_bytes != self.element_bytes
                or invocation.repeat_count != self.layers
                for invocation in event.invocations
            ):
                raise ConfigError(
                    "uniform TP decode invocation shape must match retained inputs."
                )
        object.__setattr__(self, "events", events)
        object.__setattr__(
            self,
            "formula",
            "summary bytes = sum(exact TP event bytes for two activation boundaries)",
        )
        object.__setattr__(
            self,
            "substitution",
            f"events={_format_exact_int(len(events))}, "
            f"launches={_format_exact_int(self.launch_count)}, "
            f"send={_format_exact_bytes(self.send_bytes_per_rank)}, "
            f"recv={_format_exact_bytes(self.recv_bytes_per_rank)}",
        )
        object.__setattr__(
            self,
            "assumptions",
            (
                "Uniform decode gives every invocation the same active batch.",
                "tp=1 or steps=0 retains an exact empty worked summary.",
            ),
        )
        object.__setattr__(
            self,
            "boundaries",
            (
                "This worked summary contains decode activation collectives only.",
                "It is not a canonical configuration-derived ParallelEventReport.",
            ),
        )

    @property
    def pipeline_layers(self) -> tuple[int, ...]:
        return (self.layers,)

    @property
    def parallel(self) -> ParallelConfig:
        return ParallelConfig(tp=self.tp, tp_profile=self.profile)

    @property
    def launch_count(self) -> int:
        return sum(event.launch_count for event in self.events)

    @property
    def cluster_launch_count(self) -> int:
        return sum(
            event.group_multiplicity * event.launch_count for event in self.events
        )

    @property
    def send_bytes_per_rank(self) -> int:
        return sum(event.send_bytes_per_rank for event in self.events)

    @property
    def send_bytes_by_pipeline_stage(self) -> tuple[int, ...]:
        return (self.send_bytes_per_rank,)

    @property
    def recv_bytes_per_rank(self) -> int:
        return sum(event.recv_bytes_per_rank for event in self.events)

    @property
    def recv_bytes_by_pipeline_stage(self) -> tuple[int, ...]:
        return (self.recv_bytes_per_rank,)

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
    source_evidence = _source_evidence(validated)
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
            "tp",
            (),
            assumptions,
            boundaries,
            pipeline_stage_count=parallel.pp,
            pipeline_layers=validated.pipeline_layers,
            parallel=parallel,
            source_evidence=source_evidence,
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
        parallel=parallel,
        source_evidence=source_evidence,
    )


def build_pp_events(validated: ValidatedConfiguration) -> ParallelEventReport:
    """Generate adjacent-stage P2P activation transfers for matching PP lanes."""

    validated = _canonical_validated(validated)
    source_evidence = _source_evidence(validated)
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
            "pp",
            (),
            assumptions,
            boundaries,
            pipeline_stage_count=parallel.pp,
            pipeline_layers=validated.pipeline_layers,
            parallel=parallel,
            source_evidence=source_evidence,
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
        pipeline_layers=validated.pipeline_layers,
        parallel=parallel,
        source_evidence=source_evidence,
    )


def build_ep_events(validated: ValidatedConfiguration) -> ParallelEventReport:
    """Model uniform MoE dispatch/combine AllToAll traffic per pipeline stage."""

    validated = _canonical_validated(validated)
    source_evidence = _source_evidence(validated)
    parallel = validated.parallel
    assumptions = (
        "Uniform routing is an explicit estimate assumption, not measured router behavior.",
        "Every EP source rank uses validated equal local active-token ownership.",
        "ep=1 emits no network events; the exact zero is retained by this report.",
    )
    boundaries = (
        "Models activation payload bytes for MoE dispatch and combine only.",
        "Excludes load imbalance, router metadata, capacity padding, token drop, and DeepEP.",
        "Excludes topology mapping, runtime fusion, overlap, contention, and time.",
    )
    if parallel.ep == 1:
        return ParallelEventReport(
            "ep",
            (),
            assumptions,
            boundaries,
            pipeline_stage_count=parallel.pp,
            pipeline_layers=validated.pipeline_layers,
            parallel=parallel,
            source_evidence=source_evidence,
        )
    moe = validated.model.moe
    if moe is None:
        raise ConfigError("EP events require a MoE model when ep>1.")

    payload_hidden = (
        validated.model.hidden_size // parallel.tp
        if parallel.ep_payload_sharded_by_tp
        else validated.model.hidden_size
    )
    stage_moe_layers = _stage_moe_layer_counts(
        validated.pipeline_layers,
        dense_layers=moe.dense_layers,
    )
    events = []
    for stage, local_moe_layers in enumerate(stage_moe_layers):
        if local_moe_layers == 0:
            continue
        for phase, workload_invocations in (
            ("prefill", validated.series.prefill),
            ("decode", validated.series.decode),
        ):
            if not workload_invocations:
                continue
            for boundary in _EP_BOUNDARIES:
                invocations = tuple(
                    _event_invocation(
                        invocation,
                        phase=phase,
                        active_tokens=_local_active_tokens(validated, invocation),
                        hidden_size=moe.top_k * payload_hidden,
                        element_bytes=validated.model.activation_dtype.bytes,
                        repeat_count=local_moe_layers,
                        traffic_builder=lambda elements, element_bytes: uniform_pairwise_alltoall(
                            elements,
                            element_bytes,
                            parallel.ep,
                            parallel.collective_padding,
                        ),
                    )
                    for invocation in workload_invocations
                )
                events.append(
                    ParallelCommunicationEvent(
                        id=f"ep.{phase}.stage_{stage}.{boundary}.alltoall",
                        name=f"EP {phase} stage {stage} MoE {boundary} alltoall estimate",
                        dimension="ep",
                        phase=phase,
                        boundary=boundary,
                        primitive="alltoall",
                        group_size=parallel.ep,
                        group_multiplicity=parallel.replicas * parallel.cp * parallel.tp,
                        invocations=invocations,
                        pipeline_stage=stage,
                        top_k=moe.top_k,
                        payload_hidden=payload_hidden,
                        ep_payload_mode=(
                            "tp_sharded"
                            if parallel.ep_payload_sharded_by_tp
                            else "full_hidden"
                        ),
                    )
                )
    return ParallelEventReport(
        "ep",
        tuple(events),
        assumptions,
        boundaries,
        pipeline_stage_count=parallel.pp,
        pipeline_layers=validated.pipeline_layers,
        parallel=parallel,
        source_evidence=source_evidence,
    )


def build_cp_events(
    validated: ValidatedConfiguration,
    layout: KVLayout | None = None,
) -> ParallelEventReport:
    """Model prefill KV context exchange as a ring AllGather per local layer."""

    validated = _canonical_validated(validated)
    source_evidence = _source_evidence(validated)
    parallel = validated.parallel
    assumptions = (
        "CP events use validated equal contiguous sequence shards.",
        "Ring KV exchange is modeled as AllGather with M equal to the final gathered KV message.",
        "cp=1 emits no network events; the exact zero is retained by this report.",
    )
    boundaries = (
        "Models one canonical TP-local KV block exchange per local layer and prefill invocation.",
        "Excludes decode CP, attention compute, topology, overlap, contention, and time.",
    )
    expected_layout = build_kv_layout(validated.model, parallel)
    selected_layout = expected_layout if layout is None else layout
    if not isinstance(selected_layout, KVLayout) or selected_layout != expected_layout:
        raise ConfigError("layout must match the model and parallel config in validated.")
    if parallel.cp == 1:
        return ParallelEventReport(
            "cp",
            (),
            assumptions,
            boundaries,
            pipeline_stage_count=parallel.pp,
            pipeline_layers=validated.pipeline_layers,
            parallel=parallel,
            source_evidence=source_evidence,
        )

    events = []
    group_multiplicity = parallel.replicas * parallel.ep * parallel.tp
    for stage, local_layers in enumerate(validated.pipeline_layers):
        invocations = tuple(
            _event_invocation(
                invocation,
                phase="prefill",
                active_tokens=_local_active_tokens(validated, invocation),
                hidden_size=(
                    parallel.cp * selected_layout.local_elements_per_token_per_layer
                ),
                element_bytes=validated.model.kv_dtype.bytes,
                repeat_count=local_layers,
                traffic_builder=lambda elements, element_bytes: ring_allgather(
                    elements, element_bytes, parallel.cp, False
                ),
            )
            for invocation in validated.series.prefill
        )
        if not invocations:
            continue
        events.append(
            ParallelCommunicationEvent(
                id=f"cp.prefill.stage_{stage}.{_CP_BOUNDARY}.allgather",
                name=f"CP prefill stage {stage} KV context exchange allgather",
                dimension="cp",
                phase="prefill",
                boundary=_CP_BOUNDARY,
                primitive="allgather",
                group_size=parallel.cp,
                group_multiplicity=group_multiplicity,
                invocations=invocations,
                pipeline_stage=stage,
            )
        )
    return ParallelEventReport(
        "cp",
        tuple(events),
        assumptions,
        boundaries,
        pipeline_stage_count=parallel.pp,
        pipeline_layers=validated.pipeline_layers,
        parallel=parallel,
        source_evidence=source_evidence,
    )


def build_pd_events(
    validated: ValidatedConfiguration,
    kv_report: KVPlacementReport | None,
    *,
    destination_layout: KVLayout | None = None,
    destination_parallel: ParallelConfig | None = None,
) -> PDTransferReport:
    """Build one byte-exact P2P KV transfer for every matching PD rank coordinate."""

    validated = _canonical_validated(validated)
    source_evidence = _source_evidence(validated)
    assumptions = (
        "PD v1 maps source and destination canonical rank coordinates one-to-one.",
        "PD transfers prompt KV once; effective uses prompt bytes and allocated applies "
        "per-request prompt page rounding.",
    )
    boundaries = (
        "Endpoint node and local-GPU evidence is retained without classifying link scope.",
        "Excludes resharding, protocol overhead, topology bandwidth, overlap, contention, and time.",
    )
    pd = validated.topology.pd
    if pd is None or not pd.enabled:
        disabled_pd = pd if pd is not None else PDConfig()
        return PDTransferReport(
            events=(),
            assumptions=assumptions,
            boundaries=boundaries,
            parallel=validated.parallel,
            gpus_per_node=validated.topology.gpus_per_node,
            source_nodes=disabled_pd.source_nodes,
            destination_nodes=disabled_pd.destination_nodes,
            pd_config=disabled_pd,
            source_evidence=source_evidence,
        )
    expected_source_layout = build_kv_layout(validated.model, validated.parallel)
    if kv_report is None:
        kv_report = calculate_kv_report(validated, expected_source_layout)
    else:
        if not isinstance(kv_report, KVPlacementReport):
            raise ConfigError("kv_report must be a canonical KVPlacementReport when PD is enabled.")
        calculate_capacity = bool(
            kv_report.capacity is not None
            and kv_report.capacity.max_uniform_batch is not None
        )
        expected_kv_report = calculate_kv_report(
            validated,
            expected_source_layout,
            calculate_capacity=calculate_capacity,
        )
        if kv_report != expected_kv_report:
            raise ConfigError("kv_report must match the canonical report for validated.")
    selected_destination_parallel = (
        validated.parallel if destination_parallel is None else destination_parallel
    )
    if not isinstance(selected_destination_parallel, ParallelConfig):
        raise ConfigError("destination_parallel must use the matching source rank lattice in PD v1.")
    try:
        destination_coords = iter_rank_coords(selected_destination_parallel)
        destination_layers = pipeline_layer_allocation(
            validated.model.num_layers,
            selected_destination_parallel,
        )
    except ConfigError as error:
        raise ConfigError(
            "destination_parallel must use the matching source rank lattice in PD v1."
        ) from error
    if (
        destination_coords != validated.rank_coords
        or destination_layers != validated.pipeline_layers
    ):
        raise ConfigError("destination_parallel must use the matching source rank lattice in PD v1.")
    expected_destination_layout = build_kv_layout(
        validated.model, selected_destination_parallel
    )
    selected_destination_layout = (
        expected_destination_layout if destination_layout is None else destination_layout
    )
    if (
        not isinstance(selected_destination_layout, KVLayout)
        or selected_destination_layout != expected_destination_layout
        or selected_destination_layout != kv_report.layout
    ):
        raise ConfigError("destination_layout must use the matching source KV layout in PD v1.")

    gpus_per_node = validated.topology.gpus_per_node
    events = []
    for rank in kv_report.ranks:
        node_slot, local_gpu = divmod(rank.linear_rank, gpus_per_node)
        effective_prompt_bytes = rank.bytes.prompt_bytes
        allocated_prompt_bytes = (
            allocate_pages(rank.local_prompt_lengths, rank.block_size).allocated_tokens
            * rank.local_layer_count
            * rank.local_bytes_per_token_per_layer
        )
        payload_bytes = (
            effective_prompt_bytes
            if pd.payload_mode == "effective"
            else allocated_prompt_bytes
        )
        events.append(
            PDTransferEvent(
                id=f"pd.rank_{rank.linear_rank}.{pd.payload_mode}",
                linear_rank=rank.linear_rank,
                coord=rank.coord,
                source_node=pd.source_nodes[node_slot],
                source_local_gpu=local_gpu,
                destination_node=pd.destination_nodes[node_slot],
                destination_local_gpu=local_gpu,
                payload_mode=pd.payload_mode,
                effective_prompt_bytes=effective_prompt_bytes,
                allocated_prompt_bytes=allocated_prompt_bytes,
                payload_bytes=payload_bytes,
                traffic=p2p(payload_bytes, 1),
            )
        )
    return PDTransferReport(
        events=tuple(events),
        assumptions=assumptions,
        boundaries=boundaries,
        parallel=validated.parallel,
        gpus_per_node=gpus_per_node,
        source_nodes=pd.source_nodes,
        destination_nodes=pd.destination_nodes,
        pd_config=pd,
        source_evidence=source_evidence,
    )


def build_parallel_events(
    validated: ValidatedConfiguration,
    kv_report: KVPlacementReport | None = None,
) -> ParallelEventBundle:
    """Compose TP, PP, EP, CP, and PD reports from one validated configuration."""

    validated = _canonical_validated(validated)
    return ParallelEventBundle(
        tp=build_tp_events(validated),
        pp=build_pp_events(validated),
        ep=build_ep_events(validated),
        cp=build_cp_events(validated),
        pd=build_pd_events(validated, kv_report),
        parallel=validated.parallel,
        topology=validated.topology,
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
) -> UniformTPDecodeSummary:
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
    if tp == 1 or steps == 0:
        return UniformTPDecodeSummary(
            layers=layers,
            batch=batch,
            steps=steps,
            hidden_size=hidden_size,
            element_bytes=element_bytes,
            tp=tp,
            profile=profile,
            events=(),
        )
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
    primitives = (
        ("allreduce",)
        if profile == "allreduce"
        else ("allgather", "reducescatter")
    )
    events = []
    for boundary in _TP_BOUNDARIES:
        for primitive in primitives:
            builder = _PRIMITIVE_BUILDERS[primitive]
            invocations = tuple(
                _event_invocation(
                    invocation,
                    phase="decode",
                    active_tokens=batch,
                    hidden_size=hidden_size,
                    element_bytes=element_bytes,
                    repeat_count=layers,
                    traffic_builder=lambda elements, bytes_, builder=builder: builder(
                        elements, bytes_, tp, False
                    ),
                )
                for invocation in workload_invocations
            )
            events.append(
                ParallelCommunicationEvent(
                    id=f"tp.decode.stage_0.{boundary}.{primitive}",
                    name=f"TP decode stage 0 {boundary} {primitive}",
                    dimension="tp",
                    phase="decode",
                    boundary=boundary,
                    primitive=primitive,
                    group_size=tp,
                    group_multiplicity=1,
                    invocations=invocations,
                    pipeline_stage=0,
                )
            )
    return UniformTPDecodeSummary(
        layers=layers,
        batch=batch,
        steps=steps,
        hidden_size=hidden_size,
        element_bytes=element_bytes,
        tp=tp,
        profile=profile,
        events=tuple(events),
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
    parallel: ParallelConfig,
    source_evidence: EventSourceEvidence,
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
        pipeline_layers=stage_layers,
        parallel=parallel,
        source_evidence=source_evidence,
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


def _stage_moe_layer_counts(
    stage_layers: Sequence[int],
    *,
    dense_layers: int,
) -> tuple[int, ...]:
    """Intersect contiguous PP layer ranges with the model's MoE layer suffix."""

    counts = []
    stage_start = 0
    for layer_count in stage_layers:
        stage_end = stage_start + layer_count
        counts.append(max(stage_end - max(stage_start, dense_layers), 0))
        stage_start = stage_end
    return tuple(counts)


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


def _source_evidence(validated: ValidatedConfiguration) -> EventSourceEvidence:
    return EventSourceEvidence(
        model=validated.model,
        workload=validated.workload,
        series=validated.series,
        parallel=validated.parallel,
        topology=validated.topology,
        pipeline_layers=validated.pipeline_layers,
    )


__all__ = [
    "EventSourceEvidence",
    "PDTransferEvent",
    "PDTransferReport",
    "ParallelCommunicationEvent",
    "ParallelEventBundle",
    "ParallelEventInvocation",
    "ParallelEventReport",
    "UniformTPDecodeSummary",
    "build_cp_events",
    "build_ep_events",
    "build_parallel_events",
    "build_pd_events",
    "build_pp_events",
    "build_tp_events",
    "tp_events_for_uniform_decode",
]
