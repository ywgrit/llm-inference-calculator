"""One public, evidence-preserving end-to-end analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Mapping, Sequence

from kvcalc.domain.model import (
    ConfigError,
    ModelConfig,
    ParallelConfig,
    TopologyConfig,
    WorkloadConfig,
)
from kvcalc.domain.results import (
    CalculationReport,
    CalculationStep,
    FrozenMapping,
    Metric,
    ResultClass,
)
from kvcalc.explain.catalog import lookup

from .estimator import TimeEstimateReport, estimate_topology_report
from .kv_cache import KVLayout, build_kv_layout
from .paging import KVPlacementReport, calculate_kv_report
from .parallelism import ParallelEventBundle, build_parallel_events
from .topology import ParallelTopologyReport, map_parallel_bundle_topology
from .validate import ValidatedConfiguration, validate_configuration


def _text_tuple(values: Sequence[str], field_name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ConfigError(f"{field_name} must be a sequence of non-empty text.")
    result = tuple(values)
    if not allow_empty and not result:
        raise ConfigError(f"{field_name} must not be empty.")
    if not all(isinstance(value, str) and value.strip() for value in result):
        raise ConfigError(f"{field_name} must contain non-empty text.")
    return result


def _unique_text(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value and value.strip()))


@dataclass(frozen=True, slots=True)
class ExecutiveSummary:
    """Classification-separated headline values; no estimate is presented as exact."""

    exact_bytes: tuple[str, ...] | Sequence[str]
    lower_bounds: tuple[str, ...] | Sequence[str]
    estimates: tuple[str, ...] | Sequence[str]
    inactive_dimensions: tuple[str, ...] | Sequence[str]
    input_overrides: tuple[str, ...] | Sequence[str]
    assumptions: tuple[str, ...] | Sequence[str]
    unsupported: tuple[str, ...] | Sequence[str]

    def __post_init__(self) -> None:
        for field_name in (
            "exact_bytes",
            "lower_bounds",
            "estimates",
            "input_overrides",
            "assumptions",
            "unsupported",
        ):
            object.__setattr__(
                self,
                field_name,
                _text_tuple(getattr(self, field_name), f"executive_summary.{field_name}"),
            )
        object.__setattr__(
            self,
            "inactive_dimensions",
            _text_tuple(
                self.inactive_dimensions,
                "executive_summary.inactive_dimensions",
                allow_empty=True,
            ),
        )


@dataclass(frozen=True, slots=True)
class AnalysisReport:
    """Immutable report whose components must reconcile to one validated input."""

    validated: ValidatedConfiguration
    layout: KVLayout
    kv_report: KVPlacementReport
    parallel_events: ParallelEventBundle
    topology_report: ParallelTopologyReport
    time_report: TimeEstimateReport
    steps: tuple[CalculationStep, ...] | Sequence[CalculationStep]
    metrics: tuple[Metric, ...] | Sequence[Metric]
    executive_summary: ExecutiveSummary
    input_overrides: tuple[str, ...] | Sequence[str]
    assumptions: tuple[str, ...] | Sequence[str]
    unsupported: tuple[str, ...] | Sequence[str]

    def __post_init__(self) -> None:
        if not isinstance(self.validated, ValidatedConfiguration):
            raise ConfigError("validated must be a ValidatedConfiguration.")
        if not isinstance(self.layout, KVLayout):
            raise ConfigError("layout must be a KVLayout.")
        if self.layout != build_kv_layout(self.validated.model, self.validated.parallel):
            raise ConfigError("layout must match the validated model and parallel config.")
        if not isinstance(self.kv_report, KVPlacementReport):
            raise ConfigError("kv_report must be a KVPlacementReport.")
        if self.kv_report.layout != self.layout or self.kv_report.parallel != self.validated.parallel:
            raise ConfigError("KV report must match the validated layout and parallel config.")
        expected_requests = tuple(
            (prompt, populated - prompt, populated, reservation)
            for prompt, populated, reservation in zip(
                self.validated.series.prompt_lengths,
                self.validated.series.populated_lengths,
                self.validated.series.reservation_lengths,
                strict=True,
            )
        )
        actual_requests = tuple(
            (
                row.prompt_tokens,
                row.generated_populated_tokens,
                row.total_populated_tokens,
                row.reservation_tokens,
            )
            for row in self.kv_report.requests
        )
        if actual_requests != expected_requests or self.kv_report.block_size != self.validated.workload.block_size:
            raise ConfigError("KV report must match the validated workload request lengths and paging.")
        if not isinstance(self.parallel_events, ParallelEventBundle):
            raise ConfigError("parallel_events must be a ParallelEventBundle.")
        evidence = self.parallel_events.tp.source_evidence
        if (
            evidence.model != self.validated.model
            or evidence.workload != self.validated.workload
            or evidence.series != self.validated.series
            or evidence.parallel != self.validated.parallel
            or evidence.topology != self.validated.topology
            or evidence.pipeline_layers != self.validated.pipeline_layers
        ):
            raise ConfigError("parallel events must match the validated configuration evidence.")
        if not isinstance(self.topology_report, ParallelTopologyReport) or (
            self.topology_report.source_bundle != self.parallel_events
        ):
            raise ConfigError("topology report must match the parallel event bundle.")
        if not isinstance(self.time_report, TimeEstimateReport) or (
            self.time_report.topology_report != self.topology_report
        ):
            raise ConfigError("time report must match the topology report.")

        if isinstance(self.steps, (str, bytes)) or not isinstance(self.steps, Sequence):
            raise ConfigError("steps must be a sequence.")
        steps = tuple(self.steps)
        if not steps:
            raise ConfigError("steps must not be empty.")
        if not all(isinstance(step, CalculationStep) and step.user_visible for step in steps):
            raise ConfigError("steps must contain user-visible CalculationStep values.")
        if len({step.id for step in steps}) != len(steps):
            raise ConfigError("step ids must be unique.")
        object.__setattr__(self, "steps", steps)

        if isinstance(self.metrics, (str, bytes)) or not isinstance(self.metrics, Sequence):
            raise ConfigError("metrics must be a sequence.")
        metrics = tuple(self.metrics)
        if metrics != tuple(step.metric for step in steps):
            raise ConfigError("metrics must contain every step metric in display order.")
        if len({metric.id for metric in metrics}) != len(metrics):
            raise ConfigError("metric ids must be unique.")
        object.__setattr__(self, "metrics", metrics)
        if not isinstance(self.executive_summary, ExecutiveSummary):
            raise ConfigError("executive_summary must be an ExecutiveSummary.")
        for field_name in ("input_overrides", "assumptions", "unsupported"):
            normalized = _text_tuple(getattr(self, field_name), field_name)
            if normalized != getattr(self.executive_summary, field_name):
                raise ConfigError(f"{field_name} must match the executive summary.")
            object.__setattr__(self, field_name, normalized)

    @property
    def model(self) -> ModelConfig:
        return self.validated.model

    @property
    def workload(self) -> WorkloadConfig:
        return self.validated.workload

    @property
    def parallel(self) -> ParallelConfig:
        return self.validated.parallel

    @property
    def topology(self) -> TopologyConfig:
        return self.validated.topology

    @property
    def validated_inputs(self) -> ValidatedConfiguration:
        return self.validated

    @property
    def event_bundle(self) -> ParallelEventBundle:
        return self.parallel_events

    @property
    def calculation_report(self) -> CalculationReport:
        return CalculationReport(steps=self.steps, metrics=self.metrics)


def _step(
    *,
    stable_id: str,
    title: str,
    value: int | Decimal,
    unit: str,
    result_class: ResultClass,
    formula: str,
    substitution: str,
    intermediates: Mapping[str, object],
    explanation_id: str,
    provenance: Sequence[str],
    assumptions: Sequence[str],
    boundaries: Sequence[str],
    detail: str,
) -> CalculationStep:
    if not formula.isascii():
        raise ConfigError(f"step {stable_id} formula must use ASCII symbols.")
    entry = lookup(explanation_id)
    metric = Metric(
        id=stable_id,
        name=title,
        value=value,
        unit=unit,
        result_class=result_class,
    )
    return CalculationStep(
        id=stable_id,
        title=title,
        metric=metric,
        formula=formula,
        substitution=substitution,
        intermediates=intermediates,
        engineering_meaning=(
            f"{entry.chinese_explanation}{detail} ({entry.english_term})"
        ),
        follow_up_ids=(entry.id,),
        boundaries=_unique_text((*boundaries, *entry.boundaries)),
        provenance=_unique_text((*provenance, *entry.provenance)),
        assumptions=_unique_text(assumptions),
    )


def _kv_steps(validated: ValidatedConfiguration, layout: KVLayout, report: KVPlacementReport) -> list[CalculationStep]:
    explanation_id = "kv.mla.formula" if layout.cache_family.startswith("mla") else "kv.standard.formula"
    provenance = layout.provenance
    steps = [
        _step(
            stable_id="kv.logical_bytes_per_token",
            title="KV logical bytes per token",
            value=layout.logical_bytes_per_token,
            unit="bytes",
            result_class=ResultClass.EXACT,
            formula=layout.formula,
            substitution=layout.substitution,
            intermediates=dict(layout.intermediates),
            explanation_id=explanation_id,
            provenance=provenance,
            assumptions=layout.assumptions,
            boundaries=layout.boundaries,
            detail="这是未计分页与物理复制的单 token 逻辑基准。",
        )
    ]
    request_fields = (
        ("prompt_logical", "prompt logical KV", "prompt_tokens", "prompt_logical_bytes"),
        ("generated_logical", "generated logical KV", "generated_populated_tokens", "generated_populated_logical_bytes"),
        ("total_logical", "total populated logical KV", "total_populated_tokens", "total_populated_logical_bytes"),
        ("reservation_logical", "reservation logical KV", "reservation_tokens", "reservation_logical_bytes"),
    )
    for row in report.requests:
        for suffix, title, token_field, byte_field in request_fields:
            tokens = getattr(row, token_field)
            value = getattr(row, byte_field)
            steps.append(
                _step(
                    stable_id=f"kv.request.{row.request_index}.{suffix}_bytes",
                    title=f"Request {row.request_index} {title}",
                    value=value,
                    unit="bytes",
                    result_class=ResultClass.EXACT,
                    formula="tokens * logical_bytes_per_token",
                    substitution=f"{tokens} * {row.logical_layout_bytes_per_token} = {value} bytes",
                    intermediates={"tokens": tokens, "logical_bytes_per_token": row.logical_layout_bytes_per_token},
                    explanation_id="kv.paging.placement",
                    provenance=("KVPlacementReport.requests", *provenance),
                    assumptions=report.assumptions,
                    boundaries=report.boundaries,
                    detail="该行保留 request 级 prompt/generated 拆分。",
                )
            )
        physical_fields = (
            ("prompt_physical", "prompt physical KV", row.prompt_tokens, row.bytes.prompt_bytes),
            ("generated_physical", "generated physical KV", row.generated_populated_tokens, row.bytes.generated_populated_bytes),
            ("total_physical", "total populated physical KV", row.total_populated_tokens, row.bytes.total_populated_bytes),
            ("reservation_physical", "reservation physical KV", row.reservation_tokens, row.bytes.reservation_bytes),
            ("allocated_physical", "allocated physical KV", row.allocated_tokens, row.bytes.allocated_bytes),
        )
        for suffix, title, tokens, value in physical_fields:
            steps.append(
                _step(
                    stable_id=f"kv.request.{row.request_index}.{suffix}_bytes",
                    title=f"Request {row.request_index} {title}",
                    value=value,
                    unit="bytes",
                    result_class=ResultClass.EXACT,
                    formula="tokens * one_replica_physical_stored_bytes_per_token",
                    substitution=f"{tokens} * {row.one_replica_physical_stored_bytes_per_token} = {value} bytes",
                    intermediates={"tokens": tokens, "physical_bytes_per_token": row.one_replica_physical_stored_bytes_per_token},
                    explanation_id="kv.paging.placement",
                    provenance=("KVPlacementReport.requests", *provenance),
                    assumptions=report.assumptions,
                    boundaries=report.boundaries,
                    detail="该值包含共享布局所确定的物理分片或复制。",
                )
            )
    worst = report.worst_rank
    steps.append(
        _step(
            stable_id="kv.worst_gpu.allocated_bytes",
            title="Worst GPU allocated KV",
            value=worst.bytes.allocated_bytes,
            unit="bytes",
            result_class=ResultClass.EXACT,
            formula="max(rank_allocated_bytes)",
            substitution=f"rank={worst.linear_rank}, max={worst.bytes.allocated_bytes} bytes",
            intermediates={"worst_rank": worst.linear_rank, "allocated_tokens": worst.allocated_tokens, "local_layers": worst.local_layer_count},
            explanation_id="kv.capacity.budget",
            provenance=("KVPlacementReport.worst_rank", *provenance),
            assumptions=report.assumptions,
            boundaries=report.boundaries,
            detail="容量判断必须以这个最坏 rank 为准。",
        )
    )
    if report.capacity is not None:
        capacity = report.capacity
        steps.append(
            _step(
                stable_id="kv.worst_gpu.budget_bytes",
                title="Worst GPU KV budget",
                value=capacity.budget_bytes,
                unit="bytes",
                result_class=ResultClass.EXACT,
                formula="fits = worst_rank_allocated_bytes <= budget_bytes",
                substitution=f"{capacity.worst_rank_allocated_bytes} <= {capacity.budget_bytes} is {capacity.fits}",
                intermediates={"allocated_bytes": capacity.worst_rank_allocated_bytes, "budget_bytes": capacity.budget_bytes, "headroom_bytes": capacity.headroom_bytes, "overage_bytes": capacity.overage_bytes},
                explanation_id="kv.capacity.budget",
                provenance=("KVPlacementReport.capacity", *provenance),
                assumptions=report.assumptions,
                boundaries=report.boundaries,
                detail="结果同时保留 headroom 与 overage 证据。",
            )
        )
    first_replica = report.one_replica_totals[0]
    steps.extend(
        (
            _step(
                stable_id="kv.one_replica.allocated_bytes",
                title="One replica allocated KV",
                value=first_replica.bytes.allocated_bytes,
                unit="bytes",
                result_class=ResultClass.EXACT,
                formula="sum(rank_allocated_bytes for one replica)",
                substitution=f"replica={first_replica.replica}, total={first_replica.bytes.allocated_bytes} bytes",
                intermediates={"replica": first_replica.replica, "rank_count": len(report.ranks) // validated.parallel.replicas},
                explanation_id="kv.paging.placement",
                provenance=("KVPlacementReport.one_replica_totals", *provenance),
                assumptions=report.assumptions,
                boundaries=report.boundaries,
                detail="它用于区分单副本需求与多副本集群总量。",
            ),
            _step(
                stable_id="kv.cluster.allocated_bytes",
                title="Cluster allocated KV",
                value=report.cluster_bytes.allocated_bytes,
                unit="bytes",
                result_class=ResultClass.EXACT,
                formula="sum(one_replica_allocated_bytes)",
                substitution=f"replicas={validated.parallel.replicas}, total={report.cluster_bytes.allocated_bytes} bytes",
                intermediates={"replicas": validated.parallel.replicas, "one_replica_bytes": first_replica.bytes.allocated_bytes},
                explanation_id="kv.paging.placement",
                provenance=("KVPlacementReport.cluster_bytes", *provenance),
                assumptions=report.assumptions,
                boundaries=report.boundaries,
                detail="这是所有部署副本的物理 KV 总和。",
            ),
        )
    )
    return steps


def _communication_steps(bundle: ParallelEventBundle) -> list[CalculationStep]:
    steps: list[CalculationStep] = []
    explanation_ids = {
        "tp": "tp.ring.volume",
        "pp": "pp.p2p.volume",
        "ep": "ep.alltoall.volume",
        "cp": "cp.allgather.volume",
        "pd": "pd.transfer.volume",
    }
    for dimension in ("tp", "pp", "ep", "cp", "pd"):
        report = getattr(bundle, dimension)
        if not report.events:
            continue
        total = report.cluster_aggregate_injected_bytes
        report_assumptions = report.assumptions
        report_boundaries = report.boundaries
        steps.append(
            _step(
                stable_id=f"communication.{dimension}.cluster_injected_bytes",
                title=f"{dimension.upper()} cluster injected bytes",
                value=total,
                unit="bytes",
                result_class=report.result_class,
                formula="sum(event_cluster_aggregate_injected_bytes)",
                substitution=f"events={len(report.events)}, total={total} bytes",
                intermediates={"events": len(report.events), "cluster_launches": sum(getattr(event, "launch_count", 1) for event in report.events)},
                explanation_id=explanation_ids[dimension],
                provenance=(f"ParallelEventBundle.{dimension}",),
                assumptions=report_assumptions,
                boundaries=report_boundaries,
                detail="该总量保留算法流量的 ResultClass。",
            )
        )
        worst_value = (
            report.total_payload_bytes
            if dimension == "pd"
            else max(report.send_bytes_per_rank, report.recv_bytes_per_rank)
        )
        steps.append(
            _step(
                stable_id=f"communication.{dimension}.worst_or_payload_bytes",
                title=f"{dimension.upper()} worst per-rank or payload bytes",
                value=worst_value,
                unit="bytes",
                result_class=report.result_class,
                formula="max(report_send_per_rank, report_recv_per_rank)",
                substitution=f"selected={worst_value} bytes",
                intermediates={"event_count": len(report.events), "selected_bytes": worst_value},
                explanation_id=explanation_ids[dimension],
                provenance=(f"ParallelEventBundle.{dimension}",),
                assumptions=report_assumptions,
                boundaries=report_boundaries,
                detail="该关键量用于识别通信最重的 rank 侧或 PD payload。",
            )
        )
        for index, event in enumerate(report.events):
            event_value = (
                event.cluster_aggregate_injected_bytes
                if dimension != "pd"
                else event.payload_bytes
            )
            steps.append(
                _step(
                    stable_id=f"communication.{dimension}.event.{index}.injected_bytes",
                    title=f"{dimension.upper()} event {index} injected bytes",
                    value=event_value,
                    unit="bytes",
                    result_class=event.result_class,
                    formula="event payload traffic from canonical invocations",
                    substitution=f"event_id={event.id}, result={event_value} bytes",
                    intermediates={"event_index": index, "payload_bytes": event_value},
                    explanation_id=explanation_ids[dimension],
                    provenance=(f"event:{event.id}", "shared parallel event generator"),
                    assumptions=event.assumptions,
                    boundaries=event.boundaries,
                    detail="事件行没有从总量反推，直接引用共享事件证据。",
                )
            )
    return steps


def _topology_and_time_steps(
    topology_report: ParallelTopologyReport,
    time_report: TimeEstimateReport,
) -> list[CalculationStep]:
    steps: list[CalculationStep] = []
    for breakdown, estimate in zip(topology_report.events, time_report.estimates, strict=True):
        dimension = breakdown.dimension
        event_key = breakdown.event_index
        for scope, value in (
            ("intra", breakdown.aggregate_intra_node_sent_bytes),
            ("inter", breakdown.aggregate_inter_node_sent_bytes),
        ):
            steps.append(
                _step(
                    stable_id=f"topology.{dimension}.event.{event_key}.{scope}_bytes",
                    title=f"{dimension.upper()} event {event_key} {scope}-node bytes",
                    value=value,
                    unit="bytes",
                    result_class=breakdown.result_class,
                    formula="sum(enumerated_directed_send_bytes_by_link_scope)",
                    substitution=f"event_id={breakdown.event_id}, scope={scope}, result={value} bytes",
                    intermediates={"groups": breakdown.group_count, "source_result_class": breakdown.source_result_class.value, "bytes": value},
                    explanation_id="topology.two_level.bytes",
                    provenance=(f"TopologyBreakdown:{breakdown.event_id}",),
                    assumptions=breakdown.assumptions,
                    boundaries=breakdown.boundaries,
                    detail=f"拓扑拆分为 exact；上游算法分类仍是 {breakdown.source_result_class.value}。",
                )
            )
        common = dict(
            dimension=dimension,
            event_key=event_key,
            breakdown=breakdown,
            estimate=estimate,
        )
        steps.append(_time_step(kind="lower_bound", **common))
        steps.append(_time_step(kind="estimate", **common))

    total_intra = topology_report.aggregate_intra_node_sent_bytes
    total_inter = topology_report.aggregate_inter_node_sent_bytes
    for scope, value in (("intra", total_intra), ("inter", total_inter)):
        steps.append(
            _step(
                stable_id=f"topology.aggregate.{scope}_bytes",
                title=f"Topology aggregate {scope}-node bytes",
                value=value,
                unit="bytes",
                result_class=ResultClass.EXACT,
                formula="sum(event_topology_bytes)",
                substitution=f"events={len(topology_report.events)}, result={value} bytes",
                intermediates={"events": len(topology_report.events), "bytes": value},
                explanation_id="topology.two_level.bytes",
                provenance=("ParallelTopologyReport",),
                assumptions=("All canonical event topology breakdowns are included once.",),
                boundaries=("Upstream EP byte estimates retain their source classification on each breakdown.",),
                detail="这是拓扑分类总和；事件行仍显示上游分类。",
            )
        )
    steps.extend(
        (
            _step(
                stable_id="time.total.lower_bound_seconds",
                title="Total communication lower bound",
                value=time_report.total_lower_bound_seconds,
                unit="seconds",
                result_class=ResultClass.LOWER_BOUND,
                formula="sum(event_lower_bound_seconds)",
                substitution=f"events={len(time_report.estimates)}, total={time_report.total_lower_bound_seconds} seconds",
                intermediates={"events": len(time_report.estimates), "seconds": time_report.total_lower_bound_seconds},
                explanation_id="lower_bound.nominal",
                provenance=("TimeEstimateReport.total_lower_bound_seconds",),
                assumptions=time_report.assumptions,
                boundaries=time_report.boundaries,
                detail="总下界按事件顺序相加。",
            ),
            _step(
                stable_id="time.total.estimate_seconds",
                title="Total communication estimate",
                value=time_report.total_estimate_seconds,
                unit="seconds",
                result_class=ResultClass.ESTIMATE,
                formula="sum(event_estimate_seconds)",
                substitution=f"events={len(time_report.estimates)}, total={time_report.total_estimate_seconds} seconds",
                intermediates={"events": len(time_report.estimates), "seconds": time_report.total_estimate_seconds},
                explanation_id="estimate.not_benchmark",
                provenance=("TimeEstimateReport.total_estimate_seconds",),
                assumptions=time_report.assumptions,
                boundaries=time_report.boundaries,
                detail="该值仅用于解析容量与通信推演。",
            ),
        )
    )
    return steps


def _time_step(*, kind: str, dimension: str, event_key: int, breakdown: object, estimate: object) -> CalculationStep:
    if kind == "lower_bound":
        value = estimate.lower_bound_seconds
        result_class = ResultClass.LOWER_BOUND
        explanation_id = "lower_bound.nominal"
        formula = "critical_intra / intra_nominal_Bps + critical_inter / inter_nominal_Bps"
        title = "lower bound"
    else:
        value = estimate.estimate_seconds
        result_class = ResultClass.ESTIMATE
        explanation_id = "estimate.not_benchmark"
        formula = "critical_intra / (intra_Bps * efficiency) + critical_inter / (inter_Bps * efficiency) + startup_steps * startup_seconds"
        title = "estimate"
    return _step(
        stable_id=f"time.{dimension}.event.{event_key}.{kind}_seconds",
        title=f"{dimension.upper()} event {event_key} time {title}",
        value=value,
        unit="seconds",
        result_class=result_class,
        formula=formula,
        substitution=f"event_id={breakdown.event_id}, result={value} seconds",
        intermediates={"critical_intra_bytes": breakdown.critical_path_intra_node_bytes, "critical_inter_bytes": breakdown.critical_path_inter_node_bytes, "startup_steps": breakdown.startup_step_count},
        explanation_id=explanation_id,
        provenance=(f"TimeEstimate:{breakdown.event_id}",),
        assumptions=estimate.assumptions,
        boundaries=estimate.boundaries,
        detail="事件时间直接来自共享 Decimal 估算器。",
    )


def _input_overrides(validated: ValidatedConfiguration) -> tuple[str, ...]:
    values: list[str] = []
    model = validated.model
    workload = validated.workload
    parallel = validated.parallel
    topology = validated.topology
    if model.preset_revision is not None:
        values.append(f"Model preset revision retained: {model.preset_revision}.")
    else:
        values.append("No preset revision was supplied; model fields are explicit user inputs.")
    if workload.prompt_lengths is not None or workload.generation_lengths is not None:
        values.append("Per-request length vectors override uniform prompt/generate lengths.")
    if workload.active_batch_trace is not None:
        values.append("An explicit active_batch_trace controls decode activity.")
    if parallel.pp_layer_allocation is not None:
        values.append("An explicit PP layer allocation overrides balanced placement.")
    if parallel.kv_head_policy != "strict":
        values.append(f"KV head policy override: {parallel.kv_head_policy}.")
    if parallel.collective_padding:
        values.append("Collective padding is explicitly enabled.")
    if parallel.ep_payload_sharded_by_tp:
        values.append("EP payload width is explicitly TP-sharded.")
    if topology.efficiency != Decimal("1"):
        values.append(f"Topology efficiency override: {topology.efficiency}.")
    if topology.startup_latency_seconds != Decimal("0"):
        values.append(f"Topology startup latency override: {topology.startup_latency_seconds} seconds.")
    if topology.pd is not None and topology.pd.enabled:
        values.append(f"PD payload mode and endpoint lists are explicit: {topology.pd.payload_mode}.")
    return tuple(values)


def analyze(
    model: ModelConfig,
    workload: WorkloadConfig,
    parallel: ParallelConfig,
    topology: TopologyConfig,
) -> AnalysisReport:
    """Run the shared validation, KV, communication, topology, and timing pipeline."""

    validated = validate_configuration(model, workload, parallel, topology)
    layout = build_kv_layout(validated.model, validated.parallel)
    kv_report = calculate_kv_report(validated, layout)
    parallel_events = build_parallel_events(validated, kv_report)
    topology_report = map_parallel_bundle_topology(parallel_events)
    time_report = estimate_topology_report(topology_report)

    steps = tuple(
        (
            *_kv_steps(validated, layout, kv_report),
            *_communication_steps(parallel_events),
            *_topology_and_time_steps(topology_report, time_report),
        )
    )
    metrics = tuple(step.metric for step in steps)
    assumptions = _unique_text(
        (
            *layout.assumptions,
            *kv_report.assumptions,
            *(assumption for report in (parallel_events.tp, parallel_events.pp, parallel_events.ep, parallel_events.cp, parallel_events.pd) for assumption in report.assumptions),
            *time_report.assumptions,
        )
    )
    unsupported = _unique_text(
        (
            *layout.boundaries,
            *kv_report.boundaries,
            *(boundary for report in (parallel_events.tp, parallel_events.pp, parallel_events.ep, parallel_events.cp, parallel_events.pd) for boundary in report.boundaries),
            *time_report.boundaries,
            "Unsupported combinations are rejected by validate_configuration rather than approximated silently.",
        )
    )
    input_overrides = _input_overrides(validated)
    inactive_dimensions = tuple(
        dimension.upper()
        for dimension in ("tp", "pp", "ep", "cp", "pd")
        if not getattr(parallel_events, dimension).events
    )
    executive_summary = ExecutiveSummary(
        exact_bytes=(
            f"EXACT KV logical bytes/token: {layout.logical_bytes_per_token} bytes.",
            f"EXACT worst GPU allocated KV: {kv_report.worst_rank.bytes.allocated_bytes} bytes.",
            f"EXACT cluster allocated KV: {kv_report.cluster_bytes.allocated_bytes} bytes.",
            f"EXACT topology intra/inter split: {topology_report.aggregate_intra_node_sent_bytes}/{topology_report.aggregate_inter_node_sent_bytes} bytes; event source classes remain visible.",
        ),
        lower_bounds=(
            f"LOWER_BOUND sequential communication time: {time_report.total_lower_bound_seconds} seconds.",
        ),
        estimates=(
            f"ESTIMATE sequential communication time: {time_report.total_estimate_seconds} seconds; analytic, not benchmarked.",
            f"ESTIMATE-class EP traffic is present: {bool(parallel_events.ep.events)}.",
        ),
        inactive_dimensions=inactive_dimensions,
        input_overrides=input_overrides,
        assumptions=assumptions,
        unsupported=unsupported,
    )
    return AnalysisReport(
        validated=validated,
        layout=layout,
        kv_report=kv_report,
        parallel_events=parallel_events,
        topology_report=topology_report,
        time_report=time_report,
        steps=steps,
        metrics=metrics,
        executive_summary=executive_summary,
        input_overrides=input_overrides,
        assumptions=assumptions,
        unsupported=unsupported,
    )


__all__ = ["AnalysisReport", "ExecutiveSummary", "analyze"]
