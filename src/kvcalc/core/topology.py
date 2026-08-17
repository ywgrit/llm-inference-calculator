"""Exact two-level placement and link classification for communication events.

The topology layer consumes complete, self-validating event reports.  Aggregate
and critical-path fields are derived from enumerated groups and directed send
rows; callers cannot provide those totals independently.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Literal, Sequence

from kvcalc.domain.model import ConfigError, TopologyConfig
from kvcalc.domain.results import ResultClass

from .parallelism import (
    PDTransferEvent,
    PDTransferReport,
    ParallelCommunicationEvent,
    ParallelEventBundle,
    ParallelEventReport,
)
from .placement import RankCoord, iter_rank_coords, linear_rank


LinkScope = Literal["intra_node", "inter_node"]
SourceReport = ParallelEventReport | PDTransferReport

_BUILD_KEY = object()


def _require_nonnegative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{field_name} must be a non-negative integer.")
    return value


def rank_to_node(rank: int, topology: TopologyConfig) -> int:
    """Map a physical linear rank to a node under contiguous placement."""

    if not isinstance(topology, TopologyConfig):
        raise ConfigError("topology must be a TopologyConfig.")
    _require_nonnegative_int(rank, "rank")
    if rank >= topology.available_gpus:
        raise ConfigError(f"rank must be in [0, {topology.available_gpus}).")
    return rank // topology.gpus_per_node


# A descriptive alias useful at call sites that discuss placement rather than links.
contiguous_rank_to_node = rank_to_node


@dataclass(frozen=True, slots=True)
class LinkTransferEvidence:
    """One directed payload row after endpoint placement."""

    source_rank: int
    destination_rank: int
    source_node: int
    destination_node: int
    sent_bytes: int
    scope: LinkScope = field(init=False)

    def __post_init__(self) -> None:
        for field_name in (
            "source_rank",
            "destination_rank",
            "source_node",
            "destination_node",
            "sent_bytes",
        ):
            _require_nonnegative_int(getattr(self, field_name), field_name)
        object.__setattr__(
            self,
            "scope",
            "intra_node" if self.source_node == self.destination_node else "inter_node",
        )


@dataclass(frozen=True, slots=True)
class GroupTopologyEvidence:
    """Enumerated directed sends and critical path for one actual rank group."""

    id: str
    ranks: tuple[int, ...] | Sequence[int]
    transfers: tuple[LinkTransferEvidence, ...] | Sequence[LinkTransferEvidence]
    algorithm: str
    topology: TopologyConfig
    startup_step_count: int
    collective_launch_count: int
    aggregate_intra_node_sent_bytes: int = field(init=False)
    aggregate_inter_node_sent_bytes: int = field(init=False)
    critical_path_intra_node_bytes: int = field(init=False)
    critical_path_inter_node_bytes: int = field(init=False)
    intra_node_link_count: int = field(init=False)
    inter_node_link_count: int = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ConfigError("group evidence id must be non-empty text.")
        if not isinstance(self.topology, TopologyConfig):
            raise ConfigError("group evidence topology must be a TopologyConfig.")
        if self.algorithm not in ("ring", "pairwise", "direct"):
            raise ConfigError("group evidence algorithm is unsupported.")
        for field_name in ("startup_step_count", "collective_launch_count"):
            _require_nonnegative_int(getattr(self, field_name), field_name)
        if isinstance(self.ranks, (str, bytes)) or not isinstance(self.ranks, Sequence):
            raise ConfigError("group evidence ranks must be a sequence.")
        ranks = tuple(self.ranks)
        if not ranks:
            raise ConfigError("group evidence ranks must not be empty.")
        if len(set(ranks)) != len(ranks):
            raise ConfigError("group evidence ranks must be unique.")
        for rank in ranks:
            _require_nonnegative_int(rank, "group rank")
        if isinstance(self.transfers, (str, bytes)) or not isinstance(
            self.transfers, Sequence
        ):
            raise ConfigError("group evidence transfers must be a sequence.")
        transfers = tuple(self.transfers)
        if not all(isinstance(row, LinkTransferEvidence) for row in transfers):
            raise ConfigError("group evidence transfers must contain link evidence rows.")
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(self, "transfers", transfers)

        intra = sum(row.sent_bytes for row in transfers if row.scope == "intra_node")
        inter = sum(row.sent_bytes for row in transfers if row.scope == "inter_node")
        object.__setattr__(self, "aggregate_intra_node_sent_bytes", intra)
        object.__setattr__(self, "aggregate_inter_node_sent_bytes", inter)
        object.__setattr__(
            self,
            "intra_node_link_count",
            sum(row.scope == "intra_node" for row in transfers),
        )
        object.__setattr__(
            self,
            "inter_node_link_count",
            sum(row.scope == "inter_node" for row in transfers),
        )

        # Both outgoing and incoming incident paths matter.  Select the path
        # with the greatest nominal two-level time, retaining its exact byte
        # composition rather than applying an aggregate fraction.
        incident: dict[tuple[str, int], list[int]] = {}
        for row in transfers:
            offset = 0 if row.scope == "intra_node" else 1
            for endpoint in (("send", row.source_rank), ("recv", row.destination_rank)):
                incident.setdefault(endpoint, [0, 0])[offset] += row.sent_bytes
        critical_candidates = tuple(incident.values())
        if self.algorithm == "ring" and any(pair[1] > 0 for pair in critical_candidates):
            # The declared flat-ring model treats any boundary edge as the
            # slow path even for an unusual configuration whose nominal inter
            # bandwidth exceeds its intra bandwidth.
            critical_candidates = tuple(
                pair for pair in critical_candidates if pair[1] > 0
            )
        critical_intra, critical_inter = max(
            critical_candidates,
            default=[0, 0],
            key=lambda pair: (
                Decimal(pair[0]) / Decimal(self.topology.intra_node_bandwidth_bytes_per_s)
                + Decimal(pair[1]) / Decimal(self.topology.inter_node_bandwidth_bytes_per_s),
                pair[1],
                pair[0],
            ),
        )
        object.__setattr__(self, "critical_path_intra_node_bytes", critical_intra)
        object.__setattr__(self, "critical_path_inter_node_bytes", critical_inter)

    @property
    def aggregate_sent_bytes(self) -> int:
        return self.aggregate_intra_node_sent_bytes + self.aggregate_inter_node_sent_bytes


@dataclass(frozen=True, slots=True)
class TopologyBreakdown:
    """Factory-controlled exact topology split for one source event."""

    source_report: SourceReport
    event_index: int
    topology: TopologyConfig
    _construction_key: object = field(default=None, repr=False, compare=False)
    source_event: ParallelCommunicationEvent | PDTransferEvent = field(init=False)
    dimension: str = field(init=False)
    event_id: str = field(init=False)
    algorithm: str = field(init=False)
    group_evidence: tuple[GroupTopologyEvidence, ...] = field(init=False)
    aggregate_intra_node_sent_bytes: int = field(init=False)
    aggregate_inter_node_sent_bytes: int = field(init=False)
    critical_path_intra_node_bytes: int = field(init=False)
    critical_path_inter_node_bytes: int = field(init=False)
    startup_step_count: int = field(init=False)
    collective_launch_count: int = field(init=False)
    cluster_collective_launch_count: int = field(init=False)
    intra_node_link_count: int = field(init=False)
    inter_node_link_count: int = field(init=False)
    formula: str = field(init=False)
    substitution: str = field(init=False)
    assumptions: tuple[str, ...] = field(init=False)
    boundaries: tuple[str, ...] = field(init=False)
    source_result_class: ResultClass = field(init=False)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        if self._construction_key is not _BUILD_KEY:
            _validate_report_binding(self.source_report, self.topology)
        _require_nonnegative_int(self.event_index, "event_index")
        if self.event_index >= len(self.source_report.events):
            raise ConfigError("event_index must identify an event in source_report.")
        source_event = self.source_report.events[self.event_index]
        groups = _event_groups(source_event, self.source_report, self.topology)
        dimension = self.source_report.dimension
        expected_group_count = (
            source_event.group_multiplicity
            if isinstance(source_event, ParallelCommunicationEvent)
            else 1
        )
        if len(groups) != expected_group_count:
            raise ConfigError(
                "enumerated topology group count must match event group_multiplicity."
            )
        expected_aggregate = (
            source_event.cluster_aggregate_injected_bytes
            if isinstance(source_event, ParallelCommunicationEvent)
            else source_event.traffic.aggregate_injected_bytes
        )
        aggregate_intra = sum(group.aggregate_intra_node_sent_bytes for group in groups)
        aggregate_inter = sum(group.aggregate_inter_node_sent_bytes for group in groups)
        if aggregate_intra + aggregate_inter != expected_aggregate:
            raise ConfigError(
                "enumerated directed sends must reconcile source aggregate injected bytes."
            )
        critical_group = max(
            groups,
            key=lambda group: (
                Decimal(group.critical_path_intra_node_bytes)
                / Decimal(self.topology.intra_node_bandwidth_bytes_per_s)
                + Decimal(group.critical_path_inter_node_bytes)
                / Decimal(self.topology.inter_node_bandwidth_bytes_per_s),
                group.critical_path_inter_node_bytes,
                group.critical_path_intra_node_bytes,
            ),
        )
        object.__setattr__(self, "source_event", source_event)
        object.__setattr__(self, "source_result_class", source_event.result_class)
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "event_id", source_event.id)
        object.__setattr__(self, "algorithm", source_event.traffic.algorithm if isinstance(source_event, PDTransferEvent) else source_event.invocations[0].traffic.algorithm)
        object.__setattr__(self, "group_evidence", groups)
        object.__setattr__(self, "aggregate_intra_node_sent_bytes", aggregate_intra)
        object.__setattr__(self, "aggregate_inter_node_sent_bytes", aggregate_inter)
        object.__setattr__(self, "critical_path_intra_node_bytes", critical_group.critical_path_intra_node_bytes)
        object.__setattr__(self, "critical_path_inter_node_bytes", critical_group.critical_path_inter_node_bytes)
        object.__setattr__(self, "startup_step_count", critical_group.startup_step_count)
        object.__setattr__(self, "collective_launch_count", critical_group.collective_launch_count)
        object.__setattr__(self, "cluster_collective_launch_count", sum(group.collective_launch_count for group in groups))
        object.__setattr__(self, "intra_node_link_count", sum(group.intra_node_link_count for group in groups))
        object.__setattr__(self, "inter_node_link_count", sum(group.inter_node_link_count for group in groups))
        object.__setattr__(
            self,
            "formula",
            "aggregate sent bytes = sum(enumerated directed send rows); critical path = "
            "slowest actual group/rank incident path under nominal two-level bandwidth",
        )
        object.__setattr__(
            self,
            "substitution",
            f"groups={len(groups)}, intra={aggregate_intra} bytes, inter={aggregate_inter} "
            f"bytes, critical_intra={critical_group.critical_path_intra_node_bytes} bytes, "
            f"critical_inter={critical_group.critical_path_inter_node_bytes} bytes, "
            f"startup_steps={critical_group.startup_step_count}, "
            f"source_result_class={source_event.result_class.value}",
        )
        algorithm_assumption = {
            "ring": (
                "A single flat ring follows each group's increasing linear-rank order; each "
                "rank uses one fixed cyclic outgoing edge for every ring step."
            ),
            "pairwise": (
                "Uniform pairwise AllToAll uses equal M/P chunks and sequential local and "
                "remote peer phases; the topology split is exact under that routing model."
            ),
            "direct": "P2P classification follows each actual sender and receiver endpoint.",
        }[self.algorithm]
        object.__setattr__(
            self,
            "assumptions",
            (
                "Linear ranks use contiguous rank // gpus_per_node placement.",
                algorithm_assumption,
                "Coalesced group multiplicity is represented by explicit group enumeration.",
                "ResultClass.EXACT describes the topology split only; source_result_class "
                "retains any upstream routing estimate.",
            ),
        )
        object.__setattr__(
            self,
            "boundaries",
            (
                "Counts payload sends only; receive bytes are not added a second time.",
                "Excludes contention, multiple channels or rings, protocol overhead, rail "
                "striping, retries, and communication/computation overlap.",
            ),
        )

    @property
    def aggregate_sent_bytes(self) -> int:
        return self.aggregate_intra_node_sent_bytes + self.aggregate_inter_node_sent_bytes

    @property
    def critical_intra_bytes(self) -> int:
        return self.critical_path_intra_node_bytes

    @property
    def critical_inter_bytes(self) -> int:
        return self.critical_path_inter_node_bytes

    @property
    def group_count(self) -> int:
        return len(self.group_evidence)

    @property
    def collective_step_count(self) -> int:
        return self.startup_step_count


# EventTopology is an intentionally descriptive alias for callers.
EventTopology = TopologyBreakdown


@dataclass(frozen=True, slots=True)
class TopologyReport:
    """Every event in one canonical source report mapped onto one topology."""

    source_report: SourceReport
    topology: TopologyConfig
    events: tuple[TopologyBreakdown, ...] = field(init=False)
    dimension: str = field(init=False)
    formula: str = field(init=False)
    substitution: str = field(init=False)
    assumptions: tuple[str, ...] = field(init=False)
    boundaries: tuple[str, ...] = field(init=False)
    source_result_class: ResultClass = field(init=False)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        _validate_report_binding(self.source_report, self.topology)
        events = tuple(
            TopologyBreakdown(
                self.source_report,
                index,
                self.topology,
                _construction_key=_BUILD_KEY,
            )
            for index in range(len(self.source_report.events))
        )
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "dimension", self.source_report.dimension)
        object.__setattr__(
            self, "source_result_class", self.source_report.result_class
        )
        object.__setattr__(
            self,
            "formula",
            "report intra/inter bytes = sum(event topology breakdown bytes)",
        )
        object.__setattr__(
            self,
            "substitution",
            f"events={len(events)}, intra={self.aggregate_intra_node_sent_bytes} bytes, "
            f"inter={self.aggregate_inter_node_sent_bytes} bytes, "
            f"source_result_class={self.source_report.result_class.value}",
        )
        object.__setattr__(
            self,
            "assumptions",
            (
                "All event groups are reconstructed from the canonical parallel lattice.",
                "Topology classification is exact for the stated flat-ring, uniform-pairwise, "
                "and direct routing models.",
                "source_result_class preserves the canonical report's upstream classification.",
            ),
        )
        object.__setattr__(
            self,
            "boundaries",
            (
                "Aggregate report bytes are payload sends and do not double-count receives.",
                "Runtime scheduling and hardware contention remain outside topology mapping.",
            ),
        )

    @property
    def breakdowns(self) -> tuple[TopologyBreakdown, ...]:
        return self.events

    @property
    def aggregate_intra_node_sent_bytes(self) -> int:
        return sum(event.aggregate_intra_node_sent_bytes for event in self.events)

    @property
    def aggregate_inter_node_sent_bytes(self) -> int:
        return sum(event.aggregate_inter_node_sent_bytes for event in self.events)

    @property
    def aggregate_sent_bytes(self) -> int:
        return self.aggregate_intra_node_sent_bytes + self.aggregate_inter_node_sent_bytes


@dataclass(frozen=True, slots=True)
class ParallelTopologyReport:
    """Topology reports for a complete canonical TP/PP/EP/CP/PD bundle."""

    source_bundle: ParallelEventBundle
    tp: TopologyReport = field(init=False)
    pp: TopologyReport = field(init=False)
    ep: TopologyReport = field(init=False)
    cp: TopologyReport = field(init=False)
    pd: TopologyReport = field(init=False)
    result_class: ResultClass = field(init=False, default=ResultClass.EXACT)

    def __post_init__(self) -> None:
        if not isinstance(self.source_bundle, ParallelEventBundle):
            raise ConfigError("source_bundle must be a ParallelEventBundle.")
        # Re-run the bundle's public validation and then each report's canonical
        # source projection while constructing its topology report.
        replace(self.source_bundle)
        for dimension in ("tp", "pp", "ep", "cp", "pd"):
            object.__setattr__(
                self,
                dimension,
                map_event_topology(
                    getattr(self.source_bundle, dimension), self.source_bundle.topology
                ),
            )

    @property
    def reports(self) -> tuple[TopologyReport, ...]:
        return (self.tp, self.pp, self.ep, self.cp, self.pd)

    @property
    def events(self) -> tuple[TopologyBreakdown, ...]:
        return tuple(event for report in self.reports for event in report.events)

    @property
    def breakdowns(self) -> tuple[TopologyBreakdown, ...]:
        return self.events

    @property
    def aggregate_intra_node_sent_bytes(self) -> int:
        return sum(report.aggregate_intra_node_sent_bytes for report in self.reports)

    @property
    def aggregate_inter_node_sent_bytes(self) -> int:
        return sum(report.aggregate_inter_node_sent_bytes for report in self.reports)


def map_event_topology(
    report: SourceReport,
    topology: TopologyConfig | None = None,
) -> TopologyReport:
    """Map a canonical parallel or PD event report onto its evidence topology."""

    if not isinstance(report, (ParallelEventReport, PDTransferReport)):
        raise ConfigError("report must be a ParallelEventReport or PDTransferReport.")
    selected = report.source_evidence.topology if topology is None else topology
    return TopologyReport(report, selected)


def map_parallel_bundle_topology(bundle: ParallelEventBundle) -> ParallelTopologyReport:
    """Map all reports in a canonical communication bundle."""

    return ParallelTopologyReport(bundle)


def _validate_report_binding(report: SourceReport, topology: TopologyConfig) -> None:
    if not isinstance(report, (ParallelEventReport, PDTransferReport)):
        raise ConfigError("source_report must be a ParallelEventReport or PDTransferReport.")
    if not isinstance(topology, TopologyConfig):
        raise ConfigError("topology must be a TopologyConfig.")
    if topology != report.source_evidence.topology:
        raise ConfigError("topology must match report source evidence topology.")
    # Frozen reports normally cannot mutate.  Reconstruction deliberately runs
    # all row/source-evidence checks again and catches manually forged objects.
    try:
        reconstructed = replace(report)
    except (AssertionError, AttributeError, TypeError, ValueError) as error:
        raise ConfigError("report must contain canonical source evidence rows.") from error
    if reconstructed != report:
        raise ConfigError("report must match canonical source evidence rows.")


def _event_groups(
    event: ParallelCommunicationEvent | PDTransferEvent,
    report: SourceReport,
    topology: TopologyConfig,
) -> tuple[GroupTopologyEvidence, ...]:
    if isinstance(event, PDTransferEvent):
        return (_pd_group(event, topology),)
    assert isinstance(report, ParallelEventReport)
    rank_groups = _parallel_rank_groups(event, report)
    return tuple(
        _collective_group(event, ranks, topology, index)
        for index, ranks in enumerate(rank_groups)
    )


def _parallel_rank_groups(
    event: ParallelCommunicationEvent,
    report: ParallelEventReport,
) -> tuple[tuple[int, ...], ...]:
    parallel = report.parallel
    coords = iter_rank_coords(parallel)
    if event.dimension in ("tp", "ep", "cp"):
        assert event.pipeline_stage is not None
        variable_axis = event.dimension
        fixed_axes = tuple(
            axis
            for axis in ("replica", "pp", "cp", "ep", "tp")
            if axis != variable_axis
        )
        selected = (coord for coord in coords if coord.pp == event.pipeline_stage)
        grouped: dict[tuple[int, ...], list[RankCoord]] = {}
        for coord in selected:
            key = tuple(getattr(coord, axis) for axis in fixed_axes)
            grouped.setdefault(key, []).append(coord)
        groups = tuple(
            tuple(sorted(linear_rank(coord, parallel) for coord in group))
            for _key, group in sorted(grouped.items())
        )
        if any(len(group) != event.group_size for group in groups):
            raise ConfigError("enumerated collective groups must match event group_size.")
        return groups

    assert event.source_stage is not None and event.destination_stage is not None
    groups = []
    for coord in coords:
        if coord.pp != event.source_stage:
            continue
        destination = RankCoord(
            replica=coord.replica,
            pp=event.destination_stage,
            cp=coord.cp,
            ep=coord.ep,
            tp=coord.tp,
        )
        groups.append(
            (linear_rank(coord, parallel), linear_rank(destination, parallel))
        )
    return tuple(groups)


def _collective_group(
    event: ParallelCommunicationEvent,
    ranks: tuple[int, ...],
    topology: TopologyConfig,
    index: int,
) -> GroupTopologyEvidence:
    algorithm = event.invocations[0].traffic.algorithm
    total_steps = sum(
        invocation.traffic.steps * invocation.repeat_count
        for invocation in event.invocations
    )
    launches = event.launch_count
    transfers: list[LinkTransferEvidence] = []
    if algorithm == "ring":
        edge_bytes = sum(invocation.send_bytes_per_rank for invocation in event.invocations)
        for source, destination in zip(ranks, ranks[1:] + ranks[:1], strict=True):
            transfers.append(_placed_transfer(source, destination, edge_bytes, topology))
    elif algorithm == "pairwise":
        node_counts = Counter(rank_to_node(rank, topology) for rank in ranks)
        if len(node_counts) > 1 and len(set(node_counts.values())) != 1:
            raise ConfigError(
                "unsupported uneven placement for cross-node uniform pairwise AllToAll."
            )
        pair_bytes = sum(
            invocation.traffic.chunk_bytes * invocation.repeat_count
            for invocation in event.invocations
        )
        for source in ranks:
            for destination in ranks:
                if source != destination:
                    transfers.append(
                        _placed_transfer(source, destination, pair_bytes, topology)
                    )
    elif algorithm == "direct":
        if len(ranks) != 2:
            raise ConfigError("direct P2P groups must contain exactly two endpoints.")
        edge_bytes = sum(invocation.send_bytes_per_rank for invocation in event.invocations)
        transfers.append(_placed_transfer(ranks[0], ranks[1], edge_bytes, topology))
    else:
        raise ConfigError("event collective algorithm is unsupported by topology mapping.")
    return GroupTopologyEvidence(
        id=f"{event.id}.group.{index}",
        ranks=ranks,
        transfers=tuple(transfers),
        algorithm=algorithm,
        topology=topology,
        startup_step_count=total_steps,
        collective_launch_count=launches,
    )


def _placed_transfer(
    source: int,
    destination: int,
    sent_bytes: int,
    topology: TopologyConfig,
) -> LinkTransferEvidence:
    return LinkTransferEvidence(
        source_rank=source,
        destination_rank=destination,
        source_node=rank_to_node(source, topology),
        destination_node=rank_to_node(destination, topology),
        sent_bytes=sent_bytes,
    )


def _pd_group(event: PDTransferEvent, topology: TopologyConfig) -> GroupTopologyEvidence:
    for field_name in ("source_node", "destination_node"):
        if getattr(event, field_name) >= topology.nodes:
            raise ConfigError("PD endpoint node must be less than topology.nodes.")
    if event.source_local_gpu >= topology.gpus_per_node or (
        event.destination_local_gpu >= topology.gpus_per_node
    ):
        raise ConfigError("PD endpoint local GPU must be less than topology.gpus_per_node.")
    source_rank = event.source_node * topology.gpus_per_node + event.source_local_gpu
    destination_rank = (
        event.destination_node * topology.gpus_per_node + event.destination_local_gpu
    )
    transfer = LinkTransferEvidence(
        source_rank=source_rank,
        destination_rank=destination_rank,
        source_node=event.source_node,
        destination_node=event.destination_node,
        sent_bytes=event.traffic.send_bytes_per_rank,
    )
    return GroupTopologyEvidence(
        id=f"{event.id}.group.0",
        ranks=(source_rank, destination_rank),
        transfers=(transfer,),
        algorithm="direct",
        topology=topology,
        startup_step_count=event.traffic.steps,
        collective_launch_count=1,
    )


__all__ = [
    "EventTopology",
    "GroupTopologyEvidence",
    "LinkTransferEvidence",
    "ParallelTopologyReport",
    "TopologyBreakdown",
    "TopologyReport",
    "contiguous_rank_to_node",
    "map_event_topology",
    "map_parallel_bundle_topology",
    "rank_to_node",
]
