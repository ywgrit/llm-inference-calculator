"""Decimal-only lower bounds and explicit communication-time estimates."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Sequence

from kvcalc.domain.model import ConfigError, TopologyConfig
from kvcalc.domain.results import ResultClass

from .topology import ParallelTopologyReport, TopologyBreakdown, TopologyReport


TopologyReportLike = TopologyReport | ParallelTopologyReport


def _decimal(value: Decimal | int | float) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


@dataclass(frozen=True, slots=True)
class TimeEstimate:
    """Evidence-bound lower bound and estimate for one topology breakdown."""

    breakdown: TopologyBreakdown
    topology: TopologyConfig
    lower_bound_seconds: Decimal = field(init=False)
    estimate_seconds: Decimal = field(init=False)
    lower_bound_result_class: ResultClass = field(
        init=False, default=ResultClass.LOWER_BOUND
    )
    result_class: ResultClass = field(init=False, default=ResultClass.ESTIMATE)
    formula: str = field(init=False)
    substitution: str = field(init=False)
    assumptions: tuple[str, ...] = field(init=False)
    boundaries: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.breakdown, TopologyBreakdown):
            raise ConfigError("breakdown must be a TopologyBreakdown.")
        if not isinstance(self.topology, TopologyConfig):
            raise ConfigError("topology must be a TopologyConfig.")
        if self.topology != self.breakdown.topology:
            raise ConfigError("time estimate topology must match breakdown evidence.")
        intra_bandwidth = _decimal(self.topology.intra_node_bandwidth_bytes_per_s)
        inter_bandwidth = _decimal(self.topology.inter_node_bandwidth_bytes_per_s)
        efficiency = _decimal(self.topology.efficiency)
        startup = _decimal(self.topology.startup_latency_seconds)
        critical_intra = Decimal(self.breakdown.critical_path_intra_node_bytes)
        critical_inter = Decimal(self.breakdown.critical_path_inter_node_bytes)

        lower_bound = critical_intra / intra_bandwidth + critical_inter / inter_bandwidth
        estimate = (
            critical_intra / (intra_bandwidth * efficiency)
            + critical_inter / (inter_bandwidth * efficiency)
            + Decimal(self.breakdown.startup_step_count) * startup
        )
        if not lower_bound.is_finite() or not estimate.is_finite():
            raise ConfigError("communication time must be finite.")
        if lower_bound < 0 or estimate < 0:
            raise ConfigError("communication time must be non-negative.")
        object.__setattr__(self, "lower_bound_seconds", lower_bound)
        object.__setattr__(self, "estimate_seconds", estimate)
        object.__setattr__(
            self,
            "formula",
            "lower_bound = critical_intra / intra_nominal_Bps + critical_inter / "
            "inter_nominal_Bps; estimate = critical_intra / (intra_Bps * efficiency) "
            "+ critical_inter / (inter_Bps * efficiency) + startup_steps * "
            "startup_latency_seconds",
        )
        object.__setattr__(
            self,
            "substitution",
            f"lower_bound={critical_intra}/{intra_bandwidth} + "
            f"{critical_inter}/{inter_bandwidth} = {lower_bound} seconds; "
            f"estimate={critical_intra}/({intra_bandwidth}*{efficiency}) + "
            f"{critical_inter}/({inter_bandwidth}*{efficiency}) + "
            f"{self.breakdown.startup_step_count}*{startup} = {estimate} seconds",
        )
        object.__setattr__(
            self,
            "assumptions",
            (
                "Intra-node and inter-node critical-path phases are sequential and do not overlap.",
                "One shared explicit efficiency scales nominal one-direction bandwidth.",
                "Every algorithm step incurs the explicit startup latency.",
            ),
        )
        object.__setattr__(
            self,
            "boundaries",
            (
                "The lower bound excludes efficiency loss and startup latency.",
                "The estimate excludes contention, channel and protocol overhead, rail count, "
                "runtime scheduling, retries, and communication/computation overlap.",
                "The estimate is an analytic model, not a benchmark measurement.",
            ),
        )

    @property
    def lower_bound_class(self) -> ResultClass:
        return self.lower_bound_result_class

    @property
    def estimate_result_class(self) -> ResultClass:
        return self.result_class


@dataclass(frozen=True, slots=True)
class TimeEstimateReport:
    """Sequential event-family totals for a topology report or full bundle."""

    topology_report: TopologyReportLike
    topology: TopologyConfig
    estimates: tuple[TimeEstimate, ...] = field(init=False)
    lower_bound_result_class: ResultClass = field(
        init=False, default=ResultClass.LOWER_BOUND
    )
    result_class: ResultClass = field(init=False, default=ResultClass.ESTIMATE)
    assumptions: tuple[str, ...] = field(init=False)
    boundaries: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.topology_report, (TopologyReport, ParallelTopologyReport)):
            raise ConfigError(
                "topology_report must be a TopologyReport or ParallelTopologyReport."
            )
        if not isinstance(self.topology, TopologyConfig):
            raise ConfigError("topology must be a TopologyConfig.")
        expected_topology = (
            self.topology_report.topology
            if isinstance(self.topology_report, TopologyReport)
            else self.topology_report.source_bundle.topology
        )
        if self.topology != expected_topology:
            raise ConfigError("time report topology must match topology report evidence.")
        estimates = tuple(
            TimeEstimate(breakdown, self.topology)
            for breakdown in self.topology_report.events
        )
        object.__setattr__(self, "estimates", estimates)
        object.__setattr__(
            self,
            "assumptions",
            (
                "Reported total is the sequential sum of mapped communication events.",
                "Each event retains its algorithm-specific actual-group critical path.",
            ),
        )
        object.__setattr__(
            self,
            "boundaries",
            (
                "No event overlap, contention, or shared-link concurrency is inferred.",
                "Totals are model estimates rather than benchmark predictions.",
            ),
        )

    @property
    def events(self) -> tuple[TimeEstimate, ...]:
        return self.estimates

    @property
    def total_lower_bound_seconds(self) -> Decimal:
        return sum(
            (estimate.lower_bound_seconds for estimate in self.estimates),
            Decimal("0"),
        )

    @property
    def total_estimate_seconds(self) -> Decimal:
        return sum(
            (estimate.estimate_seconds for estimate in self.estimates),
            Decimal("0"),
        )


def estimate_topology_breakdown(
    breakdown: TopologyBreakdown,
    topology: TopologyConfig | None = None,
) -> TimeEstimate:
    """Estimate one evidence-bound event topology breakdown."""

    if not isinstance(breakdown, TopologyBreakdown):
        raise ConfigError("breakdown must be a TopologyBreakdown.")
    selected = breakdown.topology if topology is None else topology
    return TimeEstimate(breakdown, selected)


def estimate_topology_report(
    report: TopologyReportLike,
    topology: TopologyConfig | None = None,
) -> TimeEstimateReport:
    """Estimate every event in one topology report or complete topology bundle."""

    if not isinstance(report, (TopologyReport, ParallelTopologyReport)):
        raise ConfigError("report must be a TopologyReport or ParallelTopologyReport.")
    expected = (
        report.topology
        if isinstance(report, TopologyReport)
        else report.source_bundle.topology
    )
    selected = expected if topology is None else topology
    return TimeEstimateReport(report, selected)


__all__ = [
    "TimeEstimate",
    "TimeEstimateReport",
    "estimate_topology_breakdown",
    "estimate_topology_report",
]
