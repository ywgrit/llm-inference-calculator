from dataclasses import replace
from decimal import Decimal

import pytest

from kvcalc.core import (
    build_ep_events,
    build_tp_events,
    estimate_topology_report,
    map_event_topology,
    validate_configuration,
)
from kvcalc.domain.model import (
    ModelConfig,
    MoEConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)
from kvcalc.domain.results import ResultClass


def _validated(*, parallel, topology, moe=False, batch=1):
    return validate_configuration(
        ModelConfig(
            name="estimator-test",
            num_layers=1,
            hidden_size=4,
            attention=StandardAttention(4, 4),
            moe=MoEConfig(4, 1, 0, 0) if moe else None,
        ),
        WorkloadConfig(batch=batch, prompt=1, generate=0),
        parallel,
        topology,
    )


def _topology(*, efficiency="0.5", startup="0.1", nodes=2, gpus_per_node=2):
    return TopologyConfig(
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        intra_node_bandwidth_bytes_per_s=Decimal("100"),
        inter_node_bandwidth_bytes_per_s=Decimal("10"),
        efficiency=Decimal(efficiency),
        startup_latency_seconds=Decimal(startup),
    )


def test_cross_node_flat_ring_uses_full_rank_volume_at_inter_bandwidth() -> None:
    topology = _topology()
    report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=4), topology=topology)
    )

    estimate = estimate_topology_report(map_event_topology(report)).estimates[0]

    assert estimate.lower_bound_seconds == Decimal("1.2")
    assert estimate.estimate_seconds == Decimal("3.0")
    assert estimate.lower_bound_result_class is ResultClass.LOWER_BOUND
    assert estimate.result_class is ResultClass.ESTIMATE


def test_pairwise_alltoall_sums_sequential_local_and_remote_phases() -> None:
    topology = _topology()
    report = build_ep_events(
        _validated(
            parallel=ParallelConfig(ep=4), topology=topology, moe=True, batch=4
        )
    )

    estimate = estimate_topology_report(map_event_topology(report)).estimates[0]

    assert estimate.lower_bound_seconds == Decimal("0.42")
    assert estimate.estimate_seconds == Decimal("1.14")


def test_higher_efficiency_cannot_increase_estimated_time() -> None:
    slow_topology = _topology(efficiency="0.5")
    fast_topology = _topology(efficiency="1")
    slow_report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=4), topology=slow_topology)
    )
    fast_report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=4), topology=fast_topology)
    )

    slow = estimate_topology_report(map_event_topology(slow_report)).estimates[0]
    fast = estimate_topology_report(map_event_topology(fast_report)).estimates[0]

    assert fast.estimate_seconds <= slow.estimate_seconds
    assert fast.lower_bound_seconds == slow.lower_bound_seconds


def test_zero_traffic_report_estimates_zero_decimal_seconds() -> None:
    topology = _topology(nodes=1, gpus_per_node=1)
    report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=1), topology=topology)
    )

    estimate = estimate_topology_report(map_event_topology(report))

    assert estimate.estimates == ()
    assert estimate.total_lower_bound_seconds == Decimal("0")
    assert estimate.total_estimate_seconds == Decimal("0")


def test_time_totals_and_result_classes_cannot_be_replaced() -> None:
    topology = _topology()
    report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=4), topology=topology)
    )
    estimate = estimate_topology_report(map_event_topology(report)).estimates[0]

    with pytest.raises(ValueError, match="init=False"):
        replace(estimate, estimate_seconds=Decimal("0"))
    with pytest.raises(ValueError, match="init=False"):
        replace(estimate, result_class=ResultClass.EXACT)

